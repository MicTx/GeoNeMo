# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent pinned SQLite fixtures for safe local historical trace repair."""

import gc
import json
import sqlite3
import subprocess
import sys
from contextlib import closing

import pytest

from geonemo.client.agent_runs import AgentTraceContext
from geonemo.reference.application.monitoring import phoenix_repair


def context(
    run_id="3bde1876-8d53-4fee-beea-3091d2d313c9", conversation_id="conversation-1", **values
):
    """A run's trace identity, as the agent service records it (its tests use the same)."""
    return AgentTraceContext(
        environment="development",
        phoenix_project="dev-agents",
        project_id="project-1",
        agent_id="agent-1",
        release_id="release-1",
        deployment_id="deployment-1",
        conversation_id=conversation_id,
        run_id=run_id,
        **values,
    )


SCHEMA = """
CREATE TABLE alembic_version(version_num TEXT);
INSERT INTO alembic_version VALUES ('c9d0e1f2a3b4');
CREATE TABLE projects(id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE);
CREATE TABLE project_sessions(id INTEGER PRIMARY KEY, session_id TEXT NOT NULL UNIQUE,
project_id INTEGER NOT NULL REFERENCES projects(id),
start_time TEXT NOT NULL,end_time TEXT NOT NULL);
CREATE TABLE traces(id INTEGER PRIMARY KEY,
project_rowid INTEGER REFERENCES projects(id),trace_id TEXT,
project_session_rowid INTEGER REFERENCES project_sessions(id),start_time TEXT,end_time TEXT);
CREATE TABLE spans(id INTEGER PRIMARY KEY,trace_rowid INTEGER REFERENCES traces(id),span_id TEXT,
parent_id TEXT,name TEXT,span_kind TEXT,start_time TEXT,end_time TEXT,attributes TEXT,events TEXT,
status_code TEXT,status_message TEXT,cumulative_error_count INTEGER,
cumulative_llm_token_count_prompt INTEGER,cumulative_llm_token_count_completion INTEGER,
llm_token_count_prompt INTEGER,llm_token_count_completion INTEGER);
CREATE TABLE span_annotations(id INTEGER PRIMARY KEY,
span_rowid INTEGER REFERENCES spans(id),label TEXT);
"""


@pytest.fixture
def database(tmp_path):
    path = tmp_path / "phoenix.db"
    identity = context()
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript(SCHEMA)
        db.execute("INSERT INTO projects VALUES(1, 'dev-agents')")
        db.execute(
            "INSERT INTO traces VALUES(1,1,?,NULL,'2026-01-01','2026-01-02')",
            (identity.run_id.replace("-", ""),),
        )
        db.execute(
            "INSERT INTO spans VALUES(1,1,'aabbccddeeff0001',?,'deepagents-request','AGENT',"
            "'2026-01-01','2026-01-02',?,'[]','OK','',0,0,0,NULL,NULL)",
            (
                identity.run_id.replace("-", "")[-16:],
                json.dumps(
                    {"input": {"value": "unchanged payload"}, "metadata": {"native": "kept"}}
                ),
            ),
        )
        db.execute(
            "INSERT INTO spans VALUES(2,1,'aabbccddeeff0002','aabbccddeeff0001','llm','LLM',"
            "'2026-01-01','2026-01-02','{}','[]','ERROR','',1,10,20,10,20)"
        )
        db.execute("INSERT INTO span_annotations VALUES(1,2,'keep annotation')")
    return path


def mappings():
    identity = context()
    return [
        {"context": identity.model_dump(mode="json"), "trace_id": identity.run_id.replace("-", "")}
    ]


def dump(path):
    with closing(sqlite3.connect(path)) as db:
        return "\n".join(db.iterdump())


def test_repair_requires_unchanged_manifest_backup_and_stopped_writers(database, tmp_path):
    before = dump(database)
    manifest, backup, journal = [
        tmp_path / name for name in ("manifest.json", "backup.db", "journal.json")
    ]
    plan = phoenix_repair.dry_run(database, mappings(), manifest=manifest, backup=backup)
    assert dump(database) == before
    assert dump(backup) == before
    assert len(plan["changes"]) == 4
    with pytest.raises(ValueError, match="writers must be stopped"):
        phoenix_repair.apply(database, mappings(), manifest=manifest, journal=journal)
    phoenix_repair.apply(
        database, mappings(), manifest=manifest, journal=journal, writers_stopped=True
    )
    with sqlite3.connect(database) as db:
        parent, attrs, prompt, completion, errors = db.execute(
            "SELECT parent_id,attributes,cumulative_llm_token_count_prompt,"
            "cumulative_llm_token_count_completion,cumulative_error_count FROM spans WHERE id=1"
        ).fetchone()
        assert parent is None and (prompt, completion, errors) == (10, 20, 1)
        parsed = json.loads(attrs)
        assert parsed["input"]["value"] == "unchanged payload"
        assert parsed["metadata"]["native"] == "kept"
        assert parsed["session"]["id"] == context().session_id
        assert db.execute("SELECT label FROM span_annotations").fetchone()[0] == "keep annotation"
    second = phoenix_repair.dry_run(
        database, mappings(), manifest=tmp_path / "second.json", backup=tmp_path / "second.db"
    )
    assert second["changes"] == []
    phoenix_repair.rollback(database, journal=journal, writers_stopped=True)
    assert dump(database) == before


@pytest.mark.parametrize("target", ["manifest", "backup", "database", "mappings"])
def test_repair_rejects_changes_since_dry_run(database, tmp_path, target):
    manifest, backup, journal = [
        tmp_path / name for name in ("manifest.json", "backup.db", "journal.json")
    ]
    phoenix_repair.dry_run(database, mappings(), manifest=manifest, backup=backup)
    supplied = mappings()
    if target == "manifest":
        content = json.loads(manifest.read_text())
        content["changes"] = []
        manifest.write_text(json.dumps(content))
    elif target == "mappings":
        supplied[0]["context"]["agent_id"] = "different"
    else:
        with sqlite3.connect(backup if target == "backup" else database) as db:
            db.execute("UPDATE projects SET name='modified'")
    with pytest.raises(ValueError):
        phoenix_repair.apply(
            database, supplied, manifest=manifest, journal=journal, writers_stopped=True
        )
    assert not journal.exists()


def test_unknown_roots_and_conflicting_metadata_are_reported_without_guessing(database, tmp_path):
    with sqlite3.connect(database) as db:
        db.execute(
            "UPDATE spans SET attributes=? WHERE id=2",
            (json.dumps({"metadata": {"geonemo": {"agent_id": "other"}}}),),
        )
    before = dump(database)
    plan = phoenix_repair.dry_run(
        database, mappings(), manifest=tmp_path / "manifest.json", backup=tmp_path / "backup.db"
    )
    assert plan["changes"] == [] and plan["report"][0]["reason"] == "conflicting_identity"
    assert dump(database) == before


@pytest.mark.parametrize("committed", [False, True])
def test_prepared_journal_recovers_a_crash_on_either_side_of_commit(
    database, tmp_path, committed, monkeypatch
):
    before = dump(database)
    manifest, backup, journal = [
        tmp_path / name for name in ("manifest.json", "backup.db", "journal.json")
    ]
    phoenix_repair.dry_run(database, mappings(), manifest=manifest, backup=backup)
    original = phoenix_repair._save_json

    def crash(path, data, **kwargs):
        if data.get("state") == ("applied" if committed else "prepared"):
            if not committed:
                original(path, data, **kwargs)
            raise RuntimeError("simulated power loss")
        original(path, data, **kwargs)

    monkeypatch.setattr(phoenix_repair, "_save_json", crash)
    with pytest.raises(RuntimeError, match="power loss"):
        phoenix_repair.apply(
            database, mappings(), manifest=manifest, journal=journal, writers_stopped=True
        )
    monkeypatch.setattr(phoenix_repair, "_save_json", original)
    assert json.loads(journal.read_text())["state"] == "prepared"
    phoenix_repair.rollback(database, journal=journal, writers_stopped=True)
    assert dump(database) == before


def test_pinned_binary_jsonb_remains_binary_and_payloads_annotations_unchanged(database, tmp_path):
    identity = context(workflow_execution_ids=("shared-A", "shared-B"))
    mapped = [
        {"context": identity.model_dump(mode="json"), "trace_id": identity.run_id.replace("-", "")}
    ]
    with sqlite3.connect(database) as db:
        if sqlite3.sqlite_version_info < (3, 45):
            pytest.skip("Phoenix JSONB requires SQLite 3.45+")
        attrs = json.loads(db.execute("SELECT attributes FROM spans WHERE id=1").fetchone()[0])
        attrs["metadata"]["geonemo"] = identity.model_dump(mode="json", exclude_none=True)
        db.execute("UPDATE spans SET attributes=? WHERE id=1", (json.dumps(attrs),))
        db.execute("UPDATE spans SET attributes=jsonb(attributes), events=jsonb(events)")
    before = dump(database)
    manifest, backup, journal = [
        tmp_path / name for name in ("manifest.json", "backup.db", "journal.json")
    ]
    plan = phoenix_repair.dry_run(database, mapped, manifest=manifest, backup=backup)
    assert plan["changes"] and not plan["report"]
    phoenix_repair.apply(database, mapped, manifest=manifest, journal=journal, writers_stopped=True)
    with sqlite3.connect(database) as db:
        assert db.execute(
            "SELECT typeof(attributes), typeof(events), json_extract(attributes, "
            "'$.input.value') FROM spans WHERE id=1"
        ).fetchone() == ("blob", "blob", "unchanged payload")
    phoenix_repair.rollback(database, journal=journal, writers_stopped=True)
    assert dump(database) == before


@pytest.mark.parametrize("journal_mode", ["delete", "wal"])
def test_repair_and_rollback_work_in_separate_processes(database, tmp_path, journal_mode):
    with closing(sqlite3.connect(database)) as connection:
        assert (
            connection.execute(f"PRAGMA journal_mode={journal_mode}").fetchone()[0] == journal_mode
        )
    before = dump(database)
    (tmp_path / "mappings.json").write_text(json.dumps(mappings()))
    code = """
import json, sys
from pathlib import Path
from geonemo.reference.application.monitoring import phoenix_repair as p
root=Path(sys.argv[1]); phase=sys.argv[2]
m=json.loads((root/'mappings.json').read_text())
if phase=='dry-run':
    p.dry_run(root/'phoenix.db',m,manifest=root/'manifest.json',backup=root/'backup.db')
elif phase=='apply':
    p.apply(root/'phoenix.db',m,manifest=root/'manifest.json',journal=root/'journal.json',writers_stopped=True)
elif phase=='rollback':
    p.rollback(root/'phoenix.db',journal=root/'journal.json',writers_stopped=True)
"""
    for phase in ("dry-run", "apply", "rollback"):
        subprocess.run([sys.executable, "-c", code, str(tmp_path), phase], check=True)
        if phase == "dry-run":
            assert dump(database) == before
            assert dump(tmp_path / "backup.db") == before
        elif phase == "apply":
            with closing(sqlite3.connect(database)) as connection:
                assert (
                    connection.execute("SELECT parent_id FROM spans WHERE id=1").fetchone()[0]
                    is None
                )
                assert connection.execute(
                    "SELECT sum(llm_token_count_prompt),sum(llm_token_count_completion) FROM spans"
                ).fetchone() == (10, 20)
        # Collection timing must not leave fixture readers holding WAL frames
        # across the CLI process boundaries being tested.
        if phase == "apply":
            gc.collect()
    assert dump(database) == before

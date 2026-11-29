# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-local, manifest-bound repair of the Phoenix 19.4.0 SQLite trace schema.

No remote API imports this module. Mappings must come from durable Services runs;
unknown ancestry and conflicting identities are reported without modification.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path

from geonemo.client.agent_runs import AgentTraceContext, request_uuid

_COLUMNS = {
    "spans": {
        "id",
        "trace_rowid",
        "span_id",
        "parent_id",
        "name",
        "span_kind",
        "start_time",
        "end_time",
        "attributes",
        "events",
        "status_code",
        "status_message",
        "cumulative_error_count",
        "cumulative_llm_token_count_prompt",
        "cumulative_llm_token_count_completion",
        "llm_token_count_prompt",
        "llm_token_count_completion",
    },
    "traces": {
        "id",
        "project_rowid",
        "trace_id",
        "project_session_rowid",
        "start_time",
        "end_time",
    },
    "project_sessions": {"id", "session_id", "project_id", "start_time", "end_time"},
}


def _digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _database_digest(path):
    result = {}
    for suffix in ("", "-wal"):
        file = Path(str(path) + suffix)
        if file.exists() and (not suffix or file.stat().st_size):
            # An empty WAL has no persisted frames and may disappear when readers close.
            digest = hashlib.sha256()
            with file.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            result[suffix] = digest.hexdigest()
    return result


def _logical_digest(connection, changes=()):
    """Fingerprint all persisted data, including annotations, across crash recovery."""
    replacements = {}
    for change in changes:
        replacements.setdefault(change["table"], {})[change["id"]] = change["after"]
    snapshot = {}
    tables = connection.execute(
        "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
    ).fetchall()
    for (table,) in tables:
        quoted = '"' + table.replace('"', '""') + '"'
        rows = [
            {k: _encode(v) for k, v in dict(row).items()}
            for row in connection.execute(f"SELECT * FROM {quoted}")
        ]
        if table in replacements:
            by_id = {row["id"]: row for row in rows}
            by_id.update(replacements[table])
            rows = list(by_id.values())
        snapshot[table] = sorted(rows, key=lambda row: json.dumps(row, sort_keys=True))
    return _digest(snapshot)


def _save_json(path, data, *, create=False):
    """Write a durable, restricted journal before the database transaction commits."""
    path = Path(path)
    if create:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        temporary = None
    else:
        import tempfile

        descriptor, name = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
        temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w") as stream:
            stream.write(json.dumps(data, indent=2) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        if temporary:
            os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if temporary and temporary.exists():
            temporary.unlink()


def _connect(path, *, readonly=False):
    connection = sqlite3.connect(
        Path(path).resolve().as_uri() + ("?mode=ro" if readonly else "?mode=rw"),
        uri=True,
        timeout=0,
    )
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys=ON")
    return connection


def _schema(connection):
    for table, expected in _COLUMNS.items():
        columns = {row["name"] for row in connection.execute(f"PRAGMA table_info({table})")}
        if columns != expected:
            raise ValueError(f"unsupported Phoenix 19.4.0 schema: {table}")
    if connection.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
        raise ValueError("Phoenix database integrity check failed")
    revision = connection.execute("SELECT version_num FROM alembic_version").fetchall()
    if [row[0] for row in revision] != ["c9d0e1f2a3b4"]:
        raise ValueError("unsupported Phoenix 19.4.0 schema revision")
    return [
        list(row)
        for row in connection.execute(
            "SELECT type,name,tbl_name,sql FROM sqlite_master ORDER BY type,name"
        )
    ]


def _encode(value):
    return {"sqlite_blob": base64.b64encode(value).decode()} if isinstance(value, bytes) else value


def _decode(value):
    return (
        base64.b64decode(value["sqlite_blob"], validate=True)
        if isinstance(value, dict) and set(value) == {"sqlite_blob"}
        else value
    )


def _rows(connection, table):
    return {
        row["id"]: {key: _encode(value) for key, value in dict(row).items()}
        for row in connection.execute(f"SELECT * FROM {table}")
    }


def _plan(connection, mappings):
    schema = _schema(connection)
    original = {table: _rows(connection, table) for table in _COLUMNS}
    planned = copy.deepcopy(original)
    projects = {
        row["id"]: row["name"] for row in connection.execute("SELECT id,name FROM projects")
    }
    report = []
    seen = set()
    contexts = {}
    for mapping in mappings:
        context = AgentTraceContext.model_validate(mapping["context"])
        trace_id = mapping.get("trace_id")
        if trace_id in seen:
            raise ValueError("duplicate durable trace mapping")
        seen.add(trace_id)
        if trace_id != request_uuid(context.run_id).hex:
            report.append({"run_id": context.run_id, "reason": "unverified_trace_identity"})
            continue
        trace = next(
            (row for row in planned["traces"].values() if row["trace_id"] == trace_id), None
        )
        if trace is None:
            report.append({"run_id": context.run_id, "reason": "trace_absent"})
            continue
        if projects.get(trace["project_rowid"]) != context.phoenix_project:
            report.append({"run_id": context.run_id, "reason": "conflicting_project"})
            continue
        spans = [row for row in planned["spans"].values() if row["trace_rowid"] == trace["id"]]
        ids = {row["span_id"] for row in spans}
        virtual_parent = trace_id[-16:]
        roots = [row for row in spans if row["parent_id"] is None or row["parent_id"] not in ids]
        if len(roots) != 1 or roots[0]["name"] not in {"deepagents-request", "geonemo.agent.turn"}:
            report.append({"run_id": context.run_id, "reason": "unknown_or_ambiguous_root"})
            continue
        root = roots[0]
        if root["parent_id"] not in {None, virtual_parent}:
            report.append({"run_id": context.run_id, "reason": "unverified_parent"})
            continue
        desired = context.model_dump(mode="json", exclude_none=True)
        attributes = {}
        try:
            for span in spans:
                stored = _decode(span["attributes"])
                if isinstance(stored, bytes):
                    try:
                        stored = connection.execute("SELECT json(?)", (stored,)).fetchone()[0]
                    except sqlite3.OperationalError as exc:
                        raise ValueError("SQLite 3.45+ required for Phoenix JSONB") from exc
                attrs = json.loads(stored)
                metadata = attrs.get("metadata", {})
                if isinstance(metadata, str):
                    metadata = json.loads(metadata)
                if not isinstance(metadata, dict) or not isinstance(attrs, dict):
                    raise ValueError("unsupported_metadata")
                existing = metadata.get("geonemo", {})
                if not isinstance(existing, dict) or any(
                    k in desired and desired[k] != v for k, v in existing.items()
                ):
                    raise ValueError("conflicting_identity")
                session = attrs.get("session", {}).get("id")
                if session is not None and session != context.session_id:
                    raise ValueError("conflicting_session")
                attributes[span["id"]] = (attrs, metadata)
            session = next(
                (
                    row
                    for row in planned["project_sessions"].values()
                    if row["session_id"] == context.session_id
                ),
                None,
            )
            if session and session["project_id"] != trace["project_rowid"]:
                raise ValueError("conflicting_session_project")

            # A linear traversal detects disconnected cycles without recursion limits.
            if len(ids) != len(spans):
                raise ValueError("conflicting_span_identity")
            children = {}
            for span in spans:
                children.setdefault(span["parent_id"], []).append(span)
            order, visited = [root], set()
            for span in order:
                if span["span_id"] in visited:
                    raise ValueError("cyclic_ancestry")
                visited.add(span["span_id"])
                order.extend(children.get(span["span_id"], []))
            if len(order) != len(spans):
                raise ValueError("unreachable_or_cyclic_ancestry")
            totals = {}
            for span in reversed(order):
                counts = [
                    int(span["status_code"] == "ERROR"),
                    span["llm_token_count_prompt"] or 0,
                    span["llm_token_count_completion"] or 0,
                ]
                for child in children.get(span["span_id"], []):
                    counts = [
                        left + right
                        for left, right in zip(counts, totals[child["id"]], strict=True)
                    ]
                totals[span["id"]] = counts

        except (ValueError, TypeError, AttributeError) as exc:
            report.append({"run_id": context.run_id, "reason": str(exc)})
            continue
        root["parent_id"] = None
        for span in spans:
            attrs, metadata = attributes[span["id"]]
            attrs["metadata"] = {**metadata, "geonemo": {**metadata.get("geonemo", {}), **desired}}
            if span is root:
                attrs["session"] = {**attrs.get("session", {}), "id": context.session_id}
            encoded = json.dumps(attrs, sort_keys=True, separators=(",", ":"))
            if isinstance(_decode(span["attributes"]), bytes):
                encoded = _encode(connection.execute("SELECT jsonb(?)", (encoded,)).fetchone()[0])
            span["attributes"] = encoded
            for key, value in zip(
                (
                    "cumulative_error_count",
                    "cumulative_llm_token_count_prompt",
                    "cumulative_llm_token_count_completion",
                ),
                totals[span["id"]],
                strict=True,
            ):
                span[key] = value
        if session is None:
            identifier = max(planned["project_sessions"], default=0) + 1
            session = {
                "id": identifier,
                "session_id": context.session_id,
                "project_id": trace["project_rowid"],
                "start_time": trace["start_time"],
                "end_time": trace["end_time"],
            }
            planned["project_sessions"][identifier] = session
        trace["project_session_rowid"] = session["id"]
        contexts[context.run_id] = desired
    affected_sessions = set()
    for identifier, trace in planned["traces"].items():
        if trace != original["traces"][identifier]:
            affected_sessions.update(
                (
                    trace["project_session_rowid"],
                    original["traces"][identifier]["project_session_rowid"],
                )
            )
    for session in planned["project_sessions"].values():
        if session["id"] not in affected_sessions:
            continue
        traces = [
            row
            for row in planned["traces"].values()
            if row["project_session_rowid"] == session["id"]
        ]
        if traces:
            session["start_time"] = min(row["start_time"] for row in traces)
            session["end_time"] = max(row["end_time"] for row in traces)
        # Preserve empty historical sessions and their IDs/annotations.
    changes = []
    for table in _COLUMNS:
        for identifier, after in planned[table].items():
            before = original[table].get(identifier)
            if before != after:
                changes.append({"table": table, "id": identifier, "before": before, "after": after})
    return {
        "phoenix_version": "19.4.0",
        "schema_digest": _digest(schema),
        "mappings_digest": _digest(mappings),
        "changes": changes,
        "report": report,
        "durable_contexts": contexts,
    }


def dry_run(database, mappings, *, manifest, backup):
    database, manifest, backup = map(Path, (database, manifest, backup))
    if manifest.exists() or backup.exists():
        raise ValueError("manifest and backup destinations must be new files")
    with closing(_connect(database, readonly=True)) as connection:
        connection.execute("BEGIN")
        plan = _plan(connection, mappings)
        descriptor = os.open(backup, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        os.close(descriptor)
        with closing(sqlite3.connect(backup)) as target:
            connection.backup(target)
            if target.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                raise ValueError("backup verification failed")
    plan.update(
        database=str(database.resolve()),
        database_digest=_database_digest(database),
        backup=str(backup.resolve()),
        backup_digest=_database_digest(backup),
    )
    plan["manifest_digest"] = _digest(plan)
    _save_json(manifest, plan, create=True)
    os.chmod(backup, 0o600)
    return plan


def _write(connection, changes, *, rollback=False):
    # Sessions must exist before traces can reference them; reverse for deletion.
    ordered = sorted(changes, key=lambda c: (c["table"] != "project_sessions", c["id"]))
    for change in ordered:
        row = change["before"] if rollback else change["after"]
        if row is None:
            continue
        columns = list(row)
        placeholders = ",".join("?" for _ in columns)
        assignments = ",".join(f"{key}=excluded.{key}" for key in columns if key != "id")
        connection.execute(
            f"INSERT INTO {change['table']} ({','.join(columns)}) VALUES ({placeholders}) "
            f"ON CONFLICT(id) DO UPDATE SET {assignments}",
            tuple(_decode(value) for value in row.values()),
        )
    if rollback:
        for change in reversed(ordered):
            if change["before"] is None:
                connection.execute(f"DELETE FROM {change['table']} WHERE id=?", (change["id"],))


def apply(database, mappings, *, manifest, journal, writers_stopped=False):
    if not writers_stopped:
        raise ValueError("Phoenix writers must be stopped before applying repair")
    plan = json.loads(Path(manifest).read_text())
    digest = plan.pop("manifest_digest")
    if _digest(plan) != digest or str(Path(database).resolve()) != plan["database"]:
        raise ValueError("dry-run manifest changed")
    if _database_digest(database) != plan["database_digest"]:
        raise ValueError("Phoenix changed since dry run")
    if _database_digest(plan["backup"]) != plan["backup_digest"]:
        raise ValueError("verified backup changed")
    if Path(journal).exists():
        raise ValueError("rollback journal destination must be new")
    with closing(_connect(database)) as connection, connection:
        connection.execute("BEGIN EXCLUSIVE")
        current = _plan(connection, mappings)
        if any(current[key] != plan[key] for key in current):
            raise ValueError("dry-run manifest no longer matches")
        journal_data = {
            "database": plan["database"],
            "changes": plan["changes"],
            "manifest_digest": digest,
            "state": "prepared",
            "before_digest": _logical_digest(connection),
            "after_digest": _logical_digest(connection, plan["changes"]),
        }
        journal_data["journal_digest"] = _digest(journal_data)
        _save_json(journal, journal_data, create=True)
        _write(connection, plan["changes"])
        if connection.execute("PRAGMA foreign_key_check").fetchone():
            raise ValueError("repair violates Phoenix relationships")
        connection.commit()
    journal_data.pop("journal_digest")
    journal_data.update(state="applied", database_digest=_database_digest(database))
    journal_data["journal_digest"] = _digest(journal_data)
    _save_json(journal, journal_data)
    return {"changed_rows": len(plan["changes"]), "report": plan["report"]}


def rollback(database, *, journal, writers_stopped=False):
    if not writers_stopped:
        raise ValueError("Phoenix writers must be stopped before rollback")
    data = json.loads(Path(journal).read_text())
    digest = data.pop("journal_digest")
    if (
        _digest(data) != digest
        or data["state"] not in {"prepared", "applied"}
        or data["database"] != str(Path(database).resolve())
    ):
        raise ValueError("rollback journal or Phoenix database changed")
    with closing(_connect(database)) as connection, connection:
        connection.execute("BEGIN EXCLUSIVE")
        current = _logical_digest(connection)
        if current == data["before_digest"]:
            # A crash before apply committed, or after rollback committed.
            pass
        elif current == data["after_digest"]:
            if data["state"] == "applied" and data["database_digest"] != _database_digest(database):
                raise ValueError("rollback journal or Phoenix database changed")
            _write(connection, data["changes"], rollback=True)
            if (
                connection.execute("PRAGMA foreign_key_check").fetchone()
                or _logical_digest(connection) != data["before_digest"]
            ):
                raise ValueError("rollback violates Phoenix relationships or preserved data")
        else:
            raise ValueError("rollback journal or Phoenix database changed")
    data.update(state="rolled_back")
    data["journal_digest"] = _digest(data)
    _save_json(journal, data)

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-local, proof-bound identity backfill. No provider payloads or inferred cycles."""

from __future__ import annotations

import json
from pathlib import Path

from psycopg.types.json import Jsonb

from geonemo.client.agent_runs import AgentTraceContext, AgentTraceRelation

from .phoenix_repair import _digest, _save_json

# Only durable identifiers and identity-bearing fields enter the review manifest.
_QUERIES = {
    "runs": (
        "SELECT id::text, conversation_id::text, deployment_id::text, status, "
        "trace_id, trace_context, trace_root_span_id FROM geonemo_agents.runs ORDER BY id"
    ),
    "deployments": (
        "SELECT id::text, agent_id::text, release_id::text, project_id, "
        "trace_environment, trace_phoenix_project FROM "
        "geonemo_agents.deployments ORDER BY id"
    ),
    "conversations": (
        "SELECT id::text, agent_id::text, deployment_id::text, project_id FROM "
        "geonemo_agents.conversations ORDER BY id"
    ),
    "releases": "SELECT id::text, agent_id::text FROM geonemo_agents.agent_releases ORDER BY id",
    "instances": "SELECT id::text, deployment_id::text FROM geonemo_agents.instances ORDER BY id",
    "relations": (
        "SELECT run_id::text, relation_key, workflow_execution_id, data FROM "
        "geonemo_agents.trace_relations ORDER BY run_id, relation_key"
    ),
    "work": (
        "SELECT id::text, workflow_id::text, record->>'agent_run_id' AS run_id, "
        "record->>'trace_execution_id' AS execution_id, record->'trace_relations' AS"
        " relations FROM geonemo_agents.collection_work_items ORDER BY id"
    ),
    "wakes": (
        "SELECT instance_id::text, id, record->>'execution_id' AS run_id, "
        "record->>'workflow_execution_id' AS execution_id, record->'event_ids' AS "
        "event_ids FROM geonemo_agents.wake_history ORDER BY instance_id, id"
    ),
    "events": "SELECT id, record->'origin' AS origin FROM geonemo_agents.event_journal ORDER BY id",
}


# The retired collection workflows' items (#91). The operator's legacy workflow purge
# drops the table; without it there is no legacy work to read.
_OPTIONAL = {"work": "geonemo_agents.collection_work_items"}


def _present(connection, table):
    return connection.execute("SELECT to_regclass(%s) IS NOT NULL AS present", (table,)).fetchone()[
        "present"
    ]


def snapshot(connection):
    facts = {}
    for name, query in _QUERIES.items():
        table = _OPTIONAL.get(name)
        if table is not None and not _present(connection, table):
            facts[name] = []
            continue
        facts[name] = [dict(row) for row in connection.execute(query)]
    return facts


def plan(facts, *, environment, phoenix_project):
    if (
        not isinstance(environment, str)
        or not 1 <= len(environment) <= 128
        or not isinstance(phoenix_project, str)
        or not 1 <= len(phoenix_project) <= 256
    ):
        raise ValueError("invalid historical deployment trace scope")
    conflicting_deployments = set()
    deployments = {r["id"]: dict(r) for r in facts["deployments"]}
    deployment_changes = []
    for identifier, deployment in deployments.items():
        old = {key: deployment.get(key) for key in ("trace_environment", "trace_phoenix_project")}
        if all(old.values()):
            continue
        proven = [
            row["trace_context"]
            for row in facts["runs"]
            if row["deployment_id"] == identifier and row["trace_context"]
        ]
        scopes = {(ctx["environment"], ctx["phoenix_project"]) for ctx in proven}
        if len(scopes) > 1:
            conflicting_deployments.add(identifier)
            continue  # Conflicting scopes are reported per run below.
        retained_environment, retained_project = next(iter(scopes), (environment, phoenix_project))
        new = {
            "trace_environment": old["trace_environment"] or retained_environment,
            "trace_phoenix_project": old["trace_phoenix_project"] or retained_project,
        }
        if any(
            (ctx["environment"], ctx["phoenix_project"])
            != (new["trace_environment"], new["trace_phoenix_project"])
            for ctx in proven
        ):
            continue
        deployment_changes.append({"deployment_id": identifier, "before": old, "after": new})
        deployment.update(new)

    conversations = {r["id"]: r for r in facts["conversations"]}
    releases = {r["id"]: r for r in facts["releases"]}
    instances = {r["deployment_id"]: r["id"] for r in facts["instances"]}
    events = {r["id"]: r["origin"] or {} for r in facts["events"]}
    runs = {r["id"]: r for r in facts["runs"]}
    changes, mappings, report = [], [], []
    for run in facts["runs"]:
        if run["deployment_id"] in conflicting_deployments and not run["trace_context"]:
            report.append({"run_id": run["id"], "reason": "conflicting_deployment_trace_scope"})
            continue
        existing = run["trace_context"]
        if existing:
            identity = AgentTraceContext.model_validate(existing)
        else:
            if run["status"] in {"queued", "running"}:
                report.append({"run_id": run["id"], "reason": "active_run"})
                continue
            deployment = deployments.get(run["deployment_id"])
            conversation = conversations.get(run["conversation_id"])
            release = releases.get(deployment["release_id"]) if deployment else None
            if (
                not deployment
                or not conversation
                or not release
                or (
                    conversation["deployment_id"],
                    conversation["agent_id"],
                    conversation["project_id"],
                    release["agent_id"],
                )
                != (
                    deployment["id"],
                    deployment["agent_id"],
                    deployment["project_id"],
                    deployment["agent_id"],
                )
            ):
                report.append({"run_id": run["id"], "reason": "conflicting_durable_scope"})
                continue
            identity = AgentTraceContext(
                environment=deployment.get("trace_environment") or environment,
                phoenix_project=deployment.get("trace_phoenix_project") or phoenix_project,
                project_id=deployment["project_id"],
                agent_id=deployment["agent_id"],
                release_id=deployment["release_id"],
                deployment_id=deployment["id"],
                agent_instance_id=instances.get(deployment["id"]),
                conversation_id=conversation["id"],
                run_id=run["id"],
            )
            changes.append(
                {"run_id": run["id"], "before": None, "after": identity.model_dump(mode="json")}
            )
        if run["trace_id"]:
            mappings.append(
                {"context": identity.model_dump(mode="json"), "trace_id": run["trace_id"]}
            )
        else:
            report.append({"run_id": run["id"], "reason": "trace_receipt_absent"})
    associations = []
    for work in facts["work"]:
        if work["run_id"] not in runs:
            continue
        if work["execution_id"]:
            associations.append(
                {
                    "run_id": work["run_id"],
                    "relation": AgentTraceRelation(
                        workflow_execution_id=work["execution_id"],
                        workflow_id=work["workflow_id"],
                        work_item_id=work["id"],
                    ).model_dump(exclude_none=True),
                }
            )
        else:
            report.append(
                {
                    "run_id": work["run_id"],
                    "reason": "work_cycle_unknown",
                    "work_item_id": work["id"],
                }
            )
        for relation in work["relations"] or []:
            associations.append(
                {
                    "run_id": work["run_id"],
                    "relation": AgentTraceRelation.model_validate(relation).model_dump(
                        exclude_none=True
                    ),
                }
            )
    for wake in facts["wakes"]:
        if wake["run_id"] not in runs:
            continue  # Managed wake IDs name workflows, not runs; never infer the cycle.
        if wake["execution_id"]:
            associations.append(
                {
                    "run_id": wake["run_id"],
                    "relation": AgentTraceRelation(
                        workflow_execution_id=wake["execution_id"], wake_id=wake["id"]
                    ).model_dump(exclude_none=True),
                }
            )
        for event_id in wake["event_ids"] or []:
            origin = events.get(event_id, {})
            predecessor = origin.get("run_id")
            if predecessor not in runs:
                continue
            associations.append(
                {
                    "run_id": wake["run_id"],
                    "relation": AgentTraceRelation(
                        workflow_execution_id=wake["execution_id"],
                        wake_id=wake["id"],
                        source_event_id=event_id,
                        predecessor_run_id=predecessor,
                    ).model_dump(exclude_none=True),
                }
            )
            for inherited in origin.get("trace_relations", []):
                relation = AgentTraceRelation.model_validate(inherited).model_copy(
                    update={
                        "wake_id": wake["id"],
                        "source_event_id": event_id,
                        "predecessor_run_id": predecessor,
                    }
                )
                associations.append(
                    {"run_id": wake["run_id"], "relation": relation.model_dump(exclude_none=True)}
                )
    existing = {(row["run_id"], _digest(row["data"])) for row in facts["relations"]}
    unique = {(row["run_id"], _digest(row["relation"])): row for row in associations}
    return {
        "deployments": deployment_changes,
        "contexts": changes,
        "associations": [row for key, row in unique.items() if key not in existing],
        "mappings": mappings,
        "report": report,
    }


def dry_run(store, *, environment, phoenix_project, manifest, backup):
    if Path(manifest).exists() or Path(backup).exists():
        raise ValueError("manifest and backup destinations must be new")
    with store._connect() as connection:
        connection.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
        facts = snapshot(connection)
        database = connection.execute("SELECT current_database() AS name").fetchone()["name"]
    result = plan(facts, environment=environment, phoenix_project=phoenix_project)
    saved = {"database": database, "facts": facts}
    _save_json(backup, saved, create=True)
    if json.loads(Path(backup).read_text()) != saved:
        raise ValueError("durable identity backup verification failed")
    result.update(
        database=database,
        facts_digest=_digest(facts),
        backup=str(Path(backup).resolve()),
        backup_digest=_digest(saved),
    )
    result["manifest_digest"] = _digest(result)
    _save_json(manifest, result, create=True)
    return result


def _lock(connection):
    # A host-local, explicitly stopped-writer operation; no remote mutation surface.
    connection.execute("SET LOCAL lock_timeout='2s'")
    tables = [
        "geonemo_agents." + table
        for table in (
            "runs",
            "deployments",
            "conversations",
            "agent_releases",
            "instances",
            "trace_relations",
            "wake_history",
            "event_journal",
        )
    ]
    # The retired workflow table is locked only where it still exists (#91), as
    # ``snapshot`` reads it only there.
    tables += [table for table in _OPTIONAL.values() if _present(connection, table)]
    connection.execute("LOCK TABLE " + ",".join(tables) + " IN SHARE ROW EXCLUSIVE MODE")


def apply(store, *, manifest, journal, writers_stopped=False):
    if not writers_stopped:
        raise ValueError("Services writers must be stopped before durable backfill")
    result = json.loads(Path(manifest).read_text())
    signature = result.pop("manifest_digest")
    backup = json.loads(Path(result["backup"]).read_text())
    if _digest(result) != signature or _digest(backup) != result["backup_digest"]:
        raise ValueError("durable backfill manifest or verified backup changed")
    with store._connect() as connection:
        _lock(connection)
        facts = snapshot(connection)
        if (
            _digest(facts) != result["facts_digest"]
            or connection.execute("SELECT current_database() AS name").fetchone()["name"]
            != result["database"]
        ):
            raise ValueError("durable records changed since dry run")
        for change in result["deployments"]:
            connection.execute(
                "UPDATE geonemo_agents.deployments SET trace_environment=%s, "
                "trace_phoenix_project=%s WHERE id=%s",
                (
                    change["after"]["trace_environment"],
                    change["after"]["trace_phoenix_project"],
                    change["deployment_id"],
                ),
            )
        for change in result["contexts"]:
            connection.execute(
                "UPDATE geonemo_agents.runs SET trace_context=%s WHERE id=%s AND "
                "trace_context IS NULL",
                (Jsonb(change["after"]), change["run_id"]),
            )
        for row in result["associations"]:
            store._insert_trace_relations(
                connection, row["run_id"], [AgentTraceRelation.model_validate(row["relation"])]
            )
        journal_data = {
            "database": result["database"],
            "deployments": result["deployments"],
            "contexts": result["contexts"],
            "before": facts,
            "after_digest": _digest(snapshot(connection)),
            "state": "prepared",
        }
        journal_data["journal_digest"] = _digest(journal_data)
        _save_json(
            journal, journal_data, create=True
        )  # durable before commit; recoverable after a crash
    journal_data.pop("journal_digest")
    journal_data["state"] = "applied"
    journal_data["journal_digest"] = _digest(journal_data)
    _save_json(journal, journal_data)
    return {
        "deployments": len(result["deployments"]),
        "contexts": len(result["contexts"]),
        "associations": len(result["associations"]),
        "report": result["report"],
    }


def rollback(store, *, journal, writers_stopped=False):
    if not writers_stopped:
        raise ValueError("Services writers must be stopped before durable rollback")
    data = json.loads(Path(journal).read_text())
    signature = data.pop("journal_digest")
    if _digest(data) != signature or data["state"] not in {"prepared", "applied"}:
        raise ValueError("durable rollback journal changed")
    with store._connect() as connection:
        _lock(connection)
        current = snapshot(connection)
        if (
            connection.execute("SELECT current_database() AS name").fetchone()["name"]
            != data["database"]
        ):
            raise ValueError("durable rollback database changed")
        if _digest(current) == _digest(data["before"]):
            pass  # Apply never committed, or rollback committed before its journal update.
        elif _digest(current) == data["after_digest"]:
            for change in data["deployments"]:
                connection.execute(
                    "UPDATE geonemo_agents.deployments SET trace_environment=%s, "
                    "trace_phoenix_project=%s WHERE id=%s",
                    (
                        change["before"]["trace_environment"],
                        change["before"]["trace_phoenix_project"],
                        change["deployment_id"],
                    ),
                )
            for change in data["contexts"]:
                connection.execute(
                    "UPDATE geonemo_agents.runs SET trace_context=%s WHERE id=%s",
                    (Jsonb(change["before"]), change["run_id"]),
                )
            previous = {(row["run_id"], row["relation_key"]) for row in data["before"]["relations"]}
            for row in current["relations"]:
                if (row["run_id"], row["relation_key"]) not in previous:
                    connection.execute(
                        "DELETE FROM geonemo_agents.trace_relations WHERE run_id=%s AND "
                        "relation_key=%s",
                        (row["run_id"], row["relation_key"]),
                    )
            if snapshot(connection) != data["before"]:
                raise ValueError("durable rollback verification failed")
        else:
            raise ValueError("durable records changed since backfill")
    data["state"] = "rolled_back"
    data["journal_digest"] = _digest(data)
    _save_json(journal, data)

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Atomic wake decisions in the existing agents database."""

from __future__ import annotations

import copy
import threading
from contextlib import contextmanager
from datetime import timedelta

from psycopg.rows import tuple_row
from psycopg.types.json import Jsonb

from geonemo.client.source_events import SourceEvent, now

from .wake_models import WaitingState, Wake

EVENT_LOCK = 734_063_076


def apply_event_schema(conn):
    conn.execute("""
        CREATE TABLE IF NOT EXISTS geonemo_agents.event_journal (
            id text PRIMARY KEY, record jsonb NOT NULL, routed boolean NOT NULL DEFAULT false,
            created_at timestamptz NOT NULL DEFAULT now()
        );
        CREATE TABLE IF NOT EXISTS geonemo_agents.waiting_states (
            instance_id uuid PRIMARY KEY REFERENCES geonemo_agents.instances(id),
            record jsonb NOT NULL
        );
        CREATE TABLE IF NOT EXISTS geonemo_agents.wake_history (
            instance_id uuid NOT NULL REFERENCES geonemo_agents.instances(id),
            id text NOT NULL, record jsonb NOT NULL,
            created_at timestamptz NOT NULL DEFAULT now(),
            PRIMARY KEY(instance_id, id)
        );
        CREATE TABLE IF NOT EXISTS geonemo_agents.event_deliveries (
            instance_id uuid NOT NULL REFERENCES geonemo_agents.instances(id),
            event_id text NOT NULL REFERENCES geonemo_agents.event_journal(id),
            decision text NOT NULL, wake_id text,
            created_at timestamptz NOT NULL DEFAULT now(),
            PRIMARY KEY(instance_id, event_id)
        );
        CREATE INDEX IF NOT EXISTS event_journal_unrouted ON geonemo_agents.event_journal
            (created_at) WHERE NOT routed;
        INSERT INTO geonemo_agents.schema_migrations(version) VALUES(9) ON CONFLICT DO NOTHING;
    """)


class MemoryEventStore:
    def __init__(self):
        self.states, self.events, self.deliveries, self.wakes = {}, {}, {}, {}
        self.task_records, self.execution_controls, self.operations = {}, {}, {}
        self._lock = threading.RLock()

    @contextmanager
    def transaction(self):
        with self._lock:
            backup = copy.deepcopy(
                (
                    self.states,
                    self.events,
                    self.deliveries,
                    self.wakes,
                    self.task_records,
                    self.execution_controls,
                    self.operations,
                )
            )
            try:
                yield self
            except BaseException:
                (
                    self.states,
                    self.events,
                    self.deliveries,
                    self.wakes,
                    self.task_records,
                    self.execution_controls,
                    self.operations,
                ) = backup
                raise

    def task(self, task_id):
        return copy.deepcopy(self.task_records.get(task_id))

    def task_save(self, task):
        self.task_records[task.id] = task.model_copy(deep=True)

    def tasks(self, instance_id):
        return sorted(
            [copy.deepcopy(t) for t in self.task_records.values() if t.instance_id == instance_id],
            key=lambda t: (t.created_at, t.id),
        )

    def execution_control(self, instance_id):
        return copy.deepcopy(self.execution_controls.get(instance_id, {}))

    def execution_control_save(self, instance_id, control):
        self.execution_controls[instance_id] = copy.deepcopy(control)

    def operation(self, identifier):
        return copy.deepcopy(self.operations.get(identifier))

    def operation_save(self, identifier, operation):
        self.operations[identifier] = copy.deepcopy(operation)

    def state(self, instance_id):
        return copy.deepcopy(self.states.get(instance_id, WaitingState()))

    def save(self, instance_id, state):
        self.states[instance_id] = state.model_copy(deep=True)
        for wake in [state.pending, state.active]:
            if wake:
                self.history_save(instance_id, wake)

    def history_save(self, instance_id, wake):
        self.wakes[instance_id, wake.id] = wake.model_copy(deep=True)

    def insert(self, event):
        self.events.setdefault(event.id, (event.model_copy(deep=True), False))

    def unrouted(self):
        return [e.model_copy(deep=True) for e, routed in self.events.values() if not routed][:100]

    def is_routed(self, event_id):
        return self.events[event_id][1]

    def routed(self, event_id):
        event, _ = self.events[event_id]
        self.events[event_id] = event, True

    def event(self, event_id):
        return self.events[event_id][0].model_copy(deep=True)

    def decision(self, instance_id, event_id, decision, wake_id=None):
        self.deliveries.setdefault(
            (instance_id, event_id), {"decision": decision, "wake_id": wake_id}
        )

    def history(self, instance_id, limit=50, offset=0):
        rows = [w.model_copy(deep=True) for (i, _), w in self.wakes.items() if i == instance_id]
        rows.sort(key=lambda w: (w.created_at, w.id), reverse=True)
        return rows[offset : offset + limit], len(rows)

    def decisions(self, instance_id, limit=50, offset=0):
        rows = [
            {"event": self.event(e).model_dump(mode="json"), **v}
            for (i, e), v in self.deliveries.items()
            if i == instance_id
        ]
        return rows[::-1][offset : offset + limit], len(rows)

    def stats(self):
        return {
            "unrouted": sum(not routed for _, routed in self.events.values()),
            "pending_wakes": sum(s.pending is not None for s in self.states.values()),
            "failed_wakes": sum(s.operator_required for s in self.states.values()),
            "suppressed": sum(
                v["decision"].startswith("suppressed") for v in self.deliveries.values()
            ),
        }

    def prune(self):
        cutoff = now() - timedelta(days=30)
        completed = {
            (i, w.id)
            for (i, _), w in self.wakes.items()
            if w.completed_at and w.completed_at < cutoff
        }
        self.deliveries = {
            (i, e): v for (i, e), v in self.deliveries.items() if (i, v["wake_id"]) not in completed
        }
        self.wakes = {k: w for k, w in self.wakes.items() if k not in completed}
        referenced = {e for _, e in self.deliveries}
        self.events = {
            i: (e, r)
            for i, (e, r) in self.events.items()
            if not r or e.occurred_at >= cutoff or i in referenced
        }


class PostgresEventStore:
    def __init__(self, agent_store):
        self.agent_store = agent_store
        self.connection = None

    def verify_schema(self):
        with self.agent_store._connect() as conn:
            row = conn.execute(
                "SELECT to_regclass('geonemo_agents.event_journal')::text AS events, "
                "to_regclass('geonemo_agents.waiting_states')::text AS states, "
                "to_regclass('geonemo_agents.event_deliveries')::text AS deliveries, "
                "to_regclass('geonemo_agents.wake_history')::text AS history, "
                "to_regclass('geonemo_agents.execution_tasks')::text AS tasks, "
                "to_regclass('geonemo_agents.execution_controls')::text AS controls, "
                "to_regclass('geonemo_agents.execution_operations')::text AS operations"
            ).fetchone()
        if not row or not all(row.values()):
            raise ConnectionError("event wake schema is unavailable; run database migrate")

    @contextmanager
    def transaction(self):
        # API workers and controller coordinate with the same transaction-scoped
        # lock, including sleep entry, policy changes and event routing.
        with self.agent_store._connect() as conn:
            conn.row_factory = tuple_row
            conn.execute("SELECT pg_advisory_xact_lock(%s)", (EVENT_LOCK,))
            session = PostgresEventStore(self.agent_store)
            session.connection = conn
            yield session

    def state(self, instance_id):
        row = self.connection.execute(
            "SELECT record FROM geonemo_agents.waiting_states WHERE instance_id=%s", (instance_id,)
        ).fetchone()
        return WaitingState.model_validate(row[0]) if row else WaitingState()

    def task(self, task_id):
        from geonemo.reference.orchestration.agent_service.execution import TaskRecord

        row = self.connection.execute(
            "SELECT record FROM geonemo_agents.execution_tasks WHERE id=%s", (task_id,)
        ).fetchone()
        return TaskRecord.model_validate(row[0]) if row else None

    def task_save(self, task):
        self.connection.execute(
            "INSERT INTO geonemo_agents.execution_tasks(id,instance_id,record) VALUES(%s,%s,%s) "
            "ON CONFLICT(id) DO UPDATE SET record=EXCLUDED.record",
            (task.id, task.instance_id, Jsonb(task.model_dump(mode="json"))),
        )

    def tasks(self, instance_id):
        from geonemo.reference.orchestration.agent_service.execution import TaskRecord

        rows = self.connection.execute(
            "SELECT record FROM geonemo_agents.execution_tasks WHERE instance_id=%s "
            "ORDER BY created_at,id",
            (instance_id,),
        ).fetchall()
        return [TaskRecord.model_validate(row[0]) for row in rows]

    def execution_control(self, instance_id):
        row = self.connection.execute(
            "SELECT record FROM geonemo_agents.execution_controls WHERE instance_id=%s",
            (instance_id,),
        ).fetchone()
        return row[0] if row else {}

    def execution_control_save(self, instance_id, control):
        self.connection.execute(
            "INSERT INTO geonemo_agents.execution_controls(instance_id,record) VALUES(%s,%s) "
            "ON CONFLICT(instance_id) DO UPDATE SET record=EXCLUDED.record",
            (instance_id, Jsonb(control)),
        )

    def operation(self, identifier):
        row = self.connection.execute(
            "SELECT record FROM geonemo_agents.execution_operations WHERE id=%s", (identifier,)
        ).fetchone()
        return row[0] if row else None

    def operation_save(self, identifier, operation):
        self.connection.execute(
            "INSERT INTO geonemo_agents.execution_operations(id,record) VALUES(%s,%s) "
            "ON CONFLICT(id) DO UPDATE SET record=EXCLUDED.record",
            (identifier, Jsonb(operation)),
        )

    def save(self, instance_id, state):
        self.connection.execute(
            """
            INSERT INTO geonemo_agents.waiting_states(instance_id, record) VALUES(%s,%s)
            ON CONFLICT(instance_id) DO UPDATE SET record=EXCLUDED.record
        """,
            (instance_id, Jsonb(state.model_dump(mode="json"))),
        )
        for wake in [state.pending, state.active]:
            if wake:
                self.history_save(instance_id, wake)

    def history_save(self, instance_id, wake):
        self.connection.execute(
            """
            INSERT INTO geonemo_agents.wake_history(instance_id, id, record) VALUES(%s,%s,%s)
            ON CONFLICT(instance_id,id) DO UPDATE SET record=EXCLUDED.record
        """,
            (instance_id, wake.id, Jsonb(wake.model_dump(mode="json"))),
        )

    def insert(self, event):
        self.connection.execute(
            "INSERT INTO geonemo_agents.event_journal(id,record) VALUES(%s,%s) "
            "ON CONFLICT DO NOTHING",
            (event.id, Jsonb(event.model_dump(mode="json"))),
        )

    def unrouted(self):
        return [
            SourceEvent.model_validate(r[0])
            for r in self.connection.execute(
                "SELECT record FROM geonemo_agents.event_journal WHERE NOT routed "
                "ORDER BY created_at,id LIMIT 100"
            ).fetchall()
        ]

    def is_routed(self, event_id):
        return self.connection.execute(
            "SELECT routed FROM geonemo_agents.event_journal WHERE id=%s", (event_id,)
        ).fetchone()[0]

    def routed(self, event_id):
        self.connection.execute(
            "UPDATE geonemo_agents.event_journal SET routed=true WHERE id=%s", (event_id,)
        )

    def event(self, event_id):
        row = self.connection.execute(
            "SELECT record FROM geonemo_agents.event_journal WHERE id=%s", (event_id,)
        ).fetchone()
        return SourceEvent.model_validate(row[0])

    def decision(self, instance_id, event_id, decision, wake_id=None):
        self.connection.execute(
            """
            INSERT INTO geonemo_agents.event_deliveries(instance_id,event_id,decision,wake_id)
            VALUES(%s,%s,%s,%s) ON CONFLICT DO NOTHING
        """,
            (instance_id, event_id, decision, wake_id),
        )

    def history(self, instance_id, limit=50, offset=0):
        rows = self.connection.execute(
            "SELECT record FROM geonemo_agents.wake_history "
            "WHERE instance_id=%s ORDER BY created_at DESC,id DESC "
            "LIMIT %s OFFSET %s",
            (instance_id, limit, offset),
        ).fetchall()
        count = self.connection.execute(
            "SELECT count(*) FROM geonemo_agents.wake_history WHERE instance_id=%s", (instance_id,)
        ).fetchone()[0]
        return [Wake.model_validate(r[0]) for r in rows], count

    def decisions(self, instance_id, limit=50, offset=0):
        rows = self.connection.execute(
            "SELECT e.record,d.decision,d.wake_id FROM "
            "geonemo_agents.event_deliveries d JOIN geonemo_agents.event_journal e "
            "ON e.id=d.event_id WHERE d.instance_id=%s ORDER BY d.created_at DESC,e.id DESC "
            "LIMIT %s OFFSET %s",
            (instance_id, limit, offset),
        ).fetchall()
        count = self.connection.execute(
            "SELECT count(*) FROM geonemo_agents.event_deliveries WHERE instance_id=%s",
            (instance_id,),
        ).fetchone()[0]
        return [{"event": r[0], "decision": r[1], "wake_id": r[2]} for r in rows], count

    def stats(self):
        row = self.connection.execute("""
            SELECT (SELECT count(*) FROM geonemo_agents.event_journal WHERE NOT routed),
                (SELECT count(*) FROM geonemo_agents.waiting_states
                    WHERE record->'pending' <> 'null'::jsonb),
                (SELECT count(*) FROM geonemo_agents.waiting_states
                    WHERE record->>'operator_required'='true'),
                (SELECT count(*) FROM geonemo_agents.event_deliveries
                    WHERE decision LIKE 'suppressed%'),
                (SELECT COALESCE(avg(EXTRACT(epoch FROM
                    d.created_at-(e.record->>'occurred_at')::timestamptz)),0)
                    FROM geonemo_agents.event_deliveries d
                    JOIN geonemo_agents.event_journal e ON e.id=d.event_id),
                (SELECT count(*) FROM geonemo_agents.runs r
                    JOIN geonemo_agents.waiting_states s ON s.instance_id=r.instance_id
                    WHERE s.record->>'status'='sleeping' AND r.status='running')
        """).fetchone()
        return dict(
            zip(
                [
                    "unrouted",
                    "pending_wakes",
                    "failed_wakes",
                    "suppressed",
                    "delivery_latency_seconds",
                    "model_runs_while_sleeping",
                ],
                [float(v) for v in row],
                strict=True,
            )
        )

    def prune(self):
        cutoff = now() - timedelta(days=30)
        self.connection.execute(
            """
            DELETE FROM geonemo_agents.event_deliveries d WHERE created_at < %s AND
              (wake_id IS NULL OR EXISTS(SELECT 1 FROM geonemo_agents.wake_history h
                WHERE h.instance_id=d.instance_id AND h.id=d.wake_id
                  AND h.record->>'outcome' IN ('complete','cancelled','failed')))
        """,
            (cutoff,),
        )
        self.connection.execute(
            "DELETE FROM geonemo_agents.wake_history WHERE created_at < %s "
            "AND record->>'outcome' IN ('complete','cancelled','failed')",
            (cutoff,),
        )
        self.connection.execute(
            """
            DELETE FROM geonemo_agents.event_journal e WHERE routed AND created_at < %s
            AND NOT EXISTS(SELECT 1 FROM geonemo_agents.event_deliveries d WHERE d.event_id=e.id)
        """,
            (cutoff,),
        )

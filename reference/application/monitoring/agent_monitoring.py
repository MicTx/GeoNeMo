# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded resource and observable-activity history for hosted agents."""

from __future__ import annotations

import math
import re
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from threading import RLock
from typing import Any

from geonemo.client.agent_records import (  # noqa: F401 - re-exported
    ActivityKind,
    ActivityStatus,
    AgentActivity,
    AgentResourceSample,
    MonitoringModel,
)

_SCHEMA_NAME = re.compile(r"^[a-z_][a-z0-9_]{0,62}$")
_SAFE_SUMMARY_KEYS = frozenset({"summary", "message", "description", "output"})
_SECRET_PATTERN = re.compile(r"(?i)(authorization|api[-_ ]?key|token|secret|password)\s*[:=]\s*\S+")


def sanitize_activity_summary(value: Any) -> str | None:
    """Keep only a short display summary; never retain prompts, arguments, or payloads."""

    if isinstance(value, dict):
        candidate = next((value[key] for key in _SAFE_SUMMARY_KEYS if key in value), None)
    else:
        candidate = value
    if not isinstance(candidate, str):
        return None
    cleaned = _SECRET_PATTERN.sub("[redacted]", candidate.replace("\x00", " "))
    cleaned = " ".join(cleaned.split())
    return cleaned[:2_048] or None


def normalize_phoenix_span(
    span: dict[str, Any],
    *,
    agent_id: str,
    deployment_id: str,
    run_id: str,
) -> AgentActivity:
    """Project one Phoenix/OpenInference span into the product-safe activity contract."""

    context = span.get("context")
    context = context if isinstance(context, dict) else {}
    attributes = span.get("attributes") if isinstance(span.get("attributes"), dict) else {}
    kind_value = str(
        span.get("span_kind") or attributes.get("openinference.span.kind", "agent")
    ).lower()
    if kind_value == "llm":
        kind_value = "model"
    kind = (
        ActivityKind(kind_value)
        if kind_value in {item.value for item in ActivityKind}
        else ActivityKind.AGENT
    )
    status_value = str(span.get("status_code", span.get("status", "succeeded"))).lower()
    status = (
        ActivityStatus.FAILED
        if status_value in {"error", "failed"}
        else ActivityStatus.RUNNING
        if status_value == "running" or (status_value == "unset" and not span.get("end_time"))
        else ActivityStatus.SUCCEEDED
    )
    started_at = datetime.fromisoformat(str(span["start_time"]).replace("Z", "+00:00"))
    ended_raw = span.get("end_time")
    ended_at = datetime.fromisoformat(str(ended_raw).replace("Z", "+00:00")) if ended_raw else None
    duration_ms = max(0.0, (ended_at - started_at).total_seconds() * 1_000) if ended_at else None
    # Provider outputs can contain prompts, credentials and hidden reasoning.
    # Only explicit service-authored display summaries belong in product history.
    summary = sanitize_activity_summary(attributes.get("geonemo.activity.summary"))
    return AgentActivity(
        id=str(context.get("span_id") or span.get("span_id") or uuid.uuid4()),
        agent_id=agent_id,
        deployment_id=deployment_id,
        run_id=run_id,
        trace_id=str(context.get("trace_id") or span.get("trace_id") or "") or None,
        span_id=str(context.get("span_id") or span.get("span_id") or "") or None,
        kind=kind,
        name=str(span.get("name") or kind.value)[:256],
        status=status,
        started_at=started_at,
        ended_at=ended_at,
        duration_ms=duration_ms,
        model=_bounded_optional(attributes.get("llm.model_name"), 256),
        tool=_bounded_optional(attributes.get("tool.name"), 256),
        provider=_bounded_optional(attributes.get("llm.provider"), 128),
        input_tokens=_non_negative_int(attributes.get("llm.token_count.prompt")),
        output_tokens=_non_negative_int(attributes.get("llm.token_count.completion")),
        cost_usd=_non_negative_float(attributes.get("llm.cost.total")),
        summary=summary,
    )


def _bounded_optional(value: Any, limit: int) -> str | None:
    return str(value)[:limit] if value is not None else None


def _non_negative_int(value: Any) -> int | None:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed >= 0 else None


def _non_negative_float(value: Any) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) and parsed >= 0 else None


class MemoryAgentMonitoringStore:
    """Deterministic provider-free store used by API and worker tests."""

    def __init__(
        self,
        *,
        retention_days: int = 7,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self.retention_days = max(1, min(retention_days, 31))
        self.clock = clock
        self._lock = RLock()
        self._samples: dict[str, AgentResourceSample] = {}
        self._activities: dict[str, AgentActivity] = {}

    def record_sample(self, sample: AgentResourceSample) -> bool:
        with self._lock:
            created = sample.id not in self._samples
            self._samples.setdefault(sample.id, sample)
            self.prune()
            return created

    def record_activity(self, activity: AgentActivity) -> bool:
        with self._lock:
            created = activity.id not in self._activities
            self._activities.setdefault(activity.id, activity)
            self.prune()
            return created

    def latest_sample(
        self, agent_id: str, *, deployment_id: str | None = None
    ) -> AgentResourceSample | None:
        with self._lock:
            rows = [
                row
                for row in self._samples.values()
                if row.agent_id == agent_id
                and (deployment_id is None or row.deployment_id == deployment_id)
            ]
        return max(rows, key=lambda row: (row.observed_at, row.id)) if rows else None

    def resource_history(
        self,
        agent_id: str,
        *,
        start: datetime,
        end: datetime,
        deployment_id: str | None = None,
        run_id: str | None = None,
        max_points: int = 600,
    ) -> list[AgentResourceSample]:
        max_points = max(1, min(max_points, 600))
        with self._lock:
            rows = sorted(
                (
                    row
                    for row in self._samples.values()
                    if row.agent_id == agent_id
                    and start <= row.observed_at <= end
                    and (deployment_id is None or row.deployment_id == deployment_id)
                    and (run_id is None or row.run_id == run_id)
                ),
                key=lambda row: (row.observed_at, row.id),
            )
        if len(rows) <= max_points:
            return rows
        stride = math.ceil(len(rows) / max_points)
        return [
            _average_samples(rows[index : index + stride]) for index in range(0, len(rows), stride)
        ]

    def activities(
        self,
        *,
        agent_id: str | None = None,
        deployment_id: str | None = None,
        run_id: str | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
        limit: int = 500,
    ) -> list[AgentActivity]:
        limit = max(1, min(limit, 1_000))
        with self._lock:
            rows = [
                row
                for row in self._activities.values()
                if (agent_id is None or row.agent_id == agent_id)
                and (deployment_id is None or row.deployment_id == deployment_id)
                and (run_id is None or row.run_id == run_id)
                and (start is None or row.started_at >= start)
                and (end is None or row.started_at <= end)
            ]
        rows.sort(key=lambda row: (row.started_at, row.id), reverse=True)
        return rows[:limit]

    def prune(self) -> dict[str, int]:
        cutoff = self.clock().astimezone(UTC) - timedelta(days=self.retention_days)
        with self._lock:
            before_samples = len(self._samples)
            before_activities = len(self._activities)
            self._samples = {
                key: value for key, value in self._samples.items() if value.observed_at >= cutoff
            }
            self._activities = {
                key: value for key, value in self._activities.items() if value.started_at >= cutoff
            }
            return {
                "resource_samples": before_samples - len(self._samples),
                "activities": before_activities - len(self._activities),
            }

    def close(self) -> None:
        return None


def _average_samples(rows: list[AgentResourceSample]) -> AgentResourceSample:
    latest = rows[-1]
    numeric = (
        "cpu_cores",
        "rss_bytes",
        "network_rx_bytes",
        "network_tx_bytes",
        "gpu_utilization_percent",
        "gpu_memory_bytes",
        "gpu_power_watts",
        "gpu_temperature_celsius",
        "gpu_error_count",
    )
    values: dict[str, Any] = {}
    integer_fields = {
        "rss_bytes",
        "network_rx_bytes",
        "network_tx_bytes",
        "gpu_memory_bytes",
        "gpu_error_count",
    }
    for name in numeric:
        available = [getattr(row, name) for row in rows if getattr(row, name) is not None]
        average = sum(available) / len(available) if available else None
        values[name] = round(average) if average is not None and name in integer_fields else average
    return AgentResourceSample(
        id=latest.id,
        agent_id=latest.agent_id,
        deployment_id=latest.deployment_id,
        run_id=latest.run_id,
        observed_at=latest.observed_at,
        **values,
    )


class PostgresAgentMonitoringStore:
    """Small, independently degradable store in the telemetry database."""

    def __init__(
        self,
        dsn: str,
        *,
        schema: str = "telemetry",
        retention_days: int = 7,
        connect_timeout_seconds: int = 5,
    ) -> None:
        if not dsn:
            raise ValueError("monitoring Postgres DSN must not be empty")
        if not _SCHEMA_NAME.fullmatch(schema):
            raise ValueError("monitoring schema must be a safe identifier")
        self.dsn = dsn
        self.schema = schema
        self.retention_days = max(1, min(retention_days, 31))
        self.connect_timeout_seconds = max(1, min(connect_timeout_seconds, 60))

    def _table(self, name: str) -> str:
        return f'"{self.schema}"."{name}"'

    def _connect(self):
        import psycopg
        from psycopg.rows import dict_row

        return psycopg.connect(
            self.dsn,
            connect_timeout=self.connect_timeout_seconds,
            row_factory=dict_row,
        )

    @contextmanager
    def _connection(self) -> Iterator[Any]:
        connection = self._connect()
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def ensure_schema(self) -> None:
        samples = self._table("agent_resource_samples")
        activities = self._table("agent_activities")
        statements = (
            f'CREATE SCHEMA IF NOT EXISTS "{self.schema}"',
            f"""CREATE TABLE IF NOT EXISTS {samples} (
                id uuid PRIMARY KEY, agent_id text NOT NULL, deployment_id text NOT NULL,
                run_id text, observed_at timestamptz NOT NULL, cpu_cores double precision,
                rss_bytes bigint, network_rx_bytes bigint, network_tx_bytes bigint,
                gpu_utilization_percent double precision, gpu_memory_bytes bigint,
                gpu_power_watts double precision, gpu_temperature_celsius double precision,
                gpu_error_count bigint
            )""",
            f"CREATE INDEX IF NOT EXISTS agent_resource_samples_lookup_idx "
            f"ON {samples} (agent_id, deployment_id, observed_at DESC)",
            f"""CREATE TABLE IF NOT EXISTS {activities} (
                id text PRIMARY KEY, agent_id text NOT NULL, deployment_id text NOT NULL,
                run_id text NOT NULL, trace_id text, span_id text, kind text NOT NULL,
                name text NOT NULL, status text NOT NULL, started_at timestamptz NOT NULL,
                ended_at timestamptz, duration_ms double precision, model text, tool text,
                provider text, input_tokens bigint, output_tokens bigint,
                cost_usd double precision, summary text
            )""",
            f"CREATE INDEX IF NOT EXISTS agent_activities_lookup_idx "
            f"ON {activities} (agent_id, run_id, started_at DESC)",
        )
        with self._connection() as connection:
            for statement in statements:
                connection.execute(statement)

    def verify_schema(self) -> None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT to_regclass(%s), to_regclass(%s)",
                (
                    f"{self.schema}.agent_resource_samples",
                    f"{self.schema}.agent_activities",
                ),
            ).fetchone()
        if not row or any(value is None for value in row.values()):
            raise ConnectionError("agent monitoring schema is unavailable; run database migrate")

    def record_sample(self, sample: AgentResourceSample) -> bool:
        table = self._table("agent_resource_samples")
        values = sample.model_dump(mode="python")
        with self._connection() as connection:
            result = connection.execute(
                f"""INSERT INTO {table} ({", ".join(values)})
                VALUES ({", ".join(["%s"] * len(values))}) ON CONFLICT (id) DO NOTHING""",
                tuple(values.values()),
            )
            return bool(result.rowcount)

    def record_activity(self, activity: AgentActivity) -> bool:
        table = self._table("agent_activities")
        values = activity.model_dump(mode="python")
        with self._connection() as connection:
            result = connection.execute(
                f"""INSERT INTO {table} ({", ".join(values)})
                VALUES ({", ".join(["%s"] * len(values))}) ON CONFLICT (id) DO NOTHING""",
                tuple(values.values()),
            )
            return bool(result.rowcount)

    @staticmethod
    def _sample(row: dict[str, Any]) -> AgentResourceSample:
        if isinstance(row.get("id"), uuid.UUID):
            row = {**row, "id": str(row["id"])}
        return AgentResourceSample.model_validate(row)

    @staticmethod
    def _activity(row: dict[str, Any]) -> AgentActivity:
        return AgentActivity.model_validate(row)

    def latest_sample(
        self, agent_id: str, *, deployment_id: str | None = None
    ) -> AgentResourceSample | None:
        table = self._table("agent_resource_samples")
        where = "agent_id=%s" + (" AND deployment_id=%s" if deployment_id else "")
        params: tuple[Any, ...] = (agent_id, deployment_id) if deployment_id else (agent_id,)
        with self._connection() as connection:
            row = connection.execute(
                f"SELECT * FROM {table} WHERE {where} ORDER BY observed_at DESC, id DESC LIMIT 1",
                params,
            ).fetchone()
        return self._sample(dict(row)) if row else None

    def resource_history(
        self,
        agent_id: str,
        *,
        start: datetime,
        end: datetime,
        deployment_id: str | None = None,
        run_id: str | None = None,
        max_points: int = 600,
    ) -> list[AgentResourceSample]:
        table = self._table("agent_resource_samples")
        clauses = ["agent_id=%s", "observed_at >= %s", "observed_at <= %s"]
        params: list[Any] = [agent_id, start, end]
        if deployment_id:
            clauses.append("deployment_id=%s")
            params.append(deployment_id)
        if run_id:
            clauses.append("run_id=%s")
            params.append(run_id)
        with self._connection() as connection:
            rows = connection.execute(
                f"SELECT * FROM {table} WHERE {' AND '.join(clauses)} ORDER BY observed_at, id",
                tuple(params),
            ).fetchall()
        samples = [self._sample(dict(row)) for row in rows]
        max_points = max(1, min(max_points, 600))
        if len(samples) <= max_points:
            return samples
        stride = math.ceil(len(samples) / max_points)
        return [
            _average_samples(samples[index : index + stride])
            for index in range(0, len(samples), stride)
        ]

    def activities(
        self,
        *,
        agent_id: str | None = None,
        deployment_id: str | None = None,
        run_id: str | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
        limit: int = 500,
    ) -> list[AgentActivity]:
        table = self._table("agent_activities")
        clauses: list[str] = []
        params: list[Any] = []
        for column, value in (
            ("agent_id", agent_id),
            ("deployment_id", deployment_id),
            ("run_id", run_id),
            ("started_at >=", start),
            ("started_at <=", end),
        ):
            if value is not None:
                clauses.append(f"{column} %s" if " " in column else f"{column}=%s")
                params.append(value)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        limit = max(1, min(limit, 1_000))
        params.append(limit)
        with self._connection() as connection:
            rows = connection.execute(
                f"SELECT * FROM {table} {where} ORDER BY started_at DESC, id DESC LIMIT %s",
                tuple(params),
            ).fetchall()
        return [self._activity(dict(row)) for row in rows]

    def prune(self) -> dict[str, int]:
        cutoff = datetime.now(UTC) - timedelta(days=self.retention_days)
        with self._connection() as connection:
            samples = connection.execute(
                f"DELETE FROM {self._table('agent_resource_samples')} WHERE observed_at < %s",
                (cutoff,),
            ).rowcount
            activities = connection.execute(
                f"DELETE FROM {self._table('agent_activities')} WHERE started_at < %s",
                (cutoff,),
            ).rowcount
        return {"resource_samples": samples, "activities": activities}

    def close(self) -> None:
        return None

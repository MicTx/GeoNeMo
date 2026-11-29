# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private worker correlating Platform snapshots, DCGM metrics, and Phoenix spans."""

from __future__ import annotations

import json
import math
import re
import time
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx

from geonemo.client.agent_records import DeploymentStatus, RunStatus
from geonemo.core.agent_service_reader import AgentServiceUnavailableError

from .agent_monitoring import (
    AgentResourceSample,
    normalize_phoenix_span,
)

_METRIC = re.compile(
    r"^(?P<name>DCGM_FI_DEV_[A-Z0-9_]+)(?:\{(?P<labels>[^}]*)\})?\s+(?P<value>-?[0-9.eE+]+)$"
)
_LABEL = re.compile(r'([A-Za-z_][A-Za-z0-9_]*)="([^"]*)"')


def read_platform_snapshot(path: Path) -> dict[str, Any]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("schema_version") != 1 or not isinstance(document.get("containers"), list):
        raise ValueError("Platform resource snapshot has an unsupported schema")
    if len(document["containers"]) > 512:
        raise ValueError("Platform resource snapshot is too large")
    for row in document["containers"]:
        if not isinstance(row, dict) or not isinstance(row.get("observations", []), list):
            raise ValueError("Invalid Platform resource observations")
        if len(row.get("observations", [])) > 32:
            raise ValueError("Too many Platform resource observations")
    document["observed_at"] = _observation_time(document["observed_at"])
    return document


def parse_dcgm_metrics(payload: str) -> dict[str, dict[str, float]]:
    by_gpu: dict[str, dict[str, float]] = {}
    for raw in payload.splitlines():
        match = _METRIC.fullmatch(raw.strip())
        if not match:
            continue
        labels = dict(_LABEL.findall(match.group("labels") or ""))
        gpu = labels.get("gpu") or labels.get("GPU")
        if gpu is None:
            continue
        try:
            value = float(match.group("value"))
        except ValueError:
            continue
        if not math.isfinite(value) or value < 0 or value >= 9e18:
            continue
        if match.group("name") == "DCGM_FI_DEV_GPU_UTIL" and value > 100:
            continue
        row = by_gpu.setdefault(gpu, {})
        row[match.group("name")] = value
        if labels.get("UUID"):
            by_gpu[labels["UUID"]] = row
    return by_gpu


def _cpu_cores(stats: dict[str, Any]) -> float | None:
    current = stats.get("cpu_stats") or {}
    previous = stats.get("precpu_stats") or {}
    try:
        cpu_delta = current["cpu_usage"]["total_usage"] - previous["cpu_usage"]["total_usage"]
        system_delta = current["system_cpu_usage"] - previous["system_cpu_usage"]
    except (KeyError, TypeError):
        return None
    online = current.get("online_cpus") or len(
        (current.get("cpu_usage") or {}).get("percpu_usage", [])
    )
    if cpu_delta < 0 or system_delta <= 0 or not online:
        return None
    return max(0.0, cpu_delta / system_delta * online)


def resource_sample(
    entry: dict[str, Any],
    *,
    agent_id: str,
    deployment_id: str,
    run_id: str | None,
    observed_at: datetime,
    dcgm: dict[str, dict[str, float]],
) -> AgentResourceSample:
    stats = entry.get("stats") or {}
    memory = stats.get("memory_stats") or {}
    memory_detail = memory.get("stats") or {}
    networks = stats.get("networks") or {}
    gpu_rows = [dcgm[gpu] for gpu in entry.get("gpu_ids", []) if gpu in dcgm]

    def metric(name: str, *, total: bool = False) -> float | None:
        values = [row[name] for row in gpu_rows if name in row]
        if not values:
            return None
        return sum(values) if total else max(values)

    rss = memory_detail.get("rss")
    if rss is None and memory.get("usage") is not None:
        rss = max(0, int(memory["usage"]) - int(memory_detail.get("cache", 0)))

    def network_counter(name: str) -> int | None:
        values = [value.get(name) for value in networks.values()]
        if not values or any(value is None or int(value) < 0 for value in values):
            return None
        return sum(int(value) for value in values)

    bucket = int(observed_at.timestamp()) // 15
    return AgentResourceSample(
        id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{deployment_id}/{run_id or '-'}/{bucket}")),
        agent_id=agent_id,
        deployment_id=deployment_id,
        run_id=run_id,
        observed_at=observed_at,
        cpu_cores=_cpu_cores(stats),
        rss_bytes=int(rss) if rss is not None else None,
        network_rx_bytes=network_counter("rx_bytes"),
        network_tx_bytes=network_counter("tx_bytes"),
        gpu_utilization_percent=metric("DCGM_FI_DEV_GPU_UTIL"),
        gpu_memory_bytes=(
            round(value * 1024 * 1024)
            if (value := metric("DCGM_FI_DEV_FB_USED", total=True)) is not None
            else None
        ),
        gpu_power_watts=metric("DCGM_FI_DEV_POWER_USAGE", total=True),
        gpu_temperature_celsius=metric("DCGM_FI_DEV_GPU_TEMP"),
        gpu_error_count=(
            round(value)
            if (value := metric("DCGM_FI_DEV_XID_ERRORS", total=True)) is not None
            else None
        ),
    )


def _matches(
    entry: dict[str, Any],
    deployment: Any,
    workspace: str = "default",
    resource_scope: str = "geonemo-services",
) -> bool:
    labels = entry.get("labels") or {}
    if not isinstance(labels, dict):
        return False
    if "nemo.nvidia.com/deployment-name" in labels:
        return (
            labels["nemo.nvidia.com/deployment-name"] == deployment.platform_deployment_name
            and labels.get("nemo.nvidia.com/deployment-workspace") == workspace
            and labels.get("nemo.nvidia.com/container-role") == "server"
            and labels.get("nemo.nvidia.com/resource-scope") == resource_scope
        )
    # Older exchanges use explicit IDs. Arbitrary label values and substrings
    # cannot establish deployment identity.
    return bool(deployment.platform_deployment_id) and (
        labels.get("nmp.nvidia.com/deployment_id") == deployment.platform_deployment_id
    )


def _observation_time(value: Any) -> datetime:
    observed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if observed.tzinfo is None:
        raise ValueError("Resource observations require a timezone")
    return observed.astimezone(UTC)


class AgentMonitor:
    def __init__(
        self,
        agent_service: Any,
        monitoring_store: Any,
        *,
        snapshot_path: Path,
        dcgm_endpoint: str,
        phoenix_endpoint: str,
        phoenix_project: str = "default",
        platform_workspace: str = "default",
        resource_scope: str = "geonemo-services",
        stale_after_seconds: float = 45,
        client: httpx.Client | None = None,
    ) -> None:
        # The agent service's reads (geonemo.core.agent_service_reader).
        self.agent_service = agent_service
        self.monitoring_store = monitoring_store
        self.snapshot_path = snapshot_path
        self.dcgm_endpoint = dcgm_endpoint.rstrip("/")
        self.phoenix_endpoint = phoenix_endpoint.rstrip("/")
        self.phoenix_project = phoenix_project
        self.platform_workspace = platform_workspace
        self.resource_scope = resource_scope
        self.stale_after_seconds = stale_after_seconds
        self.client = client or httpx.Client(timeout=10)
        self._owns_client = client is None
        self._run_offsets: dict[str, int] = {}
        self._span_cursors: dict[str, tuple[str, datetime]] = {}
        self._deployment_offset = 0
        self._live_deployment_offset = 0
        self._live_first = True
        self._phoenix_deadline = 0.0
        self._phoenix_failed = False

    def _dcgm(self) -> dict[str, dict[str, float]]:
        try:
            response = self.client.get(self.dcgm_endpoint + "/metrics")
            response.raise_for_status()
            return parse_dcgm_metrics(response.text)
        except Exception:
            return {}

    def _activities(self, deployment: Any, since: datetime) -> int:
        recorded = 0
        list_runs = getattr(self.agent_service, "list_runs", None)
        if not callable(list_runs):
            return recorded
        offset = self._run_offsets.get(deployment.id, 0)
        # Continue large retained windows on the next worker tick.
        for _run_page in range(10):
            runs, total = list_runs(
                agent_id=deployment.agent_id,
                deployment_id=deployment.id,
                project_id=deployment.project_id,
                from_time=since,
                limit=100,
                offset=offset,
            )
            for run_index, run in enumerate(runs):
                if self._phoenix_failed or time.monotonic() >= self._phoenix_deadline:
                    self._run_offsets[deployment.id] = offset + run_index
                    return recorded
                if not run.trace_id or run.status not in {
                    RunStatus.RUNNING,
                    RunStatus.SUCCEEDED,
                    RunStatus.FAILED,
                    RunStatus.CANCELLED,
                }:
                    continue
                try:
                    cursor = self._span_cursors.get(run.id, (None, since))[0]
                    seen_cursors: set[str] = set()
                    # Match Phoenix 19.4.0's paginated REST contract. Bound hostile
                    # or unexpectedly large responses without following URL cursors.
                    for _page in range(10):
                        remaining = self._phoenix_deadline - time.monotonic()
                        if remaining <= 0:
                            self._run_offsets[deployment.id] = offset + run_index
                            return recorded
                        params = {"trace_id": run.trace_id, "limit": "1000"}
                        if cursor:
                            params["cursor"] = cursor
                        response = self.client.get(
                            f"{self.phoenix_endpoint}/v1/projects/"
                            f"{quote(self.phoenix_project, safe='')}/spans",
                            params=params,
                            timeout=min(2.0, remaining),
                        )
                        response.raise_for_status()
                        document = response.json()
                        if not isinstance(document, dict) or not isinstance(
                            document.get("data"), list
                        ):
                            break
                        for span in document["data"][:1_000]:
                            if not isinstance(span, dict):
                                continue
                            context = span.get("context")
                            if (
                                not isinstance(context, dict)
                                or context.get("trace_id") != run.trace_id
                                or not isinstance(context.get("span_id"), str)
                                or not context["span_id"]
                            ):
                                continue
                            try:
                                activity = normalize_phoenix_span(
                                    span,
                                    agent_id=deployment.agent_id,
                                    deployment_id=deployment.id,
                                    run_id=run.id,
                                )
                                recorded += int(self.monitoring_store.record_activity(activity))
                            except (KeyError, TypeError, ValueError):
                                # A malformed span must not drop its valid siblings.
                                continue
                        cursor = document.get("next_cursor")
                        if not isinstance(cursor, str) or not cursor or cursor in seen_cursors:
                            self._span_cursors.pop(run.id, None)
                            break
                        self._span_cursors[run.id] = (cursor, datetime.now(UTC))
                        seen_cursors.add(cursor)
                except httpx.HTTPError:
                    self._phoenix_failed = True
                    self._run_offsets[deployment.id] = offset + run_index
                    return recorded
                except Exception:
                    continue
            offset += len(runs)
            if not runs or offset >= total:
                self._run_offsets.pop(deployment.id, None)
                break
            self._run_offsets[deployment.id] = offset
        return recorded

    def _resources(self, deployments: list[Any], now: datetime) -> int:
        recorded = 0
        try:
            snapshot = read_platform_snapshot(self.snapshot_path)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return recorded
        if snapshot.get("resource_scope") != self.resource_scope:
            return recorded
        observed_at = snapshot["observed_at"]
        if not timedelta(0) <= now - observed_at <= timedelta(seconds=self.stale_after_seconds):
            return recorded
        dcgm = (
            self._dcgm()
            if any(not row.get("observations") for row in snapshot["containers"])
            else {}
        )
        # Retained container observations can belong to a deployment stopped
        # between polls. Only real measurements in the run interval are linked.
        for deployment in deployments:
            entries = [
                row
                for row in snapshot["containers"]
                if _matches(row, deployment, self.platform_workspace, self.resource_scope)
            ]
            if len(entries) != 1:
                continue
            entry = entries[0]
            runs, _run_total = self.agent_service.list_runs(
                agent_id=deployment.agent_id,
                deployment_id=deployment.id,
                project_id=deployment.project_id,
                from_time=now - timedelta(days=7),
                limit=100,
            )
            running, _running_total = self.agent_service.list_runs(
                agent_id=deployment.agent_id,
                deployment_id=deployment.id,
                project_id=deployment.project_id,
                status=RunStatus.RUNNING,
                limit=100,
            )
            runs = list({run.id: run for run in [*runs, *running]}.values())
            observations = entry.get("observations") or [
                {
                    "observed_at": entry.get("observed_at", observed_at.isoformat()),
                    "stats": entry.get("stats") or {},
                }
            ]
            for observation in reversed(observations):
                try:
                    measured_at = _observation_time(observation["observed_at"])
                    if (
                        not timedelta(0)
                        <= now - measured_at
                        <= timedelta(seconds=self.stale_after_seconds)
                    ):
                        continue
                    matching_runs = [
                        run
                        for run in runs
                        if run.started_at is not None
                        and run.started_at <= measured_at
                        and (run.completed_at is None or measured_at <= run.completed_at)
                        and run.status
                        in {
                            RunStatus.RUNNING,
                            RunStatus.SUCCEEDED,
                            RunStatus.FAILED,
                            RunStatus.CANCELLED,
                        }
                    ]
                    # Concurrent runs share a container: keep fleet measurements
                    # but do not invent a per-run attribution.
                    run_id = matching_runs[0].id if len(matching_runs) == 1 else None
                    sample = resource_sample(
                        {**entry, "stats": observation["stats"]},
                        agent_id=deployment.agent_id,
                        deployment_id=deployment.id,
                        run_id=run_id,
                        observed_at=measured_at,
                        # DCGM is measured now, not historical. Retained CPU/RAM/
                        # network observations must not acquire current GPU data.
                        dcgm=observation.get(
                            "dcgm",
                            dcgm
                            if not entry.get("observations") and entry.get("live", True)
                            else {},
                        ),
                    )
                    if any(
                        value is not None
                        for key, value in sample.model_dump().items()
                        if key not in {"id", "agent_id", "deployment_id", "run_id", "observed_at"}
                    ):
                        recorded += int(self.monitoring_store.record_sample(sample))
                except (ValueError, TypeError, KeyError, AttributeError, OverflowError):
                    continue
        return recorded

    def _activity_page(
        self,
        deployments: list[Any],
        total: int,
        offset: int,
        since: datetime,
        visited: set[str],
    ) -> tuple[int, int]:
        """Advance one cohort without resetting the shared Phoenix limits."""
        recorded = 0
        for deployment in deployments:
            if deployment.id not in visited:
                if self._phoenix_failed or time.monotonic() >= self._phoenix_deadline:
                    break
                visited.add(deployment.id)
                recorded += self._activities(deployment, since)
            offset += 1
        return (0 if offset >= total else offset), recorded

    def process_once(self) -> dict[str, int]:
        counts = {"resource_samples": 0, "activities": 0}
        now = datetime.now(UTC)
        self._span_cursors = {
            key: value
            for key, value in self._span_cursors.items()
            if value[1] >= now - timedelta(days=7)
        }
        deployments, total = self.agent_service.list_all_deployments(
            limit=500, offset=self._deployment_offset
        )
        if not deployments and self._deployment_offset:
            self._deployment_offset = 0
            deployments, total = self.agent_service.list_all_deployments(limit=500, offset=0)
        if not deployments:
            self._deployment_offset = 0
            self.monitoring_store.prune()
            return counts
        # Retained observations also belong to workloads stopped between polls.
        resource_deployments = deployments
        if self._deployment_offset:
            newest, _ = self.agent_service.list_all_deployments(limit=500, offset=0)
            resource_deployments = list(
                {deployment.id: deployment for deployment in [*deployments, *newest]}.values()
            )
        counts["resource_samples"] = self._resources(resource_deployments, now)
        live, live_total = self.agent_service.list_all_deployments(
            status=DeploymentStatus.HEALTHY, limit=500, offset=self._live_deployment_offset
        )
        # Consume ephemeral resources first, then bound optional Phoenix IO.
        # Alternate first turns: neither live traces nor retained history can
        # consume every tick. Both cursors advance independently under one budget.
        self._phoenix_deadline = time.monotonic() + 10
        self._phoenix_failed = False
        pages = [
            ("_live_deployment_offset", live, live_total),
            ("_deployment_offset", deployments, total),
        ]
        if not self._live_first:
            pages.reverse()
        self._live_first = not self._live_first
        visited = set()
        for cursor, rows, size in pages:
            offset, recorded = self._activity_page(
                rows, size, getattr(self, cursor), now - timedelta(days=7), visited
            )
            setattr(self, cursor, offset)
            counts["activities"] += recorded
        # Prune removed deployment state without forgetting unvisited pages.
        if total <= 500:
            ids = {item.id for item in deployments}
            self._run_offsets = {
                key: value for key, value in self._run_offsets.items() if key in ids
            }
        self.monitoring_store.prune()
        return counts

    def run_forever(self, *, interval_seconds: float) -> None:
        while True:
            try:
                self.process_once()
            except AgentServiceUnavailableError:
                # Read over HTTP, the agent service may be briefly unreachable, as while
                # it restarts; the next cycle reads again (#96).
                pass
            time.sleep(interval_seconds)

    def close(self) -> None:
        if self._owns_client:
            self.client.close()

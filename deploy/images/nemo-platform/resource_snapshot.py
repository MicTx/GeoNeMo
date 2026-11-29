# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Atomic, bounded resource exchange emitted inside the Docker-owning Platform service."""

from __future__ import annotations

import json
import math
import os
import re
import threading
import time
import urllib.parse
import urllib.request
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

_MAX_CONTAINERS = 512
_MAX_LABELS = 64
_MAX_OBSERVATIONS = 32
_RETENTION_SECONDS = 45


def _managed(container: Any, resource_scope: str) -> bool:
    labels = (container.attrs.get("Config") or {}).get("Labels") or {}
    scope = labels.get("nemo.nvidia.com/resource-scope")
    if scope is not None:
        return scope == resource_scope and bool(labels.get("nemo.nvidia.com/deployment-name"))
    return labels.get("geonemo.resource_scope") == resource_scope


def _safe_labels(container: Any) -> dict[str, str]:
    labels = (container.attrs.get("Config") or {}).get("Labels") or {}
    allowed = (
        (key, value)
        for key, value in sorted(labels.items())
        if str(key).startswith(("nmp.", "nemo.", "geonemo.")) or "resource_scope" in str(key)
    )
    return {str(key)[:256]: str(value)[:512] for key, value in list(allowed)[:_MAX_LABELS]}


def _gpu_ids(container: Any) -> list[str]:
    requests = (container.attrs.get("HostConfig") or {}).get("DeviceRequests") or []
    result: list[str] = []
    for request in requests:
        capabilities = request.get("Capabilities") or []
        if not any("gpu" in group for group in capabilities if isinstance(group, list)):
            continue
        for value in request.get("DeviceIDs") or []:
            if str(value) not in result:
                result.append(str(value))
    return result[:16]


def container_snapshot(container: Any) -> dict[str, Any]:
    stats = container.stats(stream=False, one_shot=True)
    return {
        "live": True,
        "container_id": str(container.id)[:128],
        "observed_at": stats.get("read") or datetime.now(UTC).isoformat(),
        "name": str(container.name)[:256],
        "labels": _safe_labels(container),
        "gpu_ids": _gpu_ids(container),
        "stats": {
            "read": stats.get("read"),
            "cpu_stats": stats.get("cpu_stats") or {},
            "precpu_stats": stats.get("precpu_stats") or {},
            "memory_stats": stats.get("memory_stats") or {},
            "networks": stats.get("networks") or {},
        },
    }


def _recent_observations(rows: list[dict[str, Any]], now: datetime) -> list[dict[str, Any]]:
    result = []
    for row in rows[-_MAX_OBSERVATIONS:]:
        try:
            observed = datetime.fromisoformat(str(row["observed_at"]).replace("Z", "+00:00"))
            if timedelta(0) <= now - observed <= timedelta(seconds=_RETENTION_SECONDS):
                result.append(row)
        except (ValueError, KeyError, TypeError):
            continue
    return result


def write_atomic_snapshot(
    containers: Iterable[Any],
    *,
    resource_scope: str,
    output: Path,
    dcgm: dict[str, dict[str, float]] | None = None,
    dcgm_observed_at: datetime | None = None,
    reader_gid: int | None = None,
) -> dict[str, Any]:
    previous: dict[str, dict[str, Any]] = {}
    try:
        saved = json.loads(output.read_text(encoding="utf-8"))
        if saved.get("resource_scope") == resource_scope:
            previous = {row["container_id"]: row for row in saved["containers"][:_MAX_CONTAINERS]}
    except (OSError, ValueError, KeyError, TypeError):
        pass
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for container in containers:
        if len(rows) >= _MAX_CONTAINERS:
            break
        try:
            if _managed(container, resource_scope):
                row = container_snapshot(container)
                seen.add(row["container_id"])
                prior = previous.get(row["container_id"], {})
                previous_observations = prior.get("observations", [])
                if previous_observations and not row["stats"].get("precpu_stats"):
                    row["stats"]["precpu_stats"] = previous_observations[-1]["stats"].get(
                        "cpu_stats", {}
                    )
                gpu_fresh = dcgm_observed_at is None or abs(
                    datetime.fromisoformat(row["observed_at"].replace("Z", "+00:00"))
                    - dcgm_observed_at
                ) <= timedelta(seconds=5)
                observations = [
                    *prior.get("observations", []),
                    {
                        "observed_at": row["observed_at"],
                        "stats": row["stats"],
                        "dcgm": {
                            gpu: dcgm[gpu]
                            for gpu in row["gpu_ids"]
                            if dcgm and gpu in dcgm and gpu_fresh
                        },
                    },
                ]
                row["observations"] = _recent_observations(observations, datetime.now(UTC))
                rows.append(row)
        except Exception:
            continue
    now = datetime.now(UTC)
    # Keep recently disappeared workloads until the monitor can consume their
    # last real measurements. No Docker ownership is granted to the consumer.
    for identity, row in previous.items():
        if identity in seen or len(rows) >= _MAX_CONTAINERS:
            continue
        observations = _recent_observations(row.get("observations", []), now)
        if observations:
            row["live"] = False
            row["observations"] = observations
            rows.append(row)
    document = {
        "schema_version": 1,
        "observed_at": now.isoformat(),
        "resource_scope": resource_scope,
        "containers": rows,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(document, stream, sort_keys=True, separators=(",", ":"))
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    # Platform writes as root; Services consumes this private exchange as geonemo.
    # Set the reader group on each replacement, not only on the previous inode.
    if reader_gid is not None:
        os.chown(temporary, -1, reader_gid)
    os.chmod(temporary, 0o640)
    os.replace(temporary, output)
    return document


def _write_dcgm_job_mapping(document: dict[str, Any], directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    current: set[str] = set()
    for row in document["containers"]:
        if not row.get("live", True):
            continue
        workload = str(row["name"]).replace("\n", " ")[:128]
        for gpu_id in row["gpu_ids"]:
            if not gpu_id.isdigit():
                continue
            path = directory / gpu_id
            temporary = directory / f".{gpu_id}.{os.getpid()}.tmp"
            temporary.write_text(workload + "\n", encoding="utf-8")
            os.replace(temporary, path)
            current.add(gpu_id)
    for path in directory.iterdir():
        if path.is_file() and path.name.isdigit() and path.name not in current:
            path.unlink(missing_ok=True)


def _dcgm_snapshot(endpoint: str) -> dict[str, dict[str, float]]:
    # The producer associates optional GPU values at capture time; the consumer
    # cannot apply a current exporter value to a historical container sample.
    allowed = {"GPU_UTIL", "FB_USED", "POWER_USAGE", "GPU_TEMP", "XID_ERRORS"}
    result: dict[str, dict[str, float]] = {}
    try:
        # Exporter's root is an HTML landing page. Keep explicitly configured
        # metric paths, including reverse-proxy paths, intact.
        parsed = urllib.parse.urlsplit(endpoint)
        if parsed.path in {"", "/"}:
            endpoint = urllib.parse.urlunsplit(parsed._replace(path="/metrics"))
        with urllib.request.urlopen(endpoint, timeout=1) as response:
            payload = response.read(1_048_576).decode("utf-8")
        for line in payload.splitlines():
            match = re.fullmatch(r"DCGM_FI_DEV_([A-Z_]+)\{([^}]*)\}\s+([0-9.eE+-]+)", line)
            if not match or match[1] not in allowed:
                continue
            labels = dict(re.findall(r'([A-Za-z_]+)="([^"\n]*)"', match[2]))
            gpu = labels.get("gpu")
            value = float(match[3])
            if gpu is None or not math.isfinite(value) or value < 0 or value >= 9e18:
                continue
            if match[1] == "GPU_UTIL" and value > 100:
                continue
            if gpu not in result and len(result) >= 16:
                continue
            row = result.setdefault(gpu[:128], {})
            row[f"DCGM_FI_DEV_{match[1]}"] = value
            if labels.get("UUID"):
                result[labels["UUID"][:128]] = row
    except (OSError, ValueError):
        return {}
    return result


def start_resource_snapshotter() -> None:
    output_value = os.environ.get("GEONEMO_AGENT_RESOURCE_SNAPSHOT", "").strip()
    resource_scope = os.environ.get("GEONEMO_NEMO_DEPLOYMENTS_RESOURCE_SCOPE", "").strip()
    if not output_value or not resource_scope:
        return
    interval = max(
        1.0,
        min(float(os.environ.get("GEONEMO_AGENT_RESOURCE_INTERVAL_SECONDS", "1")), 5.0),
    )
    output = Path(output_value)
    mapping = output.parent / "dcgm-jobs"
    reader_gid = int(os.environ.get("GEONEMO_AGENT_RESOURCE_READER_GID", "10001"))

    def run() -> None:
        import docker

        client = docker.from_env()
        while True:
            try:
                gpu_observed_at = datetime.now(UTC)
                document = write_atomic_snapshot(
                    client.containers.list(),
                    resource_scope=resource_scope,
                    output=output,
                    reader_gid=reader_gid,
                    dcgm_observed_at=gpu_observed_at,
                    dcgm=_dcgm_snapshot(
                        os.environ.get(
                            "GEONEMO_AGENT_DCGM_ENDPOINT", "http://dcgm-exporter:9400"
                        ).rstrip("/")
                        + "/metrics"
                    ),
                )
                _write_dcgm_job_mapping(document, mapping)
            except Exception:
                pass
            time.sleep(interval)

    threading.Thread(target=run, name="agent-resource-snapshot", daemon=True).start()

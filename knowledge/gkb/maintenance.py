# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reusable GKB worker and maintenance cycles for CLI-managed processes.

Knowledge owns these jobs; the admin CLI runs them.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import unquote, urlparse

import yaml

from .backup import (
    backup_retry_allowed,
    build_knowledge_backup,
    closed_day_backup_verified,
    record_backup_failure,
    record_backup_success,
)
from .compaction import (
    CompactionError,
    cleanup_abandoned_staging,
    compact_catalog_day,
    prune_loose_day,
    reconcile_loose_orphans,
)
from .projectors import (
    ArtifactSearchProjector,
    CompositeProjector,
    ReviewStateProjector,
)
from .summaries import materialize_daily_summaries
from .worker import ArtifactProjectionWorker

if TYPE_CHECKING:  # the runtime composes knowledge; knowledge only takes it as an argument
    from geonemo.core.runtime import ServiceRuntime


def build_projection_worker(runtime: ServiceRuntime) -> ArtifactProjectionWorker:
    if runtime.artifact_catalog is None:
        raise RuntimeError("GKB projection database is unavailable")
    projectors: list[Any] = [
        ArtifactSearchProjector(runtime.artifact_catalog),
        ReviewStateProjector(runtime.artifact_catalog),
    ]
    return ArtifactProjectionWorker(
        runtime.artifact_catalog,
        runtime.repository,
        CompositeProjector(*projectors),
    )


def run_maintenance_cycle(runtime: ServiceRuntime) -> dict[str, Any]:
    """Run safe repeatable maintenance without pruning or resetting canonical data."""
    if runtime.writer_lease is None:
        return _run_maintenance_cycle(runtime)
    with runtime.writer_lease.write_access():
        return _run_maintenance_cycle(runtime)


def _run_maintenance_cycle(runtime: ServiceRuntime) -> dict[str, Any]:
    catalog = runtime.artifact_catalog
    if catalog is None:
        raise RuntimeError("GKB projection database is unavailable")
    repository = runtime.repository
    recovered, reconcile_failed = reconcile_loose_orphans(repository, catalog)
    staging_removed = cleanup_abandoned_staging(repository)
    operational = repository.compact_operational_indexes()
    if runtime.knowledge_sink.idempotency is not None:
        operational["idempotency_shards"] = runtime.knowledge_sink.idempotency.compact()

    settings = runtime.settings
    now = datetime.now(UTC)
    before = now.date()
    if now.hour == 0 and now.minute < settings.gkb_compaction_grace_minutes:
        before -= timedelta(days=1)
    compacted = 0
    failures: list[str] = []
    for project_id, day in catalog.pending_compaction_days(before=before):
        try:
            result = compact_catalog_day(
                repository,
                catalog,
                project_id=project_id,
                day=day,
                target_bytes=settings.gkb_compaction_target_mib * 1024 * 1024,
                max_artifacts=settings.gkb_compaction_max_artifacts,
            )
            compacted += int(not result.duplicate)
        except Exception as exc:  # noqa: BLE001 - partition failures retry next cycle
            failures.append(f"{project_id}/{day}: {type(exc).__name__}: {exc}")

    summarized = 0
    for manifest in sorted(repository.root.glob("projects/*/days/*/*/*/manifest.yaml")):
        day_root = manifest.parent
        if (day_root / "summaries" / "complete.json").is_file():
            continue
        parts = manifest.relative_to(repository.root).parts
        project_id = parts[1]
        day = datetime(int(parts[3]), int(parts[4]), int(parts[5]), tzinfo=UTC).date()
        try:
            materialize_daily_summaries(
                repository,
                runtime.knowledge_sink,
                project_id=project_id,
                day=day,
            )
            summarized += 1
        except Exception as exc:  # noqa: BLE001 - summary retries independently
            failures.append(f"summary {project_id}/{day}: {type(exc).__name__}: {exc}")

    pruned = _prune_verified_loose(runtime, now=now, failures=failures)
    events = _maintain_event_feeds(runtime, failures=failures)

    projection_health = catalog.projection_health()
    repository.update_state(
        latest_projected_sequence=projection_health["contiguous_sequence"],
        projection_first_incomplete_sequence=projection_health["first_incomplete_sequence"],
        projection_dead_letters=len(projection_health["dead_letters"]),
        projection_pending_holes=len(projection_health["pending_holes"]),
        projection_versions=projection_health["projection_versions"],
        embedding_versions=projection_health["embedding_versions"],
        projection_last_heartbeat=max(
            (str(worker["heartbeat_at"]) for worker in projection_health["workers"]),
            default=None,
        ),
    )
    return {
        "reconciled": recovered,
        "reconcile_failed": reconcile_failed,
        "abandoned_staging_removed": staging_removed,
        "operational_indexes": operational,
        "days_compacted": compacted,
        "days_summarized": summarized,
        "pruned_loose_files": pruned,
        "event_feeds": events,
        "failures": failures,
    }


def _maintain_event_feeds(runtime: ServiceRuntime, *, failures: list[str]) -> dict[str, Any]:
    """Sequence interrupted GKB events and drop feed events past their retention.

    A writer that crashed between a canonical write and marking its event ready leaves an
    intent that only this recovery sequences. Pruning also runs, rate-limited, when the
    feeds are read; here it runs even when nothing reads them (decision P92).
    """
    from geonemo.core.events.feed import prune_event_feeds
    from geonemo.core.events.gkb import GkbEventSource

    result: dict[str, Any] = {}
    try:
        result["gkb_recovered"] = GkbEventSource(runtime.repository).recover()
    except Exception as exc:  # noqa: BLE001 - pruning still runs
        failures.append(f"event recovery: {type(exc).__name__}: {exc}")
    result["pruned"] = prune_event_feeds(runtime)
    return result


def _prune_verified_loose(
    runtime: ServiceRuntime,
    *,
    now: datetime,
    failures: list[str],
) -> int:
    """Run only in the single maintenance process, never the backup sidecar."""
    repository = runtime.repository
    settings = runtime.settings
    pruned = 0
    for manifest_path in sorted(repository.root.glob("projects/*/days/*/*/*/manifest.yaml")):
        parts = manifest_path.relative_to(repository.root).parts
        project_id = parts[1]
        day = datetime(int(parts[3]), int(parts[4]), int(parts[5]), tzinfo=UTC).date()
        manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
        if not closed_day_backup_verified(
            repository,
            project_id=project_id,
            day=day,
            minimum_sequence=int(manifest["closure_sequence"]),
            require_versioning=settings.gkb_s3_require_versioning,
            require_object_lock=settings.gkb_s3_require_object_lock,
        ):
            continue
        try:
            pruned += prune_loose_day(
                repository,
                project_id=project_id,
                day=day,
                backup_verified=True,
                grace_days=settings.gkb_loose_retention_days,
                now=now,
            )
        except CompactionError as exc:
            if "grace period" not in str(exc):
                failures.append(f"prune {project_id}/{day}: {exc}")
    return pruned


def run_backup_cycle(
    runtime: ServiceRuntime,
    *,
    backup_closed: bool,
    backup_open: bool,
) -> dict[str, Any]:
    """Back up artifacts without running a second canonical maintenance writer."""
    if runtime.writer_lease is None:
        return _run_backup_cycle(
            runtime,
            backup_closed=backup_closed,
            backup_open=backup_open,
        )
    with runtime.writer_lease.write_access():
        return _run_backup_cycle(
            runtime,
            backup_closed=backup_closed,
            backup_open=backup_open,
        )


def _run_backup_cycle(
    runtime: ServiceRuntime,
    *,
    backup_closed: bool,
    backup_open: bool,
) -> dict[str, Any]:
    if not backup_closed and not backup_open:
        return {
            "backed_up_days": 0,
            "open_recovery_segments": 0,
            "backup_failures": [],
        }
    catalog = runtime.artifact_catalog
    if catalog is None:
        raise RuntimeError("GKB projection database is unavailable")
    repository = runtime.repository
    settings = runtime.settings
    backup = build_knowledge_backup(settings)
    now = datetime.now(UTC)
    backed_up = 0
    open_segments = 0
    failures: list[str] = []

    if backup_closed:
        for manifest_path in sorted(repository.root.glob("projects/*/days/*/*/*/manifest.yaml")):
            parts = manifest_path.relative_to(repository.root).parts
            project_id = parts[1]
            day = datetime(int(parts[3]), int(parts[4]), int(parts[5]), tzinfo=UTC).date()
            manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
            sequence = int(manifest["closure_sequence"])
            if closed_day_backup_verified(
                repository,
                project_id=project_id,
                day=day,
                minimum_sequence=sequence,
                require_versioning=settings.gkb_s3_require_versioning,
                require_object_lock=settings.gkb_s3_require_object_lock,
            ):
                continue
            target = f"{project_id}/{day}"
            if not backup_retry_allowed(
                repository,
                operation="closed-day",
                target=target,
            ):
                continue
            try:
                backup.backup_closed_day(
                    repository,
                    project_id=project_id,
                    day=day,
                    latest_sequence=sequence,
                )
                record_backup_success(
                    repository,
                    operation="closed-day",
                    target=target,
                )
                backed_up += 1
            except Exception as exc:  # noqa: BLE001 - retry state is durable
                record_backup_failure(
                    repository,
                    operation="closed-day",
                    target=target,
                    error=exc,
                )
                failures.append(f"closed-day {target}: {type(exc).__name__}: {exc}")

    if backup_open:
        current_day = now.date()
        for project_id in catalog.projects_for_day(current_day):
            receipt_path = (
                repository.root
                / ".backup"
                / "open"
                / project_id
                / f"{current_day.isoformat()}.json"
            )
            receipt = (
                json.loads(receipt_path.read_text(encoding="utf-8"))
                if receipt_path.is_file()
                else {}
            )
            after_sequence = int(receipt.get("last_sequence") or 0)
            rows = [
                row
                for row in catalog.day_artifacts(project_id, current_day)
                if int(row["commit_sequence"]) > after_sequence
            ]
            paths: list[Path] = []
            for row in rows:
                parsed = urlparse(str(row["artifact_uri"]))
                if parsed.scheme == "file":
                    paths.append(Path(unquote(parsed.path)))
            if not rows or len(paths) != len(rows):
                continue
            target = f"{project_id}/{current_day}"
            if not backup_retry_allowed(
                repository,
                operation="open-segment",
                target=target,
            ):
                continue
            try:
                backup.backup_open_segment(
                    repository,
                    paths=paths,
                    project_id=project_id,
                    day=current_day,
                    first_sequence=min(int(row["commit_sequence"]) for row in rows),
                    last_sequence=max(int(row["commit_sequence"]) for row in rows),
                )
                record_backup_success(
                    repository,
                    operation="open-segment",
                    target=target,
                )
                open_segments += 1
            except Exception as exc:  # noqa: BLE001
                record_backup_failure(
                    repository,
                    operation="open-segment",
                    target=target,
                    error=exc,
                )
                failures.append(f"open-segment {target}: {type(exc).__name__}: {exc}")

    return {
        "backed_up_days": backed_up,
        "open_recovery_segments": open_segments,
        "backup_failures": failures,
    }

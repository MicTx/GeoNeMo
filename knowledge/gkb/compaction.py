# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic, byte-preserving daily compaction for the local GKB corpus."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import yaml

from .artifacts import KnowledgeArtifact
from .repository import FilesystemKnowledgeRepository, LooseFile, PackRange, _safe_component

PACK_SCHEMA = "1.0"
DEFAULT_TARGET_BYTES = 256 * 1024 * 1024
DEFAULT_MAX_ARTIFACTS = 50_000


class CompactionError(RuntimeError):
    """A day could not be compacted without violating history invariants."""


@dataclass(frozen=True)
class CompactionResult:
    project_id: str
    day: date
    artifact_count: int
    canonical_bytes: int
    packs: int
    manifest_path: Path
    duplicate: bool = False


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fsync_dir(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _journal_paths(
    repository: FilesystemKnowledgeRepository,
    project_id: str,
    day: date,
) -> list[Path]:
    project = _safe_component(project_id, field="project_id")
    base = (
        repository.root
        / "projects"
        / project
        / "journal"
        / f"{day:%Y}"
        / f"{day:%m}"
        / f"{day:%d}"
    )
    return sorted(path for path in base.glob("*/*/*.md") if path.is_file())


def _load_and_verify_sources(paths: list[Path]) -> list[tuple[Path, KnowledgeArtifact, bytes]]:
    sources: list[tuple[Path, KnowledgeArtifact, bytes]] = []
    seen: set[str] = set()
    for path in paths:
        raw = path.read_bytes()
        artifact = KnowledgeArtifact.parse(raw.decode("utf-8"))
        if raw != artifact.markdown.encode("utf-8"):
            raise CompactionError(f"{path} is not normalized canonical UTF-8/LF Markdown")
        if artifact.artifact_id in seen:
            raise CompactionError(f"duplicate loose artifact id: {artifact.artifact_id}")
        seen.add(artifact.artifact_id)
        sources.append((path, artifact, raw))
    return sources


@contextmanager
def _day_lock(
    repository: FilesystemKnowledgeRepository,
    project_id: str,
    day: date,
):
    lock_dir = repository.root / "projects" / project_id / "staging"
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock = lock_dir / f".compact-{day.isoformat()}.lock"
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        try:
            age = datetime.now(UTC).timestamp() - lock.stat().st_mtime
        except FileNotFoundError:
            age = timedelta(hours=25).total_seconds()
        if age <= timedelta(hours=24).total_seconds():
            raise CompactionError(
                f"compaction is already running for {project_id}/{day}"
            ) from exc
        lock.unlink(missing_ok=True)
        try:
            descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError as retry_exc:
            raise CompactionError(
                f"compaction lock was claimed concurrently for {project_id}/{day}"
            ) from retry_exc
    try:
        os.write(descriptor, f"{os.getpid()}\n".encode())
        os.fsync(descriptor)
        os.close(descriptor)
        descriptor = None
        yield
    finally:
        if descriptor is not None:
            try:
                os.close(descriptor)
            except OSError:
                pass
        lock.unlink(missing_ok=True)


def compact_day(
    repository: FilesystemKnowledgeRepository,
    *,
    project_id: str,
    day: date,
    sequences: dict[str, int] | None = None,
    closure_sequence: int | None = None,
    target_bytes: int = DEFAULT_TARGET_BYTES,
    max_artifacts: int = DEFAULT_MAX_ARTIFACTS,
    now: datetime | None = None,
) -> CompactionResult:
    """Losslessly concatenate one UTC day's loose artifacts into bounded Markdown packs."""

    project = _safe_component(project_id, field="project_id")
    with _day_lock(repository, project, day):
        return _compact_day_locked(
            repository,
            project_id=project,
            day=day,
            sequences=sequences,
            closure_sequence=closure_sequence,
            target_bytes=target_bytes,
            max_artifacts=max_artifacts,
            now=now,
        )


def _compact_day_locked(
    repository: FilesystemKnowledgeRepository,
    *,
    project_id: str,
    day: date,
    sequences: dict[str, int] | None,
    closure_sequence: int | None,
    target_bytes: int,
    max_artifacts: int,
    now: datetime | None,
) -> CompactionResult:
    """Implementation guarded by the shared-filesystem day lock."""

    if target_bytes < 1024:
        raise ValueError("target_bytes must be at least 1024")
    if max_artifacts < 1:
        raise ValueError("max_artifacts must be positive")
    project = _safe_component(project_id, field="project_id")
    target = (
        repository.root
        / "projects"
        / project
        / "days"
        / f"{day:%Y}"
        / f"{day:%m}"
        / f"{day:%d}"
    )
    if target.exists():
        report = verify_compacted_day(repository, project_id=project, day=day)
        return CompactionResult(
            project,
            day,
            report["artifact_count"],
            report["canonical_bytes"],
            report["pack_count"],
            target / "manifest.yaml",
            duplicate=True,
        )

    sources = _load_and_verify_sources(_journal_paths(repository, project, day))
    if not sources:
        raise CompactionError(f"no loose artifacts for {project} on {day.isoformat()}")
    sequence_map = sequences or {}
    sources.sort(
        key=lambda item: (
            sequence_map.get(item[1].artifact_id, 0),
            item[1].artifact_id,
        )
    )
    effective_sequences: dict[str, int] = {}
    next_fallback = max(sequence_map.values(), default=0) + 1
    for _, artifact, _ in sources:
        sequence = sequence_map.get(artifact.artifact_id)
        if sequence is None:
            sequence = next_fallback
            next_fallback += 1
        effective_sequences[artifact.artifact_id] = sequence

    staging_parent = repository.root / "projects" / project / "staging"
    staging_parent.mkdir(parents=True, exist_ok=True)
    staging = staging_parent / f"compact-{day.isoformat()}-{uuid.uuid4().hex}"
    packs_dir = staging / "packs"
    packs_dir.mkdir(parents=True)
    rows: list[dict[str, Any]] = []
    pack_records: list[dict[str, Any]] = []

    stream = None
    temporary_pack: Path | None = None
    current_rows: list[dict[str, Any]] = []

    def close_pack() -> None:
        nonlocal stream, temporary_pack, current_rows
        if stream is None or temporary_pack is None or not current_rows:
            return
        stream.flush()
        os.fsync(stream.fileno())
        stream.close()
        pack_hash = _sha256(temporary_pack)
        first_sequence = int(current_rows[0]["sequence"])
        last_sequence = int(current_rows[-1]["sequence"])
        name = f"pack-{first_sequence}-{last_sequence}-{pack_hash[:12]}.md"
        final_path = packs_dir / name
        os.replace(temporary_pack, final_path)
        _fsync_dir(packs_dir)
        for row in current_rows:
            row["pack"] = f"packs/{name}"
        rows.extend(current_rows)
        pack_records.append(
            {
                "path": f"packs/{name}",
                "sha256": pack_hash,
                "bytes": final_path.stat().st_size,
                "artifact_count": len(current_rows),
                "first_sequence": first_sequence,
                "last_sequence": last_sequence,
            }
        )
        stream = None
        temporary_pack = None
        current_rows = []

    try:
        for _, artifact, raw in sources:
            boundary = (
                f'<!-- GKB-PACK-ARTIFACT id="{artifact.artifact_id}" '
                f'sha256="{artifact.content_hash}" bytes="{len(raw)}" -->\n'
            ).encode()
            closing = b"\n<!-- /GKB-PACK-ARTIFACT -->\n"
            required = len(boundary) + len(raw) + len(closing)
            if stream is not None and current_rows and (
                stream.tell() + required > target_bytes
                or len(current_rows) >= max_artifacts
            ):
                close_pack()
            if stream is None:
                temporary_pack = packs_dir / f".pack-{len(pack_records):06d}.tmp"
                stream = temporary_pack.open("xb")
                header = (
                    f"<!-- GKB-MARKDOWN-PACK schema={PACK_SCHEMA} "
                    f"project={project} day={day.isoformat()} -->\n\n"
                ).encode()
                stream.write(header)
            stream.write(boundary)
            offset = stream.tell()
            stream.write(raw)
            stream.write(closing)
            current_rows.append(
                {
                    "artifact_id": artifact.artifact_id,
                    "sequence": effective_sequences[artifact.artifact_id],
                    "pack": "",
                    "offset": offset,
                    "length": len(raw),
                    "sha256": artifact.content_hash,
                }
            )
        close_pack()

        index_path = staging / "artifacts.idx.jsonl"
        with index_path.open("xb") as index_stream:
            for row in rows:
                index_stream.write(
                    (json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode(
                        "utf-8"
                    )
                )
            index_stream.flush()
            os.fsync(index_stream.fileno())
        index_hash = _sha256(index_path)
        closed_at = (now or datetime.now(UTC)).astimezone(UTC)
        manifest = {
            "gkb_day_manifest_schema": "1.0",
            "project_id": project,
            "day": day.isoformat(),
            "generation": 1,
            "closure_sequence": closure_sequence
            if closure_sequence is not None
            else max(effective_sequences.values()),
            "artifact_count": len(rows),
            "canonical_bytes": sum(int(row["length"]) for row in rows),
            "index": {"path": "artifacts.idx.jsonl", "sha256": index_hash},
            "packs": pack_records,
            "compactor_version": PACK_SCHEMA,
            "completed_at": closed_at.isoformat().replace("+00:00", "Z"),
        }
        manifest_path = staging / "manifest.yaml"
        with manifest_path.open("xb") as manifest_stream:
            manifest_stream.write(yaml.safe_dump(manifest, sort_keys=False).encode("utf-8"))
            manifest_stream.flush()
            os.fsync(manifest_stream.fileno())
        _fsync_dir(staging)

        _verify_directory(staging, sources=sources)
        target.parent.mkdir(parents=True, exist_ok=True)
        os.replace(staging, target)
        _fsync_dir(target.parent)
        repository.update_state(
            latest_compacted_day=day.isoformat(),
            inventory_verified=True,
        )
        return CompactionResult(
            project,
            day,
            len(rows),
            sum(len(raw) for _, _, raw in sources),
            len(pack_records),
            target / "manifest.yaml",
        )
    except Exception:
        if stream is not None and not stream.closed:
            stream.close()
        shutil.rmtree(staging, ignore_errors=True)
        raise


def compact_catalog_day(
    repository: FilesystemKnowledgeRepository,
    catalog: Any,
    *,
    project_id: str,
    day: date,
    target_bytes: int = DEFAULT_TARGET_BYTES,
    max_artifacts: int = DEFAULT_MAX_ARTIFACTS,
) -> CompactionResult:
    """Compact a catalog-watermarked day and atomically publish packed locators."""

    catalog_rows = catalog.day_artifacts(project_id, day)
    if not catalog_rows:
        raise CompactionError(f"catalog has no artifacts for {project_id} on {day}")
    sequences = {
        str(row["artifact_id"]): int(row["commit_sequence"]) for row in catalog_rows
    }
    hashes = {str(row["artifact_id"]): str(row["content_hash"]) for row in catalog_rows}
    loose_sources = _load_and_verify_sources(_journal_paths(repository, project_id, day))
    loose_hashes = {
        artifact.artifact_id: artifact.content_hash for _, artifact, _ in loose_sources
    }
    if hashes != loose_hashes:
        missing = sorted(hashes.keys() - loose_hashes.keys())
        orphaned = sorted(loose_hashes.keys() - hashes.keys())
        changed = sorted(
            artifact_id
            for artifact_id in hashes.keys() & loose_hashes.keys()
            if hashes[artifact_id] != loose_hashes[artifact_id]
        )
        raise CompactionError(
            "catalog/journal closure set differs "
            f"(missing={missing[:5]}, orphaned={orphaned[:5]}, changed={changed[:5]})"
        )
    closure_sequence = max(sequences.values())
    result = compact_day(
        repository,
        project_id=project_id,
        day=day,
        sequences=sequences,
        closure_sequence=closure_sequence,
        target_bytes=target_bytes,
        max_artifacts=max_artifacts,
    )
    index_path = result.manifest_path.parent / "artifacts.idx.jsonl"
    locators: dict[str, str] = {}
    for line in index_path.read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        row = json.loads(line)
        locators[str(row["artifact_id"])] = PackRange(
            result.manifest_path.parent / str(row["pack"]),
            int(row["offset"]),
            int(row["length"]),
            str(row["sha256"]),
        ).uri()
    catalog.update_artifact_locators(locators, expected_hashes=hashes)
    for artifact_id, locator in locators.items():
        repository.record_locator(artifact_id, locator, hashes[artifact_id])
    catalog.record_compaction(
        project_id=project_id,
        day=day,
        closure_sequence=closure_sequence,
        manifest_path=str(result.manifest_path),
        manifest_hash=_sha256(result.manifest_path),
        artifact_count=result.artifact_count,
        canonical_bytes=result.canonical_bytes,
    )
    repository.update_state(latest_committed_sequence=closure_sequence)
    return result


def _verify_directory(
    day_root: Path,
    *,
    sources: list[tuple[Path, KnowledgeArtifact, bytes]] | None = None,
) -> dict[str, int]:
    manifest = yaml.safe_load((day_root / "manifest.yaml").read_text(encoding="utf-8"))
    index_path = day_root / str(manifest["index"]["path"])
    if _sha256(index_path) != manifest["index"]["sha256"]:
        raise CompactionError("daily artifact index hash mismatch")
    expected_pack_hashes = {
        str(item["path"]): str(item["sha256"]) for item in manifest["packs"]
    }
    for relative, expected in expected_pack_hashes.items():
        if _sha256(day_root / relative) != expected:
            raise CompactionError(f"pack hash mismatch: {relative}")

    rows = [
        json.loads(line)
        for line in index_path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    ids: set[str] = set()
    recovered: dict[str, bytes] = {}
    for row in rows:
        artifact_id = str(row["artifact_id"])
        if artifact_id in ids:
            raise CompactionError(f"artifact appears more than once: {artifact_id}")
        ids.add(artifact_id)
        locator = PackRange(
            day_root / str(row["pack"]),
            int(row["offset"]),
            int(row["length"]),
            str(row["sha256"]),
        )
        with locator.path.open("rb") as stream:
            stream.seek(locator.offset)
            raw = stream.read(locator.length)
        if hashlib.sha256(raw).hexdigest() != locator.content_hash:
            raise CompactionError(f"artifact byte-range hash mismatch: {artifact_id}")
        artifact = KnowledgeArtifact.parse(raw.decode("utf-8"))
        if artifact.artifact_id != artifact_id or artifact.content_hash != locator.content_hash:
            raise CompactionError(f"artifact identity mismatch: {artifact_id}")
        recovered[artifact_id] = raw

    if len(rows) != int(manifest["artifact_count"]):
        raise CompactionError("manifest artifact count does not match index")
    canonical_bytes = sum(len(raw) for raw in recovered.values())
    if canonical_bytes != int(manifest["canonical_bytes"]):
        raise CompactionError("manifest canonical byte count does not match index")
    if sources is not None:
        expected = {artifact.artifact_id: raw for _, artifact, raw in sources}
        if expected.keys() != recovered.keys():
            raise CompactionError("compaction source and recovered artifact sets differ")
        for artifact_id, raw in expected.items():
            if recovered[artifact_id] != raw:
                raise CompactionError(f"compaction changed canonical bytes: {artifact_id}")
    return {
        "artifact_count": len(rows),
        "canonical_bytes": canonical_bytes,
        "pack_count": len(expected_pack_hashes),
    }


def verify_compacted_day(
    repository: FilesystemKnowledgeRepository,
    *,
    project_id: str,
    day: date,
    compare_loose: bool = True,
) -> dict[str, int]:
    project = _safe_component(project_id, field="project_id")
    day_root = (
        repository.root
        / "projects"
        / project
        / "days"
        / f"{day:%Y}"
        / f"{day:%m}"
        / f"{day:%d}"
    )
    if not day_root.is_dir():
        raise CompactionError(f"compacted day is missing: {project}/{day}")
    sources = None
    if compare_loose:
        loose = _journal_paths(repository, project, day)
        if loose:
            sources = _load_and_verify_sources(loose)
    return _verify_directory(day_root, sources=sources)


def prune_loose_day(
    repository: FilesystemKnowledgeRepository,
    *,
    project_id: str,
    day: date,
    backup_verified: bool,
    grace_days: int = 7,
    now: datetime | None = None,
) -> int:
    """Remove only redundant loose representations after every safety gate passes."""

    if not backup_verified:
        raise CompactionError("backup must be verified before loose files may be pruned")
    current = (now or datetime.now(UTC)).astimezone(UTC)
    if current.date() < day + timedelta(days=grace_days):
        raise CompactionError("loose-file verification grace period has not elapsed")
    verify_compacted_day(
        repository,
        project_id=project_id,
        day=day,
        compare_loose=True,
    )
    paths = _journal_paths(repository, project_id, day)
    for path in paths:
        path.unlink()
    day_root = paths[0].parents[2] if paths else None
    if day_root:
        for directory in sorted(
            (path for path in day_root.rglob("*") if path.is_dir()),
            reverse=True,
        ):
            try:
                directory.rmdir()
            except OSError:
                pass
    return len(paths)


def reconcile_loose_orphans(
    repository: FilesystemKnowledgeRepository,
    catalog: Any,
) -> tuple[int, int]:
    """Register durable loose files left behind by a failed catalog transaction."""

    registered = catalog.registered_artifact_ids()
    recovered = failed = 0
    for path in sorted(repository.root.glob("projects/*/journal/*/*/*/*/*/*.md")):
        try:
            artifact = KnowledgeArtifact.parse(path.read_text(encoding="utf-8"))
            if artifact.artifact_id in registered:
                repository.resolve_catalog_orphan(artifact.artifact_id)
                continue
            committed_at = datetime.fromtimestamp(path.stat().st_mtime, tz=UTC)
            catalog.register(
                artifact,
                path.resolve().as_uri(),
                idempotency_key=f"filesystem-reconcile:{artifact.artifact_id}",
                committed_at=committed_at,
            )
            repository.resolve_catalog_orphan(artifact.artifact_id)
            registered.add(artifact.artifact_id)
            recovered += 1
        except Exception:
            failed += 1
    return recovered, failed


def cleanup_abandoned_staging(
    repository: FilesystemKnowledgeRepository,
    *,
    older_than: timedelta = timedelta(hours=24),
    now: datetime | None = None,
) -> int:
    """Remove only unpublished compaction directories older than the safety window."""

    cutoff = (now or datetime.now(UTC)).timestamp() - older_than.total_seconds()
    removed = 0
    for path in repository.root.glob("projects/*/staging/compact-*"):
        if not path.is_dir() or path.stat().st_mtime >= cutoff:
            continue
        shutil.rmtree(path)
        removed += 1
    return removed


def rebuild_catalog_from_filesystem(
    repository: FilesystemKnowledgeRepository,
    catalog: Any,
    *,
    project_id: str | None = None,
    require_empty: bool = True,
) -> tuple[int, int]:
    """Reconstruct catalog rows and projection events from canonical local bytes."""

    existing = catalog.registered_artifact_ids()
    if require_empty and existing:
        raise CompactionError("catalog rebuild requires an empty artifact catalog")
    registered = duplicates = 0
    latest_sequence = 0
    rebuilt_sequences: dict[str, int] = {}
    for artifact, locator in repository.iter_located_artifacts(project_id=project_id):
        if artifact.artifact_id in existing:
            duplicates += 1
            continue
        relative = locator.path.relative_to(repository.root).parts
        if isinstance(locator, LooseFile):
            committed_at = datetime(
                int(relative[3]),
                int(relative[4]),
                int(relative[5]),
                int(relative[6]),
                tzinfo=UTC,
            )
        else:
            committed_at = datetime(
                int(relative[3]),
                int(relative[4]),
                int(relative[5]),
                23,
                59,
                59,
                tzinfo=UTC,
            )
        result = catalog.register(
            artifact,
            locator.uri(),
            idempotency_key=f"catalog-rebuild:{artifact.artifact_id}",
            committed_at=committed_at,
        )
        latest_sequence = max(latest_sequence, result.event_sequence)
        rebuilt_sequences[artifact.artifact_id] = result.event_sequence
        existing.add(artifact.artifact_id)
        registered += int(not result.duplicate)
        duplicates += int(result.duplicate)
    repository.update_state(
        **(
            {"latest_committed_sequence": latest_sequence}
            if latest_sequence
            else {}
        ),
        catalog_reconciliation_required=False,
        unregistered_artifact_count=0,
    )
    idempotency = getattr(repository, "root", None)
    cache_receipts = getattr(catalog, "cache_idempotency_receipts", None)
    if idempotency is not None and cache_receipts is not None:
        from .operations import FilesystemIdempotencyJournal

        journal = FilesystemIdempotencyJournal(idempotency)
        receipts = list(journal.iter_committed())
        cache_receipts(receipts)
        for receipt in receipts:
            sequence = rebuilt_sequences.get(receipt.artifact_id)
            locator = repository.locate(receipt.artifact_id)
            if sequence and locator is not None and receipt.content_hash:
                journal.finalize(
                    receipt,
                    content_hash=receipt.content_hash,
                    artifact_uri=locator.uri(),
                    event_sequence=sequence,
                )
    return registered, duplicates

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Content-addressed factual snapshots in consumer-owned local workspaces."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import stat
import time
import uuid
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SNAPSHOT_SCHEMA = "spatial-catalog-snapshot/v1"
DEFAULT_PROJECTION = (
    "collection",
    "source_id",
    "source_locator",
    "source_checksum",
    "footprint",
    "acquired_start",
    "acquired_end",
    "scene_id",
    "platform",
    "sensor",
    "modality",
    "product",
    "geometry_basis",
    "horizontal_accuracy_m",
    "quality_flags",
    "metadata",
    "created_at",
    "updated_at",
)
_NAME = re.compile(r"[^A-Za-z0-9_.-]+")


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _json_ready(value: Any) -> Any:
    if isinstance(value, datetime):
        return _timestamp(value)
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("canonical values must be finite")
    return value


def _timestamp(value: datetime | str | None) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    elif isinstance(value, datetime):
        parsed = value
    else:
        raise TypeError(f"unsupported timestamp type: {type(value).__name__}")
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _geometry_wkb_hex(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        # PostGIS emits normalized, big-endian EWKB as hex.
        return value.lower()
    if not isinstance(value, dict):
        raise TypeError("footprint must be GeoJSON, canonical WKB hex, or null")
    from shapely import normalize, wkb
    from shapely.geometry import shape

    geometry = normalize(shape(value))
    if geometry.is_empty or not geometry.is_valid:
        raise ValueError("footprint must be a non-empty valid geometry")
    return wkb.dumps(
        geometry,
        hex=True,
        big_endian=True,
        output_dimension=2,
        include_srid=True,
        srid=4326,
    ).lower()


def canonical_record(record: dict[str, Any], projection: tuple[str, ...]) -> dict[str, Any]:
    """Return the stable factual bytes used by fake and PostGIS adapters."""
    result: dict[str, Any] = {}
    for field_name in projection:
        value = record.get(field_name)
        if field_name == "footprint":
            value = _geometry_wkb_hex(value)
        elif field_name in {"acquired_start", "acquired_end", "created_at", "updated_at"}:
            value = _timestamp(value)
        elif isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"{field_name} must be finite")
        result[field_name] = value
    return result


def canonical_filter_sha256(filters: dict[str, Any]) -> str:
    return hashlib.sha256(_canonical_json(_json_ready(filters))).hexdigest()


@dataclass(frozen=True)
class SnapshotRequest:
    collection: str
    filters: dict[str, Any] = field(default_factory=dict)
    projection: tuple[str, ...] = DEFAULT_PROJECTION
    projection_version: str = "factual-v1"
    required_fields: tuple[str, ...] = ()
    page_size: int = 1000

    def __post_init__(self) -> None:
        if not self.collection:
            raise ValueError("snapshot collection is required")
        if not 1 <= self.page_size <= 5000:
            raise ValueError("snapshot page_size must be between 1 and 5000")
        if "collection" not in self.projection or "source_id" not in self.projection:
            raise ValueError("snapshot projection must include collection and source_id")
        unknown_projection = set(self.projection) - set(DEFAULT_PROJECTION)
        if unknown_projection:
            raise ValueError(
                f"snapshot projection contains unknown factual fields: {sorted(unknown_projection)}"
            )
        unknown = set(self.required_fields) - set(self.projection)
        if unknown:
            raise ValueError(f"required fields are absent from projection: {sorted(unknown)}")

    @property
    def filter_sha256(self) -> str:
        return canonical_filter_sha256(self.filters)


@dataclass(frozen=True)
class SnapshotManifest:
    schema: str
    collection: str
    filter_sha256: str
    projection_version: str
    projection: tuple[str, ...]
    record_count: int
    first_source_id: str | None
    last_source_id: str | None
    content_sha256: str
    data_sha256: str
    missing_field_counts: dict[str, int]
    created_at: str
    page_count: int
    byte_count: int
    duration_ms: int

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> SnapshotManifest:
        return cls(
            **{
                **value,
                "projection": tuple(value["projection"]),
                "missing_field_counts": dict(value["missing_field_counts"]),
            }
        )

    def provenance(
        self,
        *,
        algorithm: str,
        limitations: Iterable[str] = (),
    ) -> SnapshotProvenance:
        return SnapshotProvenance(
            schema=self.schema,
            collection=self.collection,
            filter_sha256=self.filter_sha256,
            projection_version=self.projection_version,
            snapshot_sha256=self.content_sha256,
            algorithm=algorithm,
            record_count=self.record_count,
            missing_field_counts=dict(self.missing_field_counts),
            limitations=tuple(str(item) for item in limitations),
        )


@dataclass(frozen=True)
class SnapshotProvenance:
    """Bounded GKB provenance without catalog bodies or procedural indexes."""

    schema: str
    collection: str
    filter_sha256: str
    projection_version: str
    snapshot_sha256: str
    algorithm: str
    record_count: int
    missing_field_counts: dict[str, int]
    limitations: tuple[str, ...]

    def model_dump(self) -> dict[str, Any]:
        return asdict(self)


class SnapshotBuildError(RuntimeError):
    def __init__(self, message: str, *, correlation_id: str | None = None) -> None:
        self.correlation_id = correlation_id or uuid.uuid4().hex
        super().__init__(f"{message} [correlation_id={self.correlation_id}]")


class SnapshotWorkspace:
    """Private, atomic snapshot storage owned by one consumer algorithm."""

    def __init__(
        self,
        root: str | Path,
        *,
        consumer: str,
        algorithm_version: str,
    ) -> None:
        self.root = Path(root)
        self.consumer = self._safe_name(consumer)
        self.algorithm_version = self._safe_name(algorithm_version)
        self.base = self.root / "spatial_snapshots" / self.consumer / self.algorithm_version
        self.staging = self.base / ".staging"
        self.staging.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(self.base, 0o700)
        os.chmod(self.staging, 0o700)

    @staticmethod
    def _safe_name(value: str) -> str:
        cleaned = _NAME.sub("-", value).strip(".-")
        if not cleaned:
            raise ValueError("workspace names must contain a safe character")
        return cleaned[:128]

    def _final_path(self, request: SnapshotRequest, digest: str) -> Path:
        collection = self._safe_name(request.collection)
        return self.base / collection / request.filter_sha256 / digest

    def snapshot_path(self, request: SnapshotRequest, digest: str) -> Path:
        """Resolve one published snapshot without exposing workspace layout."""
        path = self._final_path(request, digest)
        if not path.is_dir():
            raise FileNotFoundError(f"snapshot is not published: {digest}")
        return path

    def publish(
        self,
        request: SnapshotRequest,
        pages: Iterable[list[dict[str, Any]]],
    ) -> SnapshotManifest:
        """Stage bounded pages and atomically expose a validated manifest."""
        started = time.monotonic()
        stage = self.staging / uuid.uuid4().hex
        stage.mkdir(mode=0o700)
        data_path = stage / "records.jsonl"
        identity = hashlib.sha256()
        identity.update(
            _canonical_json(
                {
                    "schema": SNAPSHOT_SCHEMA,
                    "collection": request.collection,
                    "filter_sha256": request.filter_sha256,
                    "projection_version": request.projection_version,
                    "projection": request.projection,
                }
            )
        )
        identity.update(b"\n")
        data_digest = hashlib.sha256()
        count = 0
        page_count = 0
        byte_count = 0
        first_source_id: str | None = None
        last_source_id: str | None = None
        last_key: tuple[str, str] | None = None
        tracked = {
            "footprint",
            "acquired_start",
            "source_locator",
            *request.required_fields,
        }
        missing = {field_name: 0 for field_name in sorted(tracked)}
        try:
            with data_path.open("xb") as stream:
                os.chmod(data_path, 0o600)
                for page in pages:
                    page_count += 1
                    if len(page) > request.page_size:
                        raise SnapshotBuildError(
                            f"adapter emitted {len(page)} rows for page_size={request.page_size}"
                        )
                    for raw_record in page:
                        record = canonical_record(raw_record, request.projection)
                        key = (str(record["collection"]), str(record["source_id"]))
                        if key[0] != request.collection:
                            raise SnapshotBuildError("adapter emitted a different collection")
                        if last_key is not None and key <= last_key:
                            raise SnapshotBuildError("snapshot records are not strictly ordered")
                        last_key = key
                        first_source_id = first_source_id or key[1]
                        last_source_id = key[1]
                        for field_name in missing:
                            if raw_record.get(field_name) is None:
                                missing[field_name] += 1
                        line = _canonical_json(record) + b"\n"
                        stream.write(line)
                        identity.update(line)
                        data_digest.update(line)
                        byte_count += len(line)
                        count += 1
                stream.flush()
                os.fsync(stream.fileno())
            manifest = SnapshotManifest(
                schema=SNAPSHOT_SCHEMA,
                collection=request.collection,
                filter_sha256=request.filter_sha256,
                projection_version=request.projection_version,
                projection=request.projection,
                record_count=count,
                first_source_id=first_source_id,
                last_source_id=last_source_id,
                content_sha256=identity.hexdigest(),
                data_sha256=data_digest.hexdigest(),
                missing_field_counts=missing,
                created_at=datetime.now(UTC).isoformat(),
                page_count=page_count,
                byte_count=byte_count,
                duration_ms=max(0, int((time.monotonic() - started) * 1000)),
            )
            manifest_path = stage / "manifest.json"
            with manifest_path.open("xb") as stream:
                os.chmod(manifest_path, 0o600)
                stream.write(_canonical_json(asdict(manifest)) + b"\n")
                stream.flush()
                os.fsync(stream.fileno())
            self._verify_stage(stage, manifest)
            final = self._final_path(request, manifest.content_sha256)
            collection_dir = self.base / self._safe_name(request.collection)
            collection_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
            os.chmod(collection_dir, 0o700)
            filter_dir = collection_dir / request.filter_sha256
            filter_dir.mkdir(exist_ok=True, mode=0o700)
            os.chmod(filter_dir, 0o700)
            try:
                stage.rename(final)
            except OSError as exc:
                if not final.is_dir():
                    raise
                existing = self.load_manifest(final)
                if _manifest_identity(existing) != _manifest_identity(manifest):
                    raise SnapshotBuildError(
                        "content-addressed publication conflict"
                    ) from exc
                shutil.rmtree(stage)
                manifest = existing
            return manifest
        except SnapshotBuildError:
            raise
        except Exception as exc:
            raise SnapshotBuildError(f"snapshot staging failed: {type(exc).__name__}") from exc

    @staticmethod
    def load_manifest(path: str | Path) -> SnapshotManifest:
        manifest_path = Path(path) / "manifest.json"
        return SnapshotManifest.from_dict(json.loads(manifest_path.read_text(encoding="utf-8")))

    @staticmethod
    def _verify_stage(stage: Path, manifest: SnapshotManifest) -> None:
        data_path = stage / "records.jsonl"
        digest = hashlib.sha256()
        count = 0
        with data_path.open("rb") as stream:
            for line in stream:
                json.loads(line)
                digest.update(line)
                count += 1
        if count != manifest.record_count or digest.hexdigest() != manifest.data_sha256:
            raise SnapshotBuildError("staged data failed manifest validation")

    @contextmanager
    def lease(self, snapshot_path: str | Path) -> Iterator[Path]:
        path = Path(snapshot_path).resolve()
        base = self.base.resolve()
        if base not in path.parents:
            raise ValueError("snapshot lease must remain inside the consumer workspace")
        lease = path / "LEASE"
        lease.touch(exist_ok=True, mode=0o600)
        try:
            yield path
        finally:
            lease.unlink(missing_ok=True)

    def cleanup(
        self,
        *,
        max_age_seconds: int,
        max_bytes: int,
        abandoned_stage_age_seconds: int = 86_400,
        now: float | None = None,
    ) -> dict[str, int]:
        """Prune only inactive procedural snapshots inside this workspace."""
        if min(max_age_seconds, max_bytes, abandoned_stage_age_seconds) < 0:
            raise ValueError("snapshot retention limits must be non-negative")
        clock = time.time() if now is None else now
        removed_staging = 0
        removed_snapshots = 0
        reclaimed_bytes = 0
        for stage in list(self.staging.iterdir()):
            if stage.is_dir() and clock - stage.stat().st_mtime > abandoned_stage_age_seconds:
                size = _tree_size(stage)
                shutil.rmtree(stage)
                removed_staging += 1
                reclaimed_bytes += size
        snapshots: list[tuple[float, int, Path]] = []
        for manifest in self.base.glob("*/*/*/manifest.json"):
            path = manifest.parent
            if (path / "LEASE").exists():
                continue
            size = _tree_size(path)
            snapshots.append((manifest.stat().st_mtime, size, path))
        total = sum(size for _, size, _ in snapshots)
        for modified, size, path in sorted(snapshots):
            expired = clock - modified > max_age_seconds
            over_budget = total > max_bytes
            if not expired and not over_budget:
                continue
            shutil.rmtree(path)
            total -= size
            removed_snapshots += 1
            reclaimed_bytes += size
        return {
            "removed_staging": removed_staging,
            "removed_snapshots": removed_snapshots,
            "reclaimed_bytes": reclaimed_bytes,
        }


def _tree_size(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def _manifest_identity(manifest: SnapshotManifest) -> tuple[Any, ...]:
    return (
        manifest.schema,
        manifest.collection,
        manifest.filter_sha256,
        manifest.projection_version,
        manifest.projection,
        manifest.record_count,
        manifest.first_source_id,
        manifest.last_source_id,
        manifest.content_sha256,
        manifest.data_sha256,
        manifest.missing_field_counts,
    )


def private_mode(path: str | Path) -> bool:
    return stat.S_IMODE(Path(path).stat().st_mode) & 0o077 == 0

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""S3 backup and empty-root restore for the operational local GKB corpus."""

from __future__ import annotations

import hashlib
import json
import os
import tarfile
import tempfile
import time
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path, PurePosixPath
from typing import Any, Protocol, runtime_checkable

from geonemo.core.parts import GkbOperations, environment_parts

from .artifacts import KnowledgeArtifact
from .compaction import verify_compacted_day
from .repository import FilesystemKnowledgeRepository, UnsafeRepositoryPathError


class BackupError(RuntimeError):
    """Backup verification or restore safety failed."""


class _HashingReader:
    def __init__(self, stream: Any, digest: Any) -> None:
        self.stream = stream
        self.digest = digest

    def read(self, size: int = -1) -> bytes:
        data = self.stream.read(size)
        self.digest.update(data)
        return data


class _HashingWriter:
    def __init__(self, stream: Any, digest: Any) -> None:
        self.stream = stream
        self.digest = digest

    def write(self, data: bytes) -> int:
        self.digest.update(data)
        return self.stream.write(data)


@dataclass(frozen=True)
class BackupResult:
    objects: int
    bytes: int
    latest_sequence: int
    completed_at: datetime


@runtime_checkable
class KnowledgeBackup(Protocol):
    def backup_closed_day(
        self,
        repository: FilesystemKnowledgeRepository,
        *,
        project_id: str,
        day: date,
        latest_sequence: int,
    ) -> BackupResult: ...

    def backup_open_segment(
        self,
        repository: FilesystemKnowledgeRepository,
        *,
        paths: Iterable[Path],
        project_id: str,
        day: date,
        first_sequence: int,
        last_sequence: int,
    ) -> BackupResult: ...

    def restore(
        self,
        target_root: str | Path,
        *,
        snapshot: str | None = None,
    ) -> FilesystemKnowledgeRepository: ...


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def record_backup_failure(
    repository: FilesystemKnowledgeRepository,
    *,
    operation: str,
    target: str,
    error: Exception,
) -> None:
    """Persist retry/dead-letter diagnostics without affecting canonical writes."""

    path = repository.root / ".backup" / "failures.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    attempts = 1
    if path.is_file():
        try:
            previous: dict[str, Any] | None = None
            for line in path.read_text(encoding="utf-8").splitlines():
                candidate = json.loads(line)
                if (
                    candidate.get("operation") == operation
                    and candidate.get("target") == target
                ):
                    previous = candidate
            if previous and not previous.get("resolved"):
                attempts = int(previous.get("attempt") or 0) + 1
        except (OSError, ValueError, json.JSONDecodeError):
            attempts = 1
    delay = min(3600, 2 ** min(attempts, 12))
    failed_at = datetime.now(UTC)
    row = {
        "schema": "1.0",
        "operation": operation,
        "target": target,
        "error": f"{type(error).__name__}: {error}"[:4000],
        "attempt": attempts,
        "failed_at": failed_at.isoformat().replace("+00:00", "Z"),
        "next_retry_at": datetime.fromtimestamp(
            failed_at.timestamp() + delay,
            tz=UTC,
        ).isoformat().replace("+00:00", "Z"),
        "dead_letter": attempts >= 8,
    }
    with path.open("ab") as stream:
        stream.write(
            (json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode()
        )
        stream.flush()
        os.fsync(stream.fileno())
    summary = backup_failure_summary(repository)
    repository.update_state(
        backup_unresolved_failures=summary["unresolved"],
        backup_dead_letters=summary["dead_letters"],
    )


def record_backup_success(
    repository: FilesystemKnowledgeRepository,
    *,
    operation: str,
    target: str,
) -> None:
    """Resolve an earlier backup failure while retaining its persistent history."""

    path = repository.root / ".backup" / "failures.jsonl"
    if not path.is_file():
        return
    row = {
        "schema": "1.0",
        "operation": operation,
        "target": target,
        "resolved": True,
        "resolved_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
    }
    with path.open("ab") as stream:
        stream.write(
            (json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode()
        )
        stream.flush()
        os.fsync(stream.fileno())
    summary = backup_failure_summary(repository)
    repository.update_state(
        backup_unresolved_failures=summary["unresolved"],
        backup_dead_letters=summary["dead_letters"],
    )


def backup_failure_summary(
    repository: FilesystemKnowledgeRepository,
) -> dict[str, Any]:
    path = repository.root / ".backup" / "failures.jsonl"
    latest: dict[tuple[str, str], dict[str, Any]] = {}
    if path.is_file():
        try:
            for line in path.read_text(encoding="utf-8").splitlines():
                if line:
                    row = json.loads(line)
                    latest[(str(row["operation"]), str(row["target"]))] = row
        except (OSError, ValueError, json.JSONDecodeError):
            return {"unresolved": 0, "dead_letters": 0, "targets": []}
    unresolved = [row for row in latest.values() if not row.get("resolved")]
    return {
        "unresolved": len(unresolved),
        "dead_letters": sum(bool(row.get("dead_letter")) for row in unresolved),
        "targets": unresolved,
    }


def backup_retry_allowed(
    repository: FilesystemKnowledgeRepository,
    *,
    operation: str,
    target: str,
) -> bool:
    """Apply persisted backoff and dead-letter state across process restarts."""

    path = repository.root / ".backup" / "failures.jsonl"
    if not path.is_file():
        return True
    latest: dict[str, Any] | None = None
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row.get("operation") == operation and row.get("target") == target:
                latest = row
    except (OSError, ValueError, json.JSONDecodeError):
        return True
    if not latest or latest.get("resolved"):
        return True
    if latest.get("dead_letter"):
        return False
    retry_at = datetime.fromisoformat(
        str(latest["next_retry_at"]).replace("Z", "+00:00")
    )
    return datetime.now(UTC) >= retry_at


class S3KnowledgeBackup:
    """Backup-only S3 adapter; it is intentionally not a KnowledgeRepository."""

    def __init__(
        self,
        *,
        bucket: str,
        prefix: str = "gkb",
        endpoint_url: str | None = None,
        access_key: str | None = None,
        secret_key: str | None = None,
        region: str | None = None,
        require_versioning: bool = False,
        require_object_lock: bool = False,
        declared_rpo_seconds: int = 300,
        client: Any | None = None,
        operations: tuple[GkbOperations, ...] | None = None,
    ) -> None:
        # The parts' directories under .operations/; by default from the parts list in
        # the environment.
        self.operations = operations
        self.bucket = bucket
        self.prefix = prefix.strip("/")
        self.require_versioning = require_versioning
        self.require_object_lock = require_object_lock
        self.declared_rpo_seconds = declared_rpo_seconds
        if client is None:
            try:
                import boto3
            except ImportError as exc:  # pragma: no cover - optional dependency
                raise ImportError("S3 GKB backup requires the 'gkb' extra") from exc
            client = boto3.client(
                "s3",
                endpoint_url=endpoint_url,
                aws_access_key_id=access_key or None,
                aws_secret_access_key=secret_key or None,
                region_name=region,
            )
        self.client = client

    def _part_operations(self) -> tuple[GkbOperations, ...]:
        if self.operations is not None:
            return self.operations
        return tuple(environment_parts().gkb_operations)

    def validate_bucket_protection(self) -> None:
        if self.require_versioning:
            response = self.client.get_bucket_versioning(Bucket=self.bucket)
            if response.get("Status") != "Enabled":
                raise BackupError("S3 bucket versioning is required but not enabled")
        if self.require_object_lock:
            try:
                response = self.client.get_object_lock_configuration(Bucket=self.bucket)
            except Exception as exc:  # noqa: BLE001 - normalize provider-specific errors
                raise BackupError("S3 object lock is required but unavailable") from exc
            if (
                response.get("ObjectLockConfiguration", {}).get("ObjectLockEnabled")
                != "Enabled"
            ):
                raise BackupError("S3 object lock is required but not enabled")

    def _key(self, tail: str) -> str:
        clean = str(PurePosixPath(tail))
        if clean.startswith("../") or clean == "..":
            raise BackupError(f"unsafe backup key: {tail}")
        return f"{self.prefix}/{clean}" if self.prefix else clean

    def _put(self, key: str, data: bytes, *, sha256: str) -> None:
        self.client.put_object(
            Bucket=self.bucket,
            Key=self._key(key),
            Body=data,
            Metadata={"sha256": sha256},
        )
        if hasattr(self.client, "head_object"):
            response = self.client.head_object(Bucket=self.bucket, Key=self._key(key))
            if (
                response.get("Metadata", {}).get("sha256") != sha256
                or int(response.get("ContentLength", -1)) != len(data)
            ):
                raise BackupError(f"uploaded object checksum metadata mismatch: {key}")
        else:  # pragma: no cover - retained for minimal S3-compatible test clients
            response = self.client.get_object(Bucket=self.bucket, Key=self._key(key))
            recovered = response["Body"].read()
            if _sha256_bytes(recovered) != sha256:
                raise BackupError(f"uploaded object checksum mismatch: {key}")

    def _put_file(self, key: str, path: Path, *, sha256: str) -> None:
        if hasattr(self.client, "upload_file"):
            self.client.upload_file(
                str(path),
                self.bucket,
                self._key(key),
                ExtraArgs={"Metadata": {"sha256": sha256}},
            )
            response = self.client.head_object(Bucket=self.bucket, Key=self._key(key))
            if (
                response.get("Metadata", {}).get("sha256") != sha256
                or int(response.get("ContentLength", -1)) != path.stat().st_size
            ):
                raise BackupError(f"uploaded object checksum metadata mismatch: {key}")
            return
        self._put(key, path.read_bytes(), sha256=sha256)

    def _write_inventory(
        self,
        repository: FilesystemKnowledgeRepository,
        *,
        latest_sequence: int,
        objects: list[dict[str, Any]],
    ) -> None:
        completed = datetime.now(UTC)
        previous_path = repository.root / ".backup" / "inventory.json"
        previous = (
            json.loads(previous_path.read_text(encoding="utf-8"))
            if previous_path.is_file()
            else {}
        )
        cumulative = {
            str(item.get("restore_path") or item["key"]): item
            for item in previous.get("objects", [])
        }
        cumulative.update(
            {
                str(item.get("restore_path") or item["key"]): item
                for item in objects
            }
        )
        inventory = {
            "gkb_backup_inventory_schema": "1.0",
            "latest_sequence": max(
                latest_sequence,
                int(previous.get("latest_sequence") or 0),
            ),
            "completed_at": completed.isoformat().replace("+00:00", "Z"),
            "declared_rpo_seconds": self.declared_rpo_seconds,
            "objects": [cumulative[key] for key in sorted(cumulative)],
            "rebuild": {
                "catalog_schema": "artifact-catalog-v1",
                "projection_schema": "artifact-search-v1",
                "idempotency_schema": "filesystem-journal-v1",
            },
        }
        data = (json.dumps(inventory, sort_keys=True, indent=2) + "\n").encode("utf-8")
        digest = _sha256_bytes(data)
        snapshot_key = f"snapshots/{inventory['latest_sequence']}-{digest[:16]}.json"
        self._put(snapshot_key, data, sha256=digest)
        self._put("inventory/latest.json", data, sha256=digest)
        local = repository.root / ".backup" / "inventory.json"
        repository._atomic_write(local, data)
        repository.update_state(
            latest_backed_up_sequence=inventory["latest_sequence"],
            last_backup_at=inventory["completed_at"],
            latest_backup_snapshot=snapshot_key,
            backup_inventory_hash=digest,
        )

    def _backup_operations(
        self,
        repository: FilesystemKnowledgeRepository,
        *,
        sequence: int,
    ) -> tuple[list[dict[str, Any]], int]:
        """Upload mutable operational files under immutable content-addressed keys."""

        root = repository.root / ".operations"
        objects: list[dict[str, Any]] = []
        total = 0
        if not root.is_dir():
            return objects, total
        owned = self._part_operations()
        for entry in owned:
            entry.verify(repository.root)
        for path in sorted(item for item in root.rglob("*") if item.is_file()):
            relative_parts = path.relative_to(root).parts
            if len(relative_parts) > 1 and any(
                relative_parts[0] == entry.directory and entry.skip(relative_parts[1:])
                for entry in owned
            ):
                continue
            if path.is_symlink():
                raise BackupError("unsafe operational backup resource")
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            digest_value = digest.hexdigest()
            relative = path.relative_to(root).as_posix()
            suffix = path.suffix
            stem = relative[: -len(suffix)] if suffix else relative
            key = f"operations/{stem}-{digest_value}{suffix}"
            self._put_file(key, path, sha256=digest_value)
            size = path.stat().st_size
            objects.append(
                {
                    "key": key,
                    "restore_path": f".operations/{relative}",
                    "sha256": digest_value,
                    "bytes": size,
                    "sequence": sequence,
                }
            )
            total += size
        return objects, total

    def backup_closed_day(
        self,
        repository: FilesystemKnowledgeRepository,
        *,
        project_id: str,
        day: date,
        latest_sequence: int,
    ) -> BackupResult:
        self.validate_bucket_protection()
        verify_compacted_day(
            repository,
            project_id=project_id,
            day=day,
            compare_loose=False,
        )
        day_root = (
            repository.root
            / "projects"
            / project_id
            / "days"
            / f"{day:%Y}"
            / f"{day:%m}"
            / f"{day:%d}"
        )
        objects: list[dict[str, Any]] = []
        total = 0
        paths = [item for item in day_root.rglob("*") if item.is_file()]
        for path in sorted(paths):
            relative = path.relative_to(repository.root).as_posix()
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            digest_value = digest.hexdigest()
            self._put_file(f"corpus/{relative}", path, sha256=digest_value)
            size = path.stat().st_size
            objects.append(
                {"key": f"corpus/{relative}", "sha256": digest_value, "bytes": size}
            )
            total += size
        operation_objects, operation_bytes = self._backup_operations(
            repository,
            sequence=latest_sequence,
        )
        objects.extend(operation_objects)
        total += operation_bytes
        receipt = {
            "project_id": project_id,
            "day": day.isoformat(),
            "latest_sequence": latest_sequence,
            "verified_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "protection": {
                "versioning_validated": self.require_versioning,
                "object_lock_validated": self.require_object_lock,
            },
            "objects": objects,
        }
        receipt_data = (json.dumps(receipt, sort_keys=True, indent=2) + "\n").encode()
        self._put(
            f"receipts/closed/{project_id}/{day.isoformat()}.json",
            receipt_data,
            sha256=_sha256_bytes(receipt_data),
        )
        repository._atomic_write(
            repository.root
            / ".backup"
            / "closed"
            / project_id
            / f"{day.isoformat()}.json",
            receipt_data,
        )
        self._write_inventory(
            repository,
            latest_sequence=latest_sequence,
            objects=objects,
        )
        return BackupResult(
            len(objects) + 1,
            total + len(receipt_data),
            latest_sequence,
            datetime.now(UTC),
        )

    @staticmethod
    def _segment_file(
        root: Path,
        paths: Iterable[Path],
        destination: Path,
    ) -> list[dict[str, Any]]:
        members: list[dict[str, Any]] = []
        with tarfile.open(destination, mode="w") as archive:
            for path in sorted({Path(item).resolve() for item in paths}):
                try:
                    relative = path.relative_to(root.resolve())
                except ValueError as exc:
                    raise UnsafeRepositoryPathError(
                        f"recovery segment path escapes GKB root: {path}"
                    ) from exc
                if not path.is_file():
                    continue
                info = tarfile.TarInfo(relative.as_posix())
                info.size = path.stat().st_size
                info.mtime = 0
                info.uid = info.gid = 0
                info.uname = info.gname = ""
                info.mode = 0o444
                digest = hashlib.sha256()
                with path.open("rb") as source:
                    archive.addfile(info, _HashingReader(source, digest))
                members.append(
                    {
                        "path": relative.as_posix(),
                        "sha256": digest.hexdigest(),
                        "bytes": info.size,
                    }
                )
        return members

    def backup_open_segment(
        self,
        repository: FilesystemKnowledgeRepository,
        *,
        paths: Iterable[Path],
        project_id: str,
        day: date,
        first_sequence: int,
        last_sequence: int,
    ) -> BackupResult:
        self.validate_bucket_protection()
        segment_paths = list(paths)
        staging = repository.root / ".backup" / "staging"
        staging.mkdir(parents=True, exist_ok=True)
        fd, temporary_name = tempfile.mkstemp(prefix="segment-", suffix=".tar", dir=staging)
        os.close(fd)
        temporary = Path(temporary_name)
        try:
            members = self._segment_file(repository.root, segment_paths, temporary)
            if not members:
                raise BackupError("open-day recovery segment contains no files")
            digest = hashlib.sha256()
            with temporary.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            digest_value = digest.hexdigest()
            key = (
                f"recovery/{project_id}/{day.isoformat()}/"
                f"segment-{first_sequence}-{last_sequence}-{digest_value[:12]}.tar"
            )
            self._put_file(key, temporary, sha256=digest_value)
            segment_size = temporary.stat().st_size
        finally:
            temporary.unlink(missing_ok=True)
        manifest = {
            "gkb_recovery_segment_schema": "1.0",
            "project_id": project_id,
            "day": day.isoformat(),
            "first_sequence": first_sequence,
            "last_sequence": last_sequence,
            "tar_key": key,
            "tar_sha256": digest_value,
            "members": members,
        }
        manifest_data = (
            json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n"
        ).encode("utf-8")
        self._put(f"{key}.json", manifest_data, sha256=_sha256_bytes(manifest_data))
        repository._atomic_write(
            repository.root
            / ".backup"
            / "open"
            / project_id
            / f"{day.isoformat()}.json",
            manifest_data,
        )
        operation_objects, operation_bytes = self._backup_operations(
            repository,
            sequence=last_sequence,
        )
        self._write_inventory(
            repository,
            latest_sequence=last_sequence,
            objects=[
                {
                    "key": key,
                    "sha256": digest_value,
                    "bytes": segment_size,
                    "sequence": last_sequence,
                },
                {
                    "key": f"{key}.json",
                    "sha256": _sha256_bytes(manifest_data),
                    "bytes": len(manifest_data),
                    "sequence": last_sequence,
                },
                *operation_objects,
            ],
        )
        return BackupResult(
            2 + len(operation_objects),
            segment_size + len(manifest_data) + operation_bytes,
            last_sequence,
            datetime.now(UTC),
        )

    def _iter_keys(self, tail_prefix: str) -> Iterable[str]:
        prefix = self._key(tail_prefix)
        paginator = self.client.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=self.bucket, Prefix=prefix):
            for item in page.get("Contents", []):
                yield str(item["Key"])

    def _relative_key(self, key: str, namespace: str) -> Path:
        base = self._key(namespace).rstrip("/") + "/"
        if not key.startswith(base):
            raise BackupError(f"object is outside restore namespace: {key}")
        relative = PurePosixPath(key[len(base) :])
        if relative.is_absolute() or ".." in relative.parts:
            raise BackupError(f"unsafe restore object key: {key}")
        return Path(*relative.parts)

    @staticmethod
    def _safe_extract_tar(path: Path, root: Path) -> None:
        with tarfile.open(path, mode="r:") as archive:
            for member in archive.getmembers():
                relative = PurePosixPath(member.name)
                if (
                    member.isdir()
                    or member.issym()
                    or member.islnk()
                    or relative.is_absolute()
                    or ".." in relative.parts
                ):
                    if member.isdir():
                        continue
                    raise BackupError(f"unsafe recovery segment member: {member.name}")
                target = root.joinpath(*relative.parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                payload = archive.extractfile(member)
                if payload is None:
                    raise BackupError(f"missing recovery member data: {member.name}")
                raw = payload.read()
                if target.exists() and target.read_bytes() != raw:
                    if not relative.parts or relative.parts[0] != ".operations":
                        raise BackupError(
                            f"recovery segment conflicts with restored file: {target}"
                        )
                    temporary = target.with_name(f".{target.name}.restore.tmp")
                    temporary.write_bytes(raw)
                    os.replace(temporary, target)
                if not target.exists():
                    with target.open("xb") as stream:
                        stream.write(raw)
                        stream.flush()
                        os.fsync(stream.fileno())

    def _download_file(self, key: str, path: Path, *, expected: str | None) -> None:
        """Stream an object to disk and verify its declared canonical checksum."""

        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.restore-{time.time_ns()}.tmp")
        digest = hashlib.sha256()
        try:
            if hasattr(self.client, "download_fileobj"):
                with temporary.open("xb") as stream:
                    self.client.download_fileobj(
                        self.bucket,
                        key,
                        _HashingWriter(stream, digest),
                    )
                    stream.flush()
                    os.fsync(stream.fileno())
            else:  # pragma: no cover - minimal test clients
                response = self.client.get_object(Bucket=self.bucket, Key=key)
                with temporary.open("xb") as stream:
                    for chunk in iter(lambda: response["Body"].read(1024 * 1024), b""):
                        digest.update(chunk)
                        stream.write(chunk)
                    stream.flush()
                    os.fsync(stream.fileno())
                expected = expected or response.get("Metadata", {}).get("sha256")
            if expected and digest.hexdigest() != expected:
                raise BackupError(f"restore checksum mismatch: {key}")
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

    def verify_remote_inventory(
        self,
        inventory: dict[str, Any],
    ) -> dict[str, Any]:
        """Reconcile snapshot inventory entries against remote object metadata."""

        missing: list[str] = []
        mismatched: list[str] = []
        for item in inventory.get("objects", []):
            key = str(item["key"])
            try:
                head = self.client.head_object(
                    Bucket=self.bucket,
                    Key=self._key(key),
                )
            except Exception:  # noqa: BLE001 - provider errors become inventory findings
                missing.append(key)
                continue
            if (
                int(head.get("ContentLength", -1)) != int(item["bytes"])
                or head.get("Metadata", {}).get("sha256") != str(item["sha256"])
            ):
                mismatched.append(key)
        return {
            "objects": len(inventory.get("objects", [])),
            "missing": missing,
            "mismatched": mismatched,
            "verified": not missing and not mismatched,
            "verified_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        }

    def restore(
        self,
        target_root: str | Path,
        *,
        snapshot: str | None = None,
    ) -> FilesystemKnowledgeRepository:
        target = Path(target_root).expanduser().resolve()
        if target.exists() and any(target.iterdir()):
            raise BackupError("restore target must be a new or empty directory")
        # Resolve the parts list first, so a bad list fails before the target is written.
        owned = self._part_operations()
        target.mkdir(parents=True, exist_ok=True)

        inventory_key = (
            self._key(f"snapshots/{snapshot.removesuffix('.json')}.json")
            if snapshot
            else self._key("inventory/latest.json")
        )
        inventory_response = self.client.get_object(Bucket=self.bucket, Key=inventory_key)
        inventory_raw = inventory_response["Body"].read()
        inventory_expected = inventory_response.get("Metadata", {}).get("sha256")
        if inventory_expected and _sha256_bytes(inventory_raw) != inventory_expected:
            raise BackupError("snapshot inventory checksum mismatch")
        inventory = json.loads(inventory_raw)
        inventory_objects = {
            self._key(str(item["key"])): item for item in inventory.get("objects", [])
        }
        selected_keys = list(inventory_objects)

        for key in sorted(key for key in selected_keys if "/corpus/" in f"/{key}"):
            relative = self._relative_key(key, "corpus")
            path = target / relative
            self._download_file(
                key,
                path,
                expected=str(inventory_objects[key].get("sha256") or "") or None,
            )

        segment_keys = sorted(
            key for key in selected_keys if "/recovery/" in f"/{key}" and key.endswith(".tar")
        )
        for key in segment_keys:
            segment_path = target / ".backup" / "restore-staging" / Path(key).name
            self._download_file(
                key,
                segment_path,
                expected=str(inventory_objects[key].get("sha256") or "") or None,
            )
            try:
                self._safe_extract_tar(segment_path, target)
            finally:
                segment_path.unlink(missing_ok=True)

        for key, item in sorted(
            inventory_objects.items(),
            key=lambda entry: (
                int(entry[1].get("sequence") or 0),
                str(entry[1].get("restore_path") or ""),
            ),
        ):
            restore_path = item.get("restore_path")
            if not restore_path:
                continue
            relative = PurePosixPath(str(restore_path))
            if relative.is_absolute() or ".." in relative.parts:
                raise BackupError(f"unsafe operational restore path: {restore_path}")
            self._download_file(
                key,
                target.joinpath(*relative.parts),
                expected=str(item.get("sha256") or "") or None,
            )

        repository = FilesystemKnowledgeRepository(target)
        closed_days = 0
        for manifest_path in sorted(target.glob("projects/*/days/*/*/*/manifest.yaml")):
            parts = manifest_path.relative_to(target).parts
            verify_compacted_day(
                repository,
                project_id=parts[1],
                day=date(int(parts[3]), int(parts[4]), int(parts[5])),
                compare_loose=False,
            )
            closed_days += 1
        # Parsing the open journal proves recovery segments retained canonical
        # artifact bytes and identity.
        for path in target.glob("projects/*/journal/*/*/*/*/*/*.md"):
            KnowledgeArtifact.parse(path.read_text(encoding="utf-8"))
        for entry in owned:
            entry.verify(target)
        locator_count = repository.rebuild_locator_index()
        artifact_count = sum(1 for _ in repository.iter_artifacts())
        restored_at = datetime.now(UTC).isoformat().replace("+00:00", "Z")
        report = {
            "gkb_restore_report_schema": "1.0",
            "snapshot_key": inventory_key,
            "snapshot_sequence": int(inventory.get("latest_sequence") or 0),
            "snapshot_completed_at": inventory.get("completed_at"),
            "restored_at": restored_at,
            "inventory_objects": len(inventory_objects),
            "canonical_artifacts": artifact_count,
            "verified_closed_days": closed_days,
            "locator_entries_rebuilt": locator_count,
            "idempotency_shards": len(
                list((target / ".operations/idempotency/shards").glob("*.jsonl"))
            ),
            "catalog_rebuild": "pending",
            "projection_replay": "pending",
            "equivalence": {
                "canonical_hashes_and_manifests": "verified",
                "catalog": "pending",
                "projections": "pending",
            },
        }
        repository._atomic_write(
            target / ".backup" / "restore-report.json",
            (json.dumps(report, sort_keys=True, indent=2) + "\n").encode("utf-8"),
        )
        repository._atomic_write(
            target / ".backup" / "restored-inventory.json",
            inventory_raw,
        )
        repository.update_state(
            latest_backed_up_sequence=int(inventory.get("latest_sequence") or 0),
            last_backup_at=inventory.get("completed_at"),
            restored_snapshot=inventory_key,
            restored_at=restored_at,
            catalog_reconciliation_required=True,
            unregistered_artifact_count=artifact_count,
        )
        return repository


def build_knowledge_backup(settings: Any) -> S3KnowledgeBackup:
    """Construct the optional S3 backup adapter without affecting runtime storage."""

    def reveal(value: Any) -> Any:
        getter = getattr(value, "get_secret_value", None)
        return getter() if getter is not None else value

    return S3KnowledgeBackup(
        bucket=settings.gkb_s3_bucket,
        prefix=settings.gkb_s3_prefix,
        endpoint_url=settings.gkb_s3_endpoint,
        access_key=reveal(settings.gkb_s3_access_key),
        secret_key=reveal(settings.gkb_s3_secret_key),
        region=settings.gkb_s3_region,
        require_versioning=settings.gkb_s3_require_versioning,
        require_object_lock=settings.gkb_s3_require_object_lock,
        declared_rpo_seconds=settings.gkb_backup_interval_minutes * 60,
    )


def closed_day_backup_verified(
    repository: FilesystemKnowledgeRepository,
    *,
    project_id: str,
    day: date,
    minimum_sequence: int = 0,
    require_versioning: bool = False,
    require_object_lock: bool = False,
) -> bool:
    """Confirm the local receipt covers the current immutable closed-day tree."""

    receipt_path = (
        repository.root
        / ".backup"
        / "closed"
        / project_id
        / f"{day.isoformat()}.json"
    )
    if not receipt_path.is_file():
        return False
    try:
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        if int(receipt.get("latest_sequence") or 0) < minimum_sequence:
            return False
        protection = receipt.get("protection") or {}
        if require_versioning and not protection.get("versioning_validated"):
            return False
        if require_object_lock and not protection.get("object_lock_validated"):
            return False
        recorded = {
            str(item["key"]): str(item["sha256"])
            for item in receipt.get("objects", [])
            if str(item["key"]).startswith(
                f"corpus/projects/{project_id}/days/{day:%Y}/{day:%m}/{day:%d}/"
            )
        }
        day_root = (
            repository.root
            / "projects"
            / project_id
            / "days"
            / f"{day:%Y}"
            / f"{day:%m}"
            / f"{day:%d}"
        )
        current = {
            f"corpus/{path.relative_to(repository.root).as_posix()}": _sha256_bytes(
                path.read_bytes()
            )
            for path in day_root.rglob("*")
            if path.is_file()
        }
        return current == recorded
    except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError):
        return False

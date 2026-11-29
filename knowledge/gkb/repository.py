# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Local, directly readable repository for canonical GKB Markdown artifacts."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import threading
import uuid
from collections import OrderedDict
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Protocol, runtime_checkable
from urllib.parse import parse_qs, unquote, urlencode, urlparse

from geonemo.core.tracing import get_tracer

from .artifacts import KnowledgeArtifact, UnsafeArtifactIdentifierError
from .discovery import (
    AGENT_GUIDE_MARKER,
    LEGACY_ROOT_README,
    PROJECT_README_MARKER,
    ROOT_README_MARKER,
    agent_guide,
    legacy_project_readme,
    project_readme,
    root_readme,
)
from .operations import FilesystemLocatorIndex

_SAFE_COMPONENT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
ROOT_SENTINEL = ".gkb-root"
# Kept byte-for-byte for mounting an existing canonical root during cutover.
ROOT_SENTINEL_CONTENT = "agent-harness-gkb-root-v1\n"


class ArtifactConflictError(RuntimeError):
    """An artifact id already exists with different canonical bytes."""

    retryable = False


UnsafeRepositoryPathError = UnsafeArtifactIdentifierError


@dataclass(frozen=True)
class LooseFile:
    path: Path

    def uri(self) -> str:
        return self.path.resolve().as_uri()


@dataclass(frozen=True)
class PackRange:
    path: Path
    offset: int
    length: int
    content_hash: str

    def uri(self) -> str:
        query = urlencode(
            {
                "offset": self.offset,
                "length": self.length,
                "sha256": self.content_hash,
            }
        )
        return f"gkb-pack://{self.path.resolve().as_posix()}?{query}"


ArtifactLocator = LooseFile | PackRange


@runtime_checkable
class KnowledgeRepository(Protocol):
    def commit(
        self,
        artifact: KnowledgeArtifact,
        *,
        committed_at: datetime | None = None,
        history_checked: bool = False,
    ) -> str:
        """Persist immutable bytes locally and return their current locator URI."""
        ...

    def get(self, artifact_id: str) -> KnowledgeArtifact | None: ...

    def get_uri(self, artifact_uri: str) -> KnowledgeArtifact | None: ...

    def locate(self, artifact_id: str) -> ArtifactLocator | None: ...

    def iter_artifacts(
        self,
        *,
        project_id: str | None = None,
        committed_from: datetime | None = None,
    ) -> Iterator[KnowledgeArtifact]: ...

    def iter_located_artifacts(
        self,
        *,
        project_id: str | None = None,
        committed_from: datetime | None = None,
    ) -> Iterator[tuple[KnowledgeArtifact, ArtifactLocator]]: ...


def _safe_component(value: str, *, field: str) -> str:
    if not _SAFE_COMPONENT.fullmatch(value):
        raise UnsafeRepositoryPathError(
            f"{field} must be a filename-safe identifier containing only "
            "letters, digits, '.', '_' or '-'"
        )
    return value


def artifact_key(
    artifact: KnowledgeArtifact,
    *,
    committed_at: datetime | None = None,
) -> str:
    """Return the open-journal path for an artifact.

    Operational partitioning uses commit time, never observation validity or a
    producer-supplied timestamp.
    """

    committed = committed_at or datetime.now(UTC)
    if committed.tzinfo is None:
        committed = committed.replace(tzinfo=UTC)
    committed = committed.astimezone(UTC)
    project = _safe_component(
        str(artifact.metadata.get("project_id") or "default"),
        field="project_id",
    )
    artifact_id = _safe_component(artifact.artifact_id, field="artifact_id")
    bucket = hashlib.sha256(artifact_id.encode("utf-8")).hexdigest()[:2]
    return (
        f"projects/{project}/journal/{committed:%Y}/{committed:%m}/"
        f"{committed:%d}/{committed:%H}/{bucket}/{artifact_id}.md"
    )


class FilesystemKnowledgeRepository:
    """Atomic local repository with loose-journal and packed-day reads."""

    def __init__(
        self,
        root: str | Path,
        *,
        clock: Callable[[], datetime] | None = None,
        writer_access: Callable[[], AbstractContextManager[object]] | None = None,
        initialize: bool = True,
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        self.clock = clock or (lambda: datetime.now(UTC))
        self.writer_access = writer_access
        self._read_cache: OrderedDict[ArtifactLocator, tuple] = OrderedDict()
        self._locations: OrderedDict[str, tuple] = OrderedDict()
        self._cache_bytes = 0
        self._cache_lock = threading.RLock()
        self._read_slots = threading.BoundedSemaphore(4)
        self.locator_index: FilesystemLocatorIndex | None = None
        if not initialize:
            return
        try:
            with self._mutation_access():
                self.root.mkdir(parents=True, exist_ok=True)
                self._ensure_discovery_files()
                self.locator_index = FilesystemLocatorIndex(self.root)
                from geonemo.core.events.gkb import GkbEventSource

                # Once per root: events from before the feed's sequences get one, in
                # creation order, before the feed serves any read (decision P91).
                GkbEventSource(self).backfill()
        except PermissionError:
            # Read-only projection workers may start before the writer has
            # initialized an empty shared mount. Reads remain available.
            pass

    def _mutation_access(self) -> AbstractContextManager[object]:
        return self.writer_access() if self.writer_access is not None else nullcontext()

    def _ensure_discovery_files(self) -> None:
        sentinel = self.root / ROOT_SENTINEL
        if not sentinel.exists():
            self._atomic_write(sentinel, ROOT_SENTINEL_CONTENT.encode())
        elif sentinel.read_text(encoding="utf-8") != ROOT_SENTINEL_CONTENT:
            raise UnsafeRepositoryPathError(f"GKB root sentinel has unexpected content: {sentinel}")
        readme = self.root / "README.md"
        self._ensure_generated_document(
            readme,
            root_readme(),
            marker=ROOT_README_MARKER,
            replace_exact={LEGACY_ROOT_README},
        )
        guide = self.root / "AGENT_GUIDE.md"
        if not self._ensure_generated_document(
            guide,
            agent_guide(),
            marker=AGENT_GUIDE_MARKER,
        ):
            self._ensure_generated_document(
                self.root / "AGENT_GUIDE.generated.md",
                agent_guide(),
                marker=AGENT_GUIDE_MARKER,
            )
        projects = self.root / "projects"
        if projects.is_dir():
            for project in projects.iterdir():
                if project.is_dir():
                    try:
                        self._ensure_project_readme(project.name)
                    except UnsafeRepositoryPathError:
                        continue
        state = self.root / "GKB_STATE.yaml"
        if not state.exists():
            self._atomic_write(
                state,
                (
                    b'gkb_state_schema: "1.0"\n'
                    b"latest_committed_sequence: 0\n"
                    b"latest_projected_sequence: 0\n"
                    b"latest_compacted_day: null\n"
                    b"latest_backed_up_sequence: 0\n"
                    b"last_backup_at: null\n"
                    b"inventory_verified: false\n"
                ),
            )

    def _ensure_generated_document(
        self,
        path: Path,
        content: str,
        *,
        marker: str | None = None,
        replace_exact: set[str] | None = None,
    ) -> bool:
        """Create or upgrade a known generated document without replacing user text."""

        if not path.exists():
            self._atomic_write(path, content.encode())
            return True
        existing = path.read_text(encoding="utf-8")
        managed = bool(marker and existing.startswith(marker))
        recognized = existing in (replace_exact or set())
        if managed or recognized:
            if existing != content:
                self._atomic_write(path, content.encode())
            return True
        return False

    def _within_root(self, path: Path) -> Path:
        path = path.expanduser()
        for parent in (path, *path.parents):
            if parent == self.root:
                break
            if parent.is_symlink():
                raise UnsafeRepositoryPathError("repository path contains a symlink")
        resolved = path.resolve()
        try:
            resolved.relative_to(self.root)
        except ValueError as exc:
            raise UnsafeRepositoryPathError(f"path escapes GKB root: {path}") from exc
        return resolved

    @staticmethod
    def _fsync_directory(path: Path) -> None:
        descriptor = os.open(path, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    def _atomic_write(self, path: Path, data: bytes) -> None:
        path = self._within_root(path)
        missing = []
        parent = path.parent
        while not parent.exists():
            missing.append(parent)
            parent = parent.parent
        path.parent.mkdir(parents=True, exist_ok=True)
        # The first event intent must survive a power loss even when its shard
        # directories were just created. Fsync each new directory's parent too.
        for created in reversed(missing):
            self._fsync_directory(created.parent)
        if path.parent.is_symlink():
            raise UnsafeRepositoryPathError(f"refusing to write through symlink: {path.parent}")
        temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
        with temporary.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        self._fsync_directory(path.parent)

    def _loose_matches(self, artifact_id: str) -> list[Path]:
        _safe_component(artifact_id, field="artifact_id")
        return sorted(
            path
            for path in self.root.glob(f"projects/*/journal/*/*/*/*/*/{artifact_id}.md")
            if path.is_file()
        )

    def _recent_loose_matches(
        self,
        artifact: KnowledgeArtifact,
        committed_at: datetime,
    ) -> list[Path]:
        """Fast retry/race check after the durable catalog checked full history."""

        from datetime import timedelta

        project = _safe_component(
            str(artifact.metadata.get("project_id") or "default"),
            field="project_id",
        )
        bucket = hashlib.sha256(artifact.artifact_id.encode()).hexdigest()[:2]
        matches: list[Path] = []
        for candidate_day in (
            committed_at.astimezone(UTC).date(),
            committed_at.astimezone(UTC).date() - timedelta(days=1),
        ):
            base = (
                self.root
                / "projects"
                / project
                / "journal"
                / f"{candidate_day:%Y}"
                / f"{candidate_day:%m}"
                / f"{candidate_day:%d}"
            )
            matches.extend(base.glob(f"*/{bucket}/{artifact.artifact_id}.md"))
        return sorted(path for path in matches if path.is_file())

    def _project_roots(self, project_id: str | None) -> Iterator[Path]:
        if project_id is not None:
            project = _safe_component(project_id, field="project_id")
            path = self.root / "projects" / project
            if path.is_dir():
                yield path
            return
        projects = self.root / "projects"
        if projects.is_dir():
            yield from sorted(path for path in projects.iterdir() if path.is_dir())

    def _commit_days(self, committed_from: datetime) -> Iterator[date]:
        start = committed_from
        if start.tzinfo is None:
            start = start.replace(tzinfo=UTC)
        current = start.astimezone(UTC).date()
        end = self.clock()
        if end.tzinfo is None:
            end = end.replace(tzinfo=UTC)
        final = end.astimezone(UTC).date()
        while current <= final:
            yield current
            current += timedelta(days=1)

    def _iter_indexes(
        self,
        *,
        project_id: str | None = None,
        committed_from: datetime | None = None,
    ) -> Iterator[Path]:
        if committed_from is not None:
            for project in self._project_roots(project_id):
                for day in self._commit_days(committed_from):
                    index = (
                        project
                        / "days"
                        / f"{day:%Y}"
                        / f"{day:%m}"
                        / f"{day:%d}"
                        / "artifacts.idx.jsonl"
                    )
                    if index.is_file():
                        yield index
            return
        project = _safe_component(project_id, field="project_id") if project_id else "*"
        yield from sorted(self.root.glob(f"projects/{project}/days/*/*/*/artifacts.idx.jsonl"))

    def _find_packed(self, artifact_id: str) -> PackRange | None:
        _safe_component(artifact_id, field="artifact_id")
        for index in self._iter_indexes():
            with index.open(encoding="utf-8") as stream:
                for line in stream:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if row.get("artifact_id") == artifact_id:
                        return PackRange(
                            path=self._within_root(index.parent / str(row["pack"])),
                            offset=int(row["offset"]),
                            length=int(row["length"]),
                            content_hash=str(row["sha256"]),
                        )
        return None

    @staticmethod
    def _stamp(path: Path) -> tuple:
        if path.is_symlink():
            raise UnsafeRepositoryPathError("canonical locator is a symlink")
        info = path.stat()
        return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)

    def _read_locator(self, locator: ArtifactLocator) -> KnowledgeArtifact:
        # Four fills at most; full stamps detect replacement and restored-mtime corruption.
        with (
            get_tracer("geonemo.gkb.repository").start_as_current_span(
                "gkb.canonical.context", record_exception=False, set_status_on_exception=False
            ) as span,
            self._read_slots,
        ):
            before = self._stamp(locator.path)
            with self._cache_lock:
                entry = self._read_cache.get(locator)
                if entry and entry[0] == before:
                    self._read_cache.move_to_end(locator)
                    span.set_attribute("gkb.cache_hit", True)
                    return replace(entry[1], metadata=json.loads(entry[3]))
            span.set_attribute("gkb.cache_hit", False)
            artifact = self._parse_locator(locator)
            if self._stamp(locator.path) != before:
                raise ValueError("canonical artifact changed while being read")
            # Conservative accounting includes decoded text, metadata and object overhead.
            encoded = json.dumps(artifact.metadata, ensure_ascii=False)
            size = len(artifact.markdown.encode()) * 8
            with self._cache_lock:
                old = self._read_cache.pop(locator, None)
                if old:
                    self._cache_bytes -= old[2]
                if size <= 16 * 1024 * 1024:
                    self._read_cache[locator] = (before, artifact, size, encoded)
                    self._cache_bytes += size
                while len(self._read_cache) > 64 or self._cache_bytes > 16 * 1024 * 1024:
                    self._cache_bytes -= self._read_cache.popitem(last=False)[1][2]
            return replace(artifact, metadata=json.loads(encoded))

    @staticmethod
    def _parse_locator(locator: ArtifactLocator) -> KnowledgeArtifact:
        from geonemo.client._models import MAX_PUBLIC_TEXT_LENGTH

        with (
            get_tracer("geonemo.gkb.repository").start_as_current_span(
                "gkb.canonical.read", record_exception=False, set_status_on_exception=False
            ) as span,
            os.fdopen(os.open(locator.path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as stream,
        ):
            if isinstance(locator, PackRange):
                if locator.offset < 0 or not 0 < locator.length <= MAX_PUBLIC_TEXT_LENGTH:
                    raise ValueError("invalid canonical pack range")
                stream.seek(locator.offset)
                raw = stream.read(locator.length)
                if hashlib.sha256(raw).hexdigest() != locator.content_hash:
                    raise ValueError("canonical pack range checksum mismatch")
            else:
                raw = stream.read(MAX_PUBLIC_TEXT_LENGTH + 1)
                if len(raw) > MAX_PUBLIC_TEXT_LENGTH:
                    raise ValueError("canonical artifact exceeds the size limit")
            span.set_attribute("gkb.read_bytes", len(raw))
        with get_tracer("geonemo.gkb.repository").start_as_current_span(
            "gkb.canonical.parse", record_exception=False, set_status_on_exception=False
        ):
            artifact = KnowledgeArtifact.parse(raw.decode("utf-8"))
        if isinstance(locator, PackRange) and artifact.content_hash != locator.content_hash:
            raise ValueError(f"canonical hash mismatch for {artifact.artifact_id}")
        return artifact

    def commit(
        self,
        artifact: KnowledgeArtifact,
        *,
        committed_at: datetime | None = None,
        history_checked: bool = False,
    ) -> str:
        with self._mutation_access():
            return self._commit(
                artifact,
                committed_at=committed_at,
                history_checked=history_checked,
            )

    def _commit(
        self,
        artifact: KnowledgeArtifact,
        *,
        committed_at: datetime | None = None,
        history_checked: bool = False,
    ) -> str:
        _safe_component(
            str(artifact.metadata.get("project_id") or "default"),
            field="project_id",
        )
        _safe_component(artifact.artifact_id, field="artifact_id")
        locks = self.root / ".locks"
        locks.mkdir(exist_ok=True)
        # A bounded lock stripe prevents one persistent lock inode per artifact.
        # 4096 stripes keep collision probability low at the target write rate.
        lock_name = hashlib.sha256(artifact.artifact_id.encode()).hexdigest()[:3]
        with (locks / f"{lock_name}.lock").open("a+b") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            commit_time = committed_at or self.clock()
            if history_checked:
                matches = self._recent_loose_matches(artifact, commit_time)
                existing: ArtifactLocator | None = (
                    LooseFile(self._within_root(matches[0])) if matches else None
                )
            else:
                existing = self.locate(artifact.artifact_id)
            if existing is not None:
                current = self._read_locator(existing)
                if current.content_hash != artifact.content_hash:
                    raise ArtifactConflictError(
                        f"artifact {artifact.artifact_id} already exists with different content"
                    )
                return existing.uri()

            path = self._within_root(self.root / artifact_key(artifact, committed_at=commit_time))
            from geonemo.core.events.gkb import GkbEventSource

            events = GkbEventSource(self)
            intent = events.intent(artifact, path)
            self._atomic_write(path, artifact.markdown.encode("utf-8"))
            events.ready(intent)
            self._ensure_project_readme(str(artifact.metadata.get("project_id") or "default"))
            uri = path.as_uri()
            if self.locator_index is not None:
                self.locator_index.record(artifact.artifact_id, uri, artifact.content_hash)
            return uri

    def _ensure_project_readme(self, project_id: str) -> None:
        project = _safe_component(project_id, field="project_id")
        path = self.root / "projects" / project / "README.md"
        content = project_readme(project)
        if self._ensure_generated_document(
            path,
            content,
            marker=PROJECT_README_MARKER,
            replace_exact={legacy_project_readme(project)},
        ):
            return
        project_guide = self.root / "projects" / project / "AGENT_GUIDE.md"
        if self._ensure_generated_document(
            project_guide,
            content,
            marker=PROJECT_README_MARKER,
        ):
            return
        self._ensure_generated_document(
            self.root / "projects" / project / "AGENT_GUIDE.generated.md",
            content,
            marker=PROJECT_README_MARKER,
        )

    def locate(self, artifact_id: str) -> ArtifactLocator | None:
        with get_tracer("geonemo.gkb.repository").start_as_current_span(
            "gkb.canonical.lookup", record_exception=False, set_status_on_exception=False
        ):
            return self._locate(artifact_id)

    def _locate(self, artifact_id: str) -> ArtifactLocator | None:
        _safe_component(artifact_id, field="artifact_id")
        if self.locator_index is not None:
            indexed = self.locator_index.lookup(artifact_id)
            if indexed is not None:
                try:
                    locator = self._locator_from_uri(str(indexed["artifact_uri"]))
                except UnsafeRepositoryPathError:
                    locator = None
                if locator is not None and locator.path.is_file():
                    return locator
        with self._cache_lock:
            prior = self._locations.get(artifact_id)
            if prior:
                try:
                    if self._stamp(prior[0].path) == prior[1]:
                        self._locations.move_to_end(artifact_id)
                        return prior[0]
                except OSError:
                    pass
                self._locations.pop(artifact_id, None)
        matches = self._loose_matches(artifact_id)
        if matches:
            locator = LooseFile(self._within_root(matches[0]))
        else:
            locator = self._find_packed(artifact_id)
        if locator is not None and self.locator_index is not None:
            artifact = self._read_locator(locator)
            self.locator_index.record(artifact.artifact_id, locator.uri(), artifact.content_hash)
        if locator is not None:
            with self._cache_lock:
                self._locations[artifact_id] = (locator, self._stamp(locator.path))
                while len(self._locations) > 64:
                    self._locations.popitem(last=False)
        return locator

    def get(self, artifact_id: str) -> KnowledgeArtifact | None:
        locator = self.locate(artifact_id)
        return self._read_locator(locator) if locator else None

    def _locator_from_uri(self, artifact_uri: str) -> ArtifactLocator | None:
        parsed = urlparse(artifact_uri)
        if parsed.scheme == "file":
            path = self._within_root(Path(unquote(parsed.path)))
            return LooseFile(path)
        if parsed.scheme == "gkb-pack":
            path = self._within_root(Path(unquote(parsed.path)))
            query = parse_qs(parsed.query)
            try:
                return PackRange(
                    path=path,
                    offset=int(query["offset"][0]),
                    length=int(query["length"][0]),
                    content_hash=str(query["sha256"][0]),
                )
            except (KeyError, IndexError, ValueError) as exc:
                raise ValueError(f"invalid packed artifact URI: {artifact_uri}") from exc
        return None

    def get_uri(self, artifact_uri: str) -> KnowledgeArtifact | None:
        locator = self._locator_from_uri(artifact_uri)
        if locator is None or not locator.path.is_file():
            return None
        return self._read_locator(locator)

    def record_locator(self, artifact_id: str, artifact_uri: str, content_hash: str) -> None:
        with self._mutation_access():
            if self.locator_index is not None:
                self.locator_index.record(artifact_id, artifact_uri, content_hash)

    def compact_operational_indexes(self) -> dict[str, int]:
        with self._mutation_access():
            return {
                "locator_shards": self.locator_index.compact() if self.locator_index else 0,
            }

    def rebuild_locator_index(self) -> int:
        with self._mutation_access():
            count = 0
            for artifact, locator in self.iter_located_artifacts():
                self.record_locator(artifact.artifact_id, locator.uri(), artifact.content_hash)
                count += 1
            return count

    def iter_located_artifacts(
        self,
        *,
        project_id: str | None = None,
        committed_from: datetime | None = None,
    ) -> Iterator[tuple[KnowledgeArtifact, ArtifactLocator]]:
        packed_ids: set[str] = set()
        for index in self._iter_indexes(project_id=project_id, committed_from=committed_from):
            with index.open(encoding="utf-8") as stream:
                for line in stream:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    artifact_id = str(row["artifact_id"])
                    if artifact_id in packed_ids:
                        continue
                    packed_ids.add(artifact_id)
                    locator = PackRange(
                        path=self._within_root(index.parent / str(row["pack"])),
                        offset=int(row["offset"]),
                        length=int(row["length"]),
                        content_hash=str(row["sha256"]),
                    )
                    yield self._read_locator(locator), locator
        if committed_from is None:
            project = _safe_component(project_id, field="project_id") if project_id else "*"
            loose_paths = sorted(self.root.glob(f"projects/{project}/journal/*/*/*/*/*/*.md"))
        else:
            loose_paths = sorted(
                path
                for project_root in self._project_roots(project_id)
                for day in self._commit_days(committed_from)
                for path in (
                    project_root / "journal" / f"{day:%Y}" / f"{day:%m}" / f"{day:%d}"
                ).glob("*/*/*.md")
            )
        for path in loose_paths:
            artifact_id = path.stem
            if artifact_id not in packed_ids:
                locator = LooseFile(self._within_root(path))
                yield self._read_locator(locator), locator

    def iter_artifacts(
        self,
        *,
        project_id: str | None = None,
        committed_from: datetime | None = None,
    ) -> Iterator[KnowledgeArtifact]:
        for artifact, _ in self.iter_located_artifacts(
            project_id=project_id,
            committed_from=committed_from,
        ):
            yield artifact

    def update_state(self, **values: object) -> None:
        """Atomically merge small scalar freshness fields into GKB_STATE.yaml."""

        with self._mutation_access():
            self._update_state(**values)

    def _update_state(self, **values: object) -> None:

        import yaml

        path = self.root / "GKB_STATE.yaml"
        lock_path = self.root / ".GKB_STATE.lock"
        with lock_path.open("a+b") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            current = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            for key in (
                "latest_committed_sequence",
                "latest_backed_up_sequence",
            ):
                if key in values:
                    values[key] = max(int(current.get(key) or 0), int(values[key] or 0))
            if values.get("latest_compacted_day") and current.get("latest_compacted_day"):
                values["latest_compacted_day"] = max(
                    str(current["latest_compacted_day"]),
                    str(values["latest_compacted_day"]),
                )
            if values.get("last_backup_at") and current.get("last_backup_at"):
                values["last_backup_at"] = max(
                    str(current["last_backup_at"]),
                    str(values["last_backup_at"]),
                )
            current.update(values)
            self._atomic_write(
                path,
                yaml.safe_dump(current, sort_keys=False).encode("utf-8"),
            )
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)

    def record_catalog_orphan(
        self,
        artifact: KnowledgeArtifact,
        artifact_uri: str,
        error: str,
    ) -> None:
        with self._mutation_access():
            self._record_catalog_orphan(artifact, artifact_uri, error)

    def _record_catalog_orphan(
        self,
        artifact: KnowledgeArtifact,
        artifact_uri: str,
        error: str,
    ) -> None:
        path = self.root / ".operations" / "catalog-orphans" / f"{artifact.artifact_id}.json"
        payload = {
            "schema": "1.0",
            "artifact_id": artifact.artifact_id,
            "artifact_uri": artifact_uri,
            "content_hash": artifact.content_hash,
            "error": error[:4000],
            "recorded_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        }
        self._atomic_write(
            path,
            (json.dumps(payload, sort_keys=True, indent=2) + "\n").encode("utf-8"),
        )
        self.update_state(
            catalog_reconciliation_required=True,
            unregistered_artifact_count=self.catalog_orphan_count(),
        )

    def resolve_catalog_orphan(self, artifact_id: str) -> None:
        with self._mutation_access():
            self._resolve_catalog_orphan(artifact_id)

    def _resolve_catalog_orphan(self, artifact_id: str) -> None:
        path = self.root / ".operations" / "catalog-orphans" / f"{artifact_id}.json"
        path.unlink(missing_ok=True)
        count = self.catalog_orphan_count()
        self.update_state(
            catalog_reconciliation_required=bool(count),
            unregistered_artifact_count=count,
        )

    def catalog_orphan_count(self) -> int:
        root = self.root / ".operations" / "catalog-orphans"
        return sum(1 for _ in root.glob("*.json")) if root.is_dir() else 0

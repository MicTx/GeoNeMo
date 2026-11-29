# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Recoverable bounded jobs for derived saved-finding report resources."""

from __future__ import annotations

import json
import os
import shutil
import threading
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import quote

from geonemo.packs.maritime.client.ship import (
    DETECTION,
    GkbShipTileSource,
    GkbShipVisualization,
    GkbShipVisualizationResource,
)
from geonemo.packs.maritime.client.vessel_detection import VesselDetectionVisualReport
from geonemo.packs.maritime.vessel_detection.visual_report import (
    _ARTIFACT_NAME,
    VesselVisualReportError,
    VesselVisualReportNotFoundError,
    VesselVisualReportService,
)

from .ship_assets import RetainedShipAssets
from .ship_tiles import ShipTiles


class ShipVisualizationService:
    """Canonical artifacts are inputs only; jobs and cache live beneath state_root."""

    def __init__(self, runtime: Any) -> None:
        self.runtime = runtime
        self.renderer = VesselVisualReportService(runtime)
        self.renderer.root = runtime.settings.state_root / "gkb-ship-visualizations"
        self.executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="gkb-ship")
        self.slots = threading.BoundedSemaphore(8)
        self.guard = threading.RLock()
        self.validated = OrderedDict()
        self.pending: dict[str, Future] = {}
        self.verified_reports: dict[Path, tuple] = {}
        self.tiles = ShipTiles(
            max(
                runtime.settings.vessel_report_max_source_pixels,
                getattr(runtime.settings, "vessel_s1_report_max_source_pixels", 0),
            )
        )
        self.retained = RetainedShipAssets(runtime)

    def _context(self, artifact_id: str):
        artifact = self.runtime.knowledge_reader.get(artifact_id)
        if artifact is None:
            raise VesselVisualReportNotFoundError("artifact was not found")
        # Exact canonical read, validation, and rendering do not access the run store.
        metadata = artifact.metadata
        registry = getattr(self.runtime, "extension_registry", None)
        if registry is None:  # Compatibility for minimal standalone render runtimes.
            artifact = self.runtime.validate_artifact(artifact.markdown)
            metadata = artifact.metadata
        else:
            key = (artifact.content_hash, json.dumps(registry.describe(), sort_keys=True))
            with self.guard:
                if key not in self.validated:
                    registry.validate(metadata.get("extensions"))
                    self.validated[key] = True
                    while len(self.validated) > 64:
                        self.validated.popitem(last=False)
                self.validated.move_to_end(key)
        detection = metadata.get("extensions", {}).get(DETECTION)
        if (
            metadata["kind"] != "observation"
            or metadata["document_type"] != "finding"
            or detection is None
            or detection["sensor"] not in {"sentinel-1", "sentinel-2"}
        ):
            raise VesselVisualReportError(
                "UNSUPPORTED_FINDING", "a saved Sentinel Ship finding is required"
            )
        retained = self.retained.find(artifact.content_hash)
        if retained is not None:
            return artifact, retained[0], retained[1]
        from geonemo.packs.maritime.client.vessel_detection import VesselSensor

        revision = self.renderer._revision(
            self.renderer._renderer_for(VesselSensor(detection["sensor"]))
        )
        cache = self.renderer._cache_dir(metadata["project_id"], artifact.content_hash, revision)
        cache.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        return artifact, revision, cache

    @staticmethod
    def _state_path(cache: Path) -> Path:
        return cache.parent / (cache.name + ".job.json")

    def _write(self, cache: Path, state: dict) -> None:
        path = self._state_path(cache)
        import uuid

        temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
        temporary.write_text(
            json.dumps(state, sort_keys=True, separators=(",", ":")), encoding="utf-8"
        )
        os.replace(temporary, path)

    @staticmethod
    def _stamp(cache, report):
        paths = [cache, cache / ".service.json", *(cache / r.name for r in report.resources)]
        if any(path.is_symlink() for path in paths):
            raise OSError("unsafe derived cache")
        return tuple(
            (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
            for s in (path.stat() for path in paths)
        )

    def _report(self, cache):
        # Revalidate hashes after any file change, once per process, rather than
        # reading hundreds of MB for each viewport tile or two-second status poll.
        with self.guard:
            entry = self.verified_reports.get(cache)
            try:
                if entry and self._stamp(cache, entry[1]) == entry[0]:
                    return entry[1].model_copy(update={"cached": True})
            except OSError:
                pass
            self.verified_reports.pop(cache, None)
            try:
                candidate = VesselDetectionVisualReport.model_validate_json(
                    (cache / ".service.json").read_bytes()
                ).model_copy(update={"cached": True})
                before = self._stamp(cache, candidate)
            except (OSError, ValueError):
                return None
            report = self.renderer._load_cache(cache, cached=True)
            if report is not None:
                try:
                    stamp = self._stamp(cache, report)
                except OSError:
                    return None
                if stamp != before or report != candidate:
                    return None
                if len(self.verified_reports) >= 64:
                    self.verified_reports.clear()
                self.verified_reports[cache] = (stamp, report)
            return report

    def _ready(self, artifact, revision: str, cache: Path, report) -> GkbShipVisualization:
        base = (
            f"/v1/gkb/artifacts/{quote(artifact.artifact_id, safe='')}/"
            "ship-visualization/artifacts/"
        )
        resources = [
            GkbShipVisualizationResource.model_validate(
                {**item.model_dump(), "resource_uri": base + item.name}
            )
            for item in report.resources
        ]
        return GkbShipVisualization(
            artifact_id=artifact.artifact_id,
            content_hash=artifact.content_hash,
            renderer_revision=revision,
            status="ready",
            visualization_complete=True,
            cached=report.cached,
            resources=tuple(resources),
            manifest=report.manifest,
        )

    def request(self, artifact_id: str) -> GkbShipVisualization:
        artifact, revision, cache = self._context(artifact_id)
        report = self._report(cache)
        if report is not None and self.tiles.load(cache, report) is not None:
            return self._ready(artifact, revision, cache, report)
        self._submit(artifact, revision, cache)
        return self.status(artifact_id)

    def _submit(self, artifact, revision: str, cache: Path) -> None:
        key = str(cache)
        with self.guard:
            if key in self.pending:
                return
            if not self.slots.acquire(blocking=False):
                raise VesselVisualReportError(
                    "QUEUE_FULL", "visualization queue is full", retryable=True
                )
            # Each worker owns the persisted state under a process-shared flock.
            path = self._state_path(cache)
            try:
                with path.open("x", encoding="utf-8") as output:
                    json.dump(
                        {
                            "artifact_id": artifact.artifact_id,
                            "content_hash": artifact.content_hash,
                            "renderer_revision": revision,
                            "status": "queued",
                        },
                        output,
                    )
            except FileExistsError:
                if not path.is_symlink() and json.loads(path.read_text()).get("status") in {
                    "failed",
                    "ready",
                }:
                    self._write(
                        cache,
                        {
                            "artifact_id": artifact.artifact_id,
                            "content_hash": artifact.content_hash,
                            "renderer_revision": revision,
                            "status": "queued",
                        },
                    )
            future = self.executor.submit(self._work, artifact, revision, cache)
            self.pending[key] = future

            def done(_future):
                with self.guard:
                    self.pending.pop(key, None)
                    self.slots.release()

            future.add_done_callback(done)

    def _work(self, artifact, revision: str, cache: Path) -> None:
        with self.renderer._lock(cache.parent / ("." + cache.name + ".lock")):
            state = {
                "artifact_id": artifact.artifact_id,
                "content_hash": artifact.content_hash,
                "renderer_revision": revision,
                "status": "running",
            }
            self._write(cache, state)
            try:
                report = self._report(cache)
                if report is None and cache.exists():
                    if cache.is_symlink():
                        raise VesselVisualReportError("CACHE_INVALID", "derived cache is invalid")
                    shutil.rmtree(cache)
                run = SimpleNamespace(id=artifact.metadata["extensions"][DETECTION]["run_id"])
                if report is None:
                    report = self.renderer._render_uncached(
                        run, artifact.metadata["project_id"], revision, cache, artifact=artifact
                    )
                if report.manifest.get("artifact", {}).get("content_hash") != artifact.content_hash:
                    raise VesselVisualReportError(
                        "RENDER_PROTOCOL_ERROR", "rendered artifact identity is invalid"
                    )
                self.tiles.prepare(cache, artifact, report)
                state["status"] = "ready"
            except VesselVisualReportError as exc:
                state.update(
                    status="failed",
                    error={"code": exc.code, "message": exc.message, "retryable": exc.retryable},
                )
            except Exception as exc:  # noqa: BLE001 - never expose storage paths to clients
                self.runtime.error_reporter.capture(exc, component="gkb-ship", operation="render")
                state.update(
                    status="failed",
                    error={
                        "code": "RENDER_FAILED",
                        "message": "saved finding visualization failed",
                        "retryable": True,
                    },
                )
            self._write(cache, state)

    def status(self, artifact_id: str) -> GkbShipVisualization:
        artifact, revision, cache = self._context(artifact_id)
        report = self._report(cache)
        if report is not None and self.tiles.load(cache, report) is not None:
            return self._ready(artifact, revision, cache, report)
        path = self._state_path(cache)
        if path.exists() and not path.is_symlink():
            state = json.loads(path.read_text())
        else:
            raise VesselVisualReportNotFoundError("visualization has not been requested")
        # Lazy recovery handles queued/running jobs interrupted by process restart.
        if state["status"] in {"queued", "running"}:
            self._submit(artifact, revision, cache)
        elif state["status"] == "ready" and report is not None:
            self._submit(artifact, revision, cache)
            state = {"status": "queued"}
        elif state["status"] == "ready":
            state = {
                "status": "failed",
                "error": {
                    "code": "CACHE_INVALID",
                    "message": "derived resources failed verification",
                    "retryable": True,
                },
            }
        return GkbShipVisualization(
            artifact_id=artifact_id,
            content_hash=artifact.content_hash,
            renderer_revision=revision,
            status=state["status"],
            error=state.get("error"),
        )

    def retain(self, artifact_id: str) -> GkbShipVisualization:
        """Promote a complete report atomically; preserve existing assets on quota failure."""
        artifact, revision, cache = self._context(artifact_id)
        report = self._report(cache)
        if report is None or self.tiles.load(cache, report) is None:
            path = self._state_path(cache)
            visualization = (
                self.status(artifact_id)
                if path.exists() and not path.is_symlink()
                else self.request(artifact_id)
            )
            if visualization.status != "ready" or not visualization.visualization_complete:
                return visualization
            # A worker can finish between our first read and status/request. Ready
            # describes rendering; managed completion also requires durable promotion.
            report = self._report(cache)
            if report is None or self.tiles.load(cache, report) is None:
                raise VesselVisualReportError(
                    "RETAINED_ASSETS_INVALID",
                    "ready report changed before retention",
                    retryable=True,
                )
        target = self.retained.retain(artifact, revision, cache)
        report = self._report(target)
        if report is None or self.tiles.load(target, report) is None:
            raise VesselVisualReportError(
                "RETAINED_ASSETS_INVALID", "retained report failed verification", retryable=True
            )
        return self._ready(artifact, revision, target, report)

    def read_resource(self, artifact_id: str, name: str) -> tuple[bytes, str, str]:
        if not _ARTIFACT_NAME.fullmatch(name):
            raise VesselVisualReportNotFoundError("visualization resource was not found")
        artifact, revision, cache = self._context(artifact_id)
        report = self._report(cache)
        if report is None:
            raise VesselVisualReportNotFoundError("verified visualization resource was not found")
        resource = next((item for item in report.resources if item.name == name), None)
        if resource is None:
            raise VesselVisualReportNotFoundError("visualization resource was not found")
        path = cache / name
        content = path.read_bytes()
        import hashlib

        if (
            len(content) != resource.byte_size
            or hashlib.sha256(content).hexdigest() != resource.sha256
        ):
            raise VesselVisualReportNotFoundError("visualization resource failed verification")
        return content, resource.media_type, resource.sha256

    def tile_source(self, artifact_id: str) -> GkbShipTileSource:
        artifact, _, cache = self._context(artifact_id)
        report = self._report(cache)
        source = self.tiles.load(cache, report) if report is not None else None
        if (
            source is None
            or source.content_hash != artifact.content_hash
            or source.artifact_id != artifact_id
        ):
            raise VesselVisualReportNotFoundError("verified image tiles were not found")
        base = f"/v1/gkb/artifacts/{quote(artifact_id, safe='')}/ship-visualization/tiles/"
        return source.model_copy(update={"tile_endpoint": base + source.revision})

    def read_tile(self, artifact_id, revision, z, x, y):
        artifact, _, cache = self._context(artifact_id)
        report = self._report(cache)
        source = self.tiles.load(cache, report) if report is not None else None
        if source is None:
            raise VesselVisualReportNotFoundError("verified image tiles were not found")
        return self.tiles.read(cache, report, source, revision, z, x, y)

    def close(self) -> None:
        self.executor.shutdown(wait=True, cancel_futures=True)

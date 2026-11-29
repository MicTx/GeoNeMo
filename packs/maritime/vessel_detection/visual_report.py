# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic, bounded visual reports for succeeded Sentinel-1 and Sentinel-2 runs."""

from __future__ import annotations

import fcntl
import hashlib
import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from geonemo.packs.maritime.client.vessel_detection import (
    VesselDetectionVisualReport,
    VesselRunStatus,
    VesselSensor,
    VesselVisualReportResource,
)
from geonemo.packs.sentinel.resolver import CollectionResolutionError, ManifestCollectionResolver

_ARTIFACT_NAME = re.compile(
    r"^(?:overview\.png|candidate-sheet-[0-9]{3}\.png|report\.md|report\.html|manifest\.json)$"
)
_MEDIA_TYPES = {
    ".png": "image/png",
    ".md": "text/markdown",
    ".html": "text/html",
    ".json": "application/json",
}
_BANDS = ("B04", "B03", "B02")


class VesselVisualReportError(RuntimeError):
    """A safe visualization failure that does not alter detector state."""

    def __init__(self, code: str, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable


class VesselVisualReportConflictError(VesselVisualReportError):
    pass


class VesselVisualReportNotFoundError(LookupError):
    pass


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_component(value: str, label: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", value):
        raise VesselVisualReportError("INVALID_IDENTIFIER", f"{label} is invalid")
    return value


class VesselVisualReportService:
    """Resolve, render, cache, and retrieve one run-scoped visual report."""

    def __init__(self, runtime: Any) -> None:
        self.runtime = runtime
        settings = runtime.settings
        self.renderer = settings.vessel_report_renderer_path
        self.root = settings.state_root / "vessel-visual-reports"
        self.scratch_root = settings.state_root / "vessel-visual-report-scratch"

    def _renderer_for(self, sensor: VesselSensor) -> Path:
        if sensor is VesselSensor.SENTINEL_1:
            return self.runtime.settings.vessel_s1_report_renderer_path
        return self.renderer

    @property
    def renderer_revision(self) -> str:
        return self._revision(self.renderer)

    @staticmethod
    def _revision(renderer: Path) -> str:
        try:
            info = renderer.lstat()
            path = renderer.resolve(strict=True)
        except OSError as exc:
            raise VesselVisualReportError(
                "RENDERER_UNAVAILABLE", "visual report renderer is unavailable", retryable=True
            ) from exc
        if renderer.is_symlink() or not path.is_file() or info.st_size > 4 * 1024 * 1024:
            raise VesselVisualReportError(
                "RENDERER_UNAVAILABLE", "visual report renderer is unavailable", retryable=True
            )
        runtime = {
            name: importlib.metadata.version(name) for name in ("numpy", "pillow", "rasterio")
        }
        helpers = {}
        helper = path.parent / "vessel_report_common.py"
        if helper.exists():
            if (
                helper.is_symlink()
                or not helper.is_file()
                or helper.stat().st_size > 4 * 1024 * 1024
            ):
                raise VesselVisualReportError("RENDERER_UNAVAILABLE", "renderer helper is invalid")
            helpers[helper.name] = _sha256_file(helper)
        identity = json.dumps(
            {"script_sha256": _sha256_file(path), "helpers": helpers, "runtime": runtime},
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
        return hashlib.sha256(identity).hexdigest()

    def render(self, run_id: str, *, project_id: str) -> VesselDetectionVisualReport:
        run_id = _safe_component(run_id, "run_id")
        project_id = _safe_component(project_id, "project_id")
        store = self.runtime.vessel_detection_store
        if store is None:
            raise VesselVisualReportError(
                "VESSEL_DETECTION_UNAVAILABLE", "vessel detection is unavailable", retryable=True
            )
        run = store.get_run(run_id, project_id=project_id)
        if run.status is not VesselRunStatus.SUCCEEDED:
            raise VesselVisualReportConflictError(
                "RUN_NOT_SUCCEEDED", "visual reports require a succeeded vessel-detection run"
            )
        revision = self._revision(self._renderer_for(run.sensor))
        cache = self._cache_dir(project_id, run_id, revision)
        cache.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with self._lock(cache.parent / f".{cache.name}.lock"):
            cached = self._load_cache(cache, cached=True)
            if cached is not None:
                return cached
            return self._render_uncached(run, project_id, revision, cache)

    def read_artifact(self, run_id: str, artifact: str, *, project_id: str) -> tuple[bytes, str]:
        run_id = _safe_component(run_id, "run_id")
        project_id = _safe_component(project_id, "project_id")
        if not _ARTIFACT_NAME.fullmatch(artifact):
            raise VesselVisualReportNotFoundError("visual report artifact was not found")
        run = self.runtime.vessel_detection_store.get_run(run_id, project_id=project_id)
        revision = self._revision(self._renderer_for(run.sensor))
        cache = self._cache_dir(project_id, run_id, revision)
        verified = self._verified_cache(cache, cached=True, artifact=artifact)
        if verified is None:
            raise VesselVisualReportNotFoundError("visual report artifact was not found")
        report, payload = verified
        resource = next((item for item in report.resources if item.name == artifact), None)
        if resource is None or payload is None:
            raise VesselVisualReportNotFoundError("visual report artifact was not found")
        return payload, resource.media_type

    def _render_uncached(
        self, run: Any, project_id: str, revision: str, cache: Path, *, artifact: Any = None
    ) -> VesselDetectionVisualReport:
        settings = self.runtime.settings
        pages = self._result_pages(run.id, project_id) if artifact is None else None
        total = (
            pages[0]["total"]
            if pages
            else artifact.metadata["extensions"]["geonemo.ship-detection/v4"]["total"]
        )
        if total > settings.vessel_report_max_candidates:
            raise VesselVisualReportError(
                "CANDIDATE_LIMIT_EXCEEDED", "finding exceeds the visual report candidate limit"
            )
        assets = None
        annotation = None
        s1 = (
            run.sensor is VesselSensor.SENTINEL_1
            if artifact is None
            else artifact.metadata["extensions"]["geonemo.ship-detection/v4"]["sensor"]
            == "sentinel-1"
        )
        if artifact is None:
            try:
                manifest = ManifestCollectionResolver(self.runtime).resolve(run.sensor, run.source)
            except CollectionResolutionError as exc:
                raise VesselVisualReportError(
                    exc.code, exc.message, retryable=exc.retryable
                ) from exc
            self._validate_source(pages[0]["source"], manifest)
            s1 = run.sensor is VesselSensor.SENTINEL_1
            annotation = None
            if s1:
                from .preflight import validate_s1_manifest

                try:
                    checked = validate_s1_manifest(manifest)
                except CollectionResolutionError as exc:
                    raise VesselVisualReportError(exc.code, exc.message) from exc
                assets = {
                    "VV": next(
                        a
                        for a in manifest.assets
                        if a.semantic_role == "measurement" and a.polarization == "VV"
                    )
                }
                annotation = next(
                    a
                    for a in manifest.assets
                    if a.semantic_role == "annotation" and a.polarization == "VV"
                )
            else:
                assets = self._select_bands(manifest.assets)
            total_source_bytes = sum(item.byte_size for item in assets.values()) + (
                annotation.byte_size if annotation else 0
            )
            if total_source_bytes > settings.vessel_report_max_source_bytes:
                raise VesselVisualReportError(
                    "SOURCE_LIMIT_EXCEEDED", "source assets exceed the staging limit"
                )

        self.scratch_root.mkdir(parents=True, exist_ok=True, mode=0o700)
        with tempfile.TemporaryDirectory(prefix=f"{run.id}-", dir=self.scratch_root) as temporary:
            staging = Path(temporary)
            output = staging / "output"
            output.mkdir(mode=0o700)
            if artifact is not None:
                from geonemo.packs.maritime.gkb.ship_media import stage_media

                source = artifact.metadata["extensions"]["geonemo.ship-detection/v4"]["source"]
                if s1:
                    bands, receipts = stage_media(
                        self.runtime, source, staging, sensor="sentinel-1"
                    )
                else:
                    bands, receipts = stage_media(self.runtime, source, staging)
                request = {
                    "artifact": {
                        "artifact_id": artifact.artifact_id,
                        "content_hash": artifact.content_hash,
                        "metadata": artifact.metadata,
                    },
                    "bands": bands,
                    "media_receipts": receipts,
                }
            else:
                bands = []
                for band in assets:
                    asset = assets[band]
                    suffix = asset.path.suffix.casefold()
                    staged_name = f"{band}{suffix}"
                    staged = staging / staged_name
                    self._copy_asset(asset.path, staged, asset.sha256, asset.byte_size)
                    self._validate_raster_limit(
                        staged,
                        settings.vessel_s1_report_max_source_pixels
                        if s1
                        else settings.vessel_report_max_source_pixels,
                    )
                    bands.append(
                        {
                            "band": band,
                            "collection": run.source.collection,
                            "record_id": manifest.source.record_id,
                            "asset_id": asset.id,
                            "media_contract_version": "2.1",
                            "media_type": asset.media_type,
                            "media_role": "source",
                            "georeferencing_method": checked["vv"]["georef"].method
                            if s1
                            else "affine_crs",
                            "file": staged_name,
                            "sha256": asset.sha256,
                        }
                    )
                if annotation:
                    staged_annotation = staging / "annotation-vv.xml"
                    self._copy_asset(
                        annotation.path, staged_annotation, annotation.sha256, annotation.byte_size
                    )
                    bands[0]["annotation"] = {
                        "file": staged_annotation.name,
                        "sha256": annotation.sha256,
                        "asset_id": annotation.id,
                    }
                request = {"result_pages": pages, "bands": bands}
            payload = json.dumps(
                request, sort_keys=True, separators=(",", ":"), allow_nan=False
            ).encode()
            command = [
                sys.executable,
                str(self._renderer_for(VesselSensor.SENTINEL_1 if s1 else VesselSensor.SENTINEL_2)),
                "render",
                "--staging-dir",
                str(staging),
                "--output-dir",
                "output",
            ]
            try:
                completed = subprocess.run(
                    command,
                    input=payload,
                    capture_output=True,
                    check=False,
                    timeout=settings.vessel_report_timeout_seconds,
                    env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
                )
            except subprocess.TimeoutExpired as exc:
                raise VesselVisualReportError(
                    "RENDER_TIMEOUT", "visual report rendering timed out", retryable=True
                ) from exc
            if completed.returncode != 0:
                raise VesselVisualReportError("RENDER_FAILED", "visual report rendering failed")
            try:
                response = json.loads(completed.stdout)
                renderer_manifest = response["data"]["manifest"]
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                raise VesselVisualReportError(
                    "RENDER_PROTOCOL_ERROR", "visual report renderer returned an invalid response"
                ) from exc
            if artifact is not None:
                detection = artifact.metadata["extensions"]["geonemo.ship-detection/v4"]
                if (
                    renderer_manifest.get("artifact", {}).get("content_hash")
                    != artifact.content_hash
                    or renderer_manifest.get("counts", {}).get("table_candidates")
                    != detection["total"]
                ):
                    raise VesselVisualReportError(
                        "RENDER_PROTOCOL_ERROR",
                        "saved finding identity or complete table is invalid",
                    )
            resources = self._validate_outputs(
                output,
                renderer_manifest,
                run.id,
                sensor=VesselSensor.SENTINEL_1 if s1 else VesselSensor.SENTINEL_2,
            )
            report = VesselDetectionVisualReport(
                run_id=run.id,
                renderer_revision=revision,
                cached=False,
                manifest=renderer_manifest,
                manifest_sha256=_sha256_file(output / "manifest.json"),
                resources=tuple(resources),
            )
            (output / ".service.json").write_text(
                json.dumps(report.model_dump(mode="json"), sort_keys=True, separators=(",", ":")),
                encoding="utf-8",
            )
            try:
                os.replace(output, cache)
            except FileExistsError:
                existing = self._load_cache(cache, cached=True)
                if existing is None:
                    raise VesselVisualReportError(
                        "CACHE_CONFLICT",
                        "visual report cache could not be committed",
                        retryable=True,
                    ) from None
                return existing
            return report

    def _result_pages(self, run_id: str, project_id: str) -> list[dict[str, Any]]:
        pages: list[dict[str, Any]] = []
        cursor: str | None = None
        seen: set[str] = set()
        while True:
            page = self.runtime.vessel_detection_store.get_result(
                run_id, project_id=project_id, limit=1000, cursor=cursor
            )
            pages.append(page.model_dump(mode="json"))
            if page.next_cursor is None:
                return pages
            if page.next_cursor in seen or len(pages) > 50:
                raise VesselVisualReportError(
                    "INVALID_PAGINATION", "vessel result pagination is inconsistent"
                )
            seen.add(page.next_cursor)
            cursor = page.next_cursor

    @staticmethod
    def _validate_source(source: dict[str, Any], manifest: Any) -> None:
        expected = {
            "collection": manifest.source.collection,
            "record_id": manifest.source.record_id,
            "product_type": manifest.product_type,
            "canonical_product_name": manifest.canonical_product_name,
            "inventory_sha256": manifest.inventory_sha256,
            "tree_sha256": manifest.tree_sha256,
        }
        if source != expected:
            raise VesselVisualReportError(
                "SOURCE_CHANGED", "authoritative source provenance no longer matches the run"
            )

    @staticmethod
    def _select_bands(assets: tuple[Any, ...]) -> dict[str, Any]:
        selected: dict[str, Any] = {}
        for band in _BANDS:
            candidates = [
                item
                for item in assets
                if (item.spectral_band or "").upper() == band
                and item.resolution_m == 10
                and item.semantic_role == "measurement"
            ]
            if len(candidates) != 1:
                raise VesselVisualReportError(
                    "AMBIGUOUS_BAND" if candidates else "MISSING_BAND",
                    f"exactly one 10-metre {band} measurement is required",
                )
            selected[band] = candidates[0]
        return selected

    @staticmethod
    def _copy_asset(source: Path, target: Path, expected_hash: str, expected_size: int) -> None:
        try:
            info = source.lstat()
            resolved = source.resolve(strict=True)
        except OSError as exc:
            raise VesselVisualReportError("SOURCE_CHANGED", "source asset is unavailable") from exc
        if source.is_symlink() or not resolved.is_file() or info.st_size != expected_size:
            raise VesselVisualReportError("SOURCE_CHANGED", "source asset changed before rendering")
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        digest = hashlib.sha256()
        try:
            descriptor = os.open(resolved, flags)
            with os.fdopen(descriptor, "rb") as incoming, target.open("xb") as outgoing:
                while chunk := incoming.read(1024 * 1024):
                    digest.update(chunk)
                    outgoing.write(chunk)
        except OSError as exc:
            target.unlink(missing_ok=True)
            raise VesselVisualReportError(
                "SOURCE_CHANGED", "source asset could not be staged"
            ) from exc
        if digest.hexdigest() != expected_hash:
            target.unlink(missing_ok=True)
            raise VesselVisualReportError("SOURCE_CHANGED", "source asset checksum changed")

    @staticmethod
    def _validate_raster_limit(path: Path, max_pixels: int) -> None:
        import rasterio

        try:
            with rasterio.Env(
                GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
                GDAL_SKIP="VRT WMS WCS HTTP",
                CPL_VSIL_CURL_ALLOWED_EXTENSIONS="",
                GDAL_PAM_ENABLED="NO",
            ):
                with rasterio.open(path, sharing=False) as dataset:
                    pixels = dataset.width * dataset.height
        except Exception as exc:  # noqa: BLE001 - normalize GDAL errors
            raise VesselVisualReportError(
                "INVALID_RASTER", "visual report source raster is invalid"
            ) from exc
        if pixels > max_pixels:
            raise VesselVisualReportError(
                "SOURCE_PIXEL_LIMIT_EXCEEDED",
                "visual report source raster exceeds the pixel limit",
            )

    def cleanup_expired(self, *, now: float | None = None, limit: int = 32) -> int:
        """Remove at most ``limit`` expired immutable cache revisions."""

        if not self.root.exists() or self.root.is_symlink():
            return 0
        cutoff = (now if now is not None else time.time()) - (
            self.runtime.settings.vessel_report_retention_days * 86400
        )
        removed = 0
        scanned = 0
        for project in self.root.iterdir():
            if scanned >= 1024 or removed >= limit:
                break
            if project.is_symlink() or not project.is_dir():
                continue
            for run in project.iterdir():
                if scanned >= 1024 or removed >= limit:
                    break
                if run.is_symlink() or not run.is_dir():
                    continue
                for revision in run.iterdir():
                    scanned += 1
                    if scanned > 1024 or removed >= limit:
                        break
                    if (
                        revision.is_symlink()
                        or not revision.is_dir()
                        or not re.fullmatch(r"[0-9a-f]{64}", revision.name)
                    ):
                        continue
                    try:
                        modified = revision.stat().st_mtime
                    except OSError:
                        continue
                    if modified < cutoff:
                        shutil.rmtree(revision)
                        removed += 1
        return removed

    def _validate_outputs(
        self, output: Path, manifest: dict[str, Any], run_id: str, *, sensor: VesselSensor
    ) -> list[VesselVisualReportResource]:
        settings = self.runtime.settings
        if manifest.get("schema_version") != "vessel-detection-visual-report/v1":
            raise VesselVisualReportError(
                "RENDER_PROTOCOL_ERROR", "visual manifest schema is invalid"
            )
        if manifest.get("run_id") != run_id:
            raise VesselVisualReportError("RENDER_PROTOCOL_ERROR", "visual manifest run is invalid")
        # Existing S2 v1 manifests identify their sensor implicitly.
        if manifest.get("sensor", VesselSensor.SENTINEL_2.value) != sensor.value:
            raise VesselVisualReportError(
                "RENDER_PROTOCOL_ERROR", "visual manifest sensor is invalid"
            )
        expected_grid = {
            VesselSensor.SENTINEL_1: "native_vv",
            VesselSensor.SENTINEL_2: "native_b04",
        }[sensor]
        if (
            not manifest.get("display", {}).get("viewer", {}).get("pan")
            or manifest.get("display", {}).get("overview_grid") != expected_grid
        ):
            raise VesselVisualReportError(
                "RENDER_PROTOCOL_ERROR", "native image navigation is unavailable"
            )
        declared = manifest.get("artifacts")
        if not isinstance(declared, list):
            raise VesselVisualReportError("RENDER_PROTOCOL_ERROR", "visual artifacts are invalid")
        hashes: dict[str, str] = {}
        kinds: dict[str, str] = {}
        for item in declared:
            try:
                name = Path(item["file"]).name
                digest = item["sha256"]
                kind = item["kind"]
            except (KeyError, TypeError) as exc:
                raise VesselVisualReportError(
                    "RENDER_PROTOCOL_ERROR", "visual artifact declaration is invalid"
                ) from exc
            if not _ARTIFACT_NAME.fullmatch(name) or name == "manifest.json" or name in hashes:
                raise VesselVisualReportError(
                    "RENDER_PROTOCOL_ERROR", "visual artifact name is invalid"
                )
            hashes[name] = digest
            kinds[name] = kind
        hashes["manifest.json"] = _sha256_file(output / "manifest.json")
        kinds["manifest.json"] = "manifest"
        if not {"overview.png", "report.html", "report.md"} <= set(hashes):
            raise VesselVisualReportError(
                "RENDER_PROTOCOL_ERROR", "report resources are incomplete"
            )
        actual = {item.name for item in output.iterdir()}
        if actual != set(hashes):
            raise VesselVisualReportError(
                "RENDER_PROTOCOL_ERROR", "visual renderer emitted unexpected artifacts"
            )
        total = 0
        resources: list[VesselVisualReportResource] = []
        for name in sorted(hashes, key=lambda item: (item != "overview.png", item)):
            path = output / name
            info = path.lstat()
            if path.is_symlink() or not path.is_file():
                raise VesselVisualReportError("RENDER_PROTOCOL_ERROR", "visual artifact is unsafe")
            if info.st_size > settings.vessel_report_max_artifact_bytes:
                raise VesselVisualReportError(
                    "ARTIFACT_LIMIT_EXCEEDED", "visual artifact is too large"
                )
            total += info.st_size
            if total > settings.vessel_report_max_total_bytes:
                raise VesselVisualReportError(
                    "ARTIFACT_LIMIT_EXCEEDED", "visual report artifacts are too large"
                )
            digest = _sha256_file(path)
            if digest != hashes[name]:
                raise VesselVisualReportError(
                    "RENDER_PROTOCOL_ERROR", "visual artifact checksum is invalid"
                )
            resources.append(
                VesselVisualReportResource(
                    name=name,
                    kind=kinds[name],
                    media_type=_MEDIA_TYPES[path.suffix.casefold()],
                    sha256=digest,
                    byte_size=info.st_size,
                    resource_uri=f"vessel-report://{run_id}/{name}",
                )
            )
        return resources

    def _cache_dir(self, project_id: str, run_id: str, revision: str) -> Path:
        return self.root / project_id / run_id / revision

    @staticmethod
    @contextmanager
    def _lock(path: Path) -> Iterator[None]:
        descriptor = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX)
            yield
        finally:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
            os.close(descriptor)

    def _load_cache(self, cache: Path, *, cached: bool) -> VesselDetectionVisualReport | None:
        verified = self._verified_cache(cache, cached=cached)
        return verified[0] if verified is not None else None

    def _verified_cache(
        self, cache: Path, *, cached: bool, artifact: str | None = None
    ) -> tuple[VesselDetectionVisualReport, bytes | None] | None:
        """Verify every resource once, retaining the exact requested bytes verified."""
        metadata = cache / ".service.json"
        try:
            if cache.is_symlink() or metadata.is_symlink() or not metadata.is_file():
                return None
            report = VesselDetectionVisualReport.model_validate_json(metadata.read_bytes())
        except (OSError, ValueError):
            return None
        payload = None
        for resource in report.resources:
            path = cache / resource.name
            try:
                info = path.lstat()
                if path.is_symlink() or not path.is_file() or info.st_size != resource.byte_size:
                    return None
                if resource.name == artifact:
                    payload = path.read_bytes()
                    if len(payload) != resource.byte_size:
                        return None
                    digest = hashlib.sha256(payload).hexdigest()
                else:
                    digest = _sha256_file(path)
                if digest != resource.sha256:
                    return None
            except OSError:
                # A concurrent rebuild can remove a corrupt cache after lstat.
                return None
        return report.model_copy(update={"cached": cached}), payload


__all__ = [
    "VesselVisualReportConflictError",
    "VesselVisualReportError",
    "VesselVisualReportNotFoundError",
    "VesselVisualReportService",
]

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Safe resolution of private, root-relative catalog media manifests."""

from __future__ import annotations

import hashlib
import hmac
import os
import stat
import threading
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from geonemo.client.catalog import CatalogMediaAssetDraft, CatalogMediaManifestDraft
from geonemo.client.media import MEDIA_CONTRACT_VERSION
from geonemo.core.config import Settings

ManifestMediaOperation = Literal["inspection", "preview", "download", "embedding"]

SUPPORTED_MEDIA_SUFFIXES = {
    ".jpg",
    ".jpeg",
    ".png",
    ".tif",
    ".tiff",
    ".webp",
    ".jp2",
    ".j2k",
}
WINDOWED_RASTER_SUFFIXES = {".tif", ".tiff", ".jp2", ".j2k"}
_VERIFIED_DOWNLOAD_CACHE_SIZE = 256
_verified_downloads: OrderedDict[tuple[object, ...], None] = OrderedDict()
_verified_downloads_lock = threading.Lock()


class ManifestMediaError(ValueError):
    """A safe, transport-neutral failure while resolving manifest media."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


@dataclass(frozen=True)
class ResolvedManifestAsset:
    path: Path
    manifest: CatalogMediaManifestDraft
    asset: CatalogMediaAssetDraft
    annotation_path: Path | None = None

    @property
    def requires_windowed_read(self) -> bool:
        return self.path.suffix.casefold() in WINDOWED_RASTER_SUFFIXES


def _stat_signature(path: Path, value: os.stat_result) -> tuple[object, ...]:
    return (
        str(path),
        value.st_dev,
        value.st_ino,
        value.st_size,
        value.st_mtime_ns,
        value.st_ctime_ns,
    )


def _verify_download_checksum(path: Path, expected_sha256: str) -> None:
    try:
        before = path.stat()
    except OSError as exc:
        raise ManifestMediaError(409, "record media asset could not be verified") from exc
    key = (*_stat_signature(path, before), expected_sha256)
    with _verified_downloads_lock:
        if key in _verified_downloads:
            _verified_downloads.move_to_end(key)
            return
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            opened = os.fstat(stream.fileno())
            if _stat_signature(path, opened) != _stat_signature(path, before):
                raise ManifestMediaError(409, "record media asset changed during verification")
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
            finished = os.fstat(stream.fileno())
        after = path.stat()
    except ManifestMediaError:
        raise
    except OSError as exc:
        raise ManifestMediaError(409, "record media asset could not be verified") from exc
    if _stat_signature(path, finished) != _stat_signature(path, before) or _stat_signature(
        path, after
    ) != _stat_signature(path, before):
        raise ManifestMediaError(409, "record media asset changed during verification")
    if not hmac.compare_digest(digest.hexdigest(), expected_sha256):
        raise ManifestMediaError(409, "record media asset checksum has changed")
    with _verified_downloads_lock:
        _verified_downloads[key] = None
        _verified_downloads.move_to_end(key)
        while len(_verified_downloads) > _VERIFIED_DOWNLOAD_CACHE_SIZE:
            _verified_downloads.popitem(last=False)


def _validated_manifest(
    raw_manifest: CatalogMediaManifestDraft | object,
) -> CatalogMediaManifestDraft:
    # Catalog rows written before the v2 contract did not carry an explicit
    # version. Normalize those persisted payloads at the serving boundary;
    # typed ingress keeps the same default temporarily for v1 compatibility,
    # while all newly serialized manifests include the explicit version.
    if isinstance(raw_manifest, Mapping) and "contract_version" not in raw_manifest:
        raw_manifest = {**raw_manifest, "contract_version": MEDIA_CONTRACT_VERSION}
    try:
        return CatalogMediaManifestDraft.model_validate(raw_manifest)
    except Exception as exc:  # noqa: BLE001 - catalog payload is untrusted input
        raise ManifestMediaError(409, "record media manifest is invalid") from exc


def _selected_asset(
    manifest: CatalogMediaManifestDraft,
    *,
    asset_id: str | None,
    operation: ManifestMediaOperation,
) -> CatalogMediaAssetDraft:
    selected_id = asset_id
    if selected_id is None:
        if operation == "preview":
            selected_id = manifest.preview_asset_id or manifest.default_inspection_asset_id
        elif operation == "embedding":
            # Native inspection media is authoritative for embeddings.  A preview is
            # used only by products that do not expose an inspection asset at all.
            selected_id = manifest.default_inspection_asset_id or manifest.preview_asset_id
        else:
            selected_id = manifest.default_inspection_asset_id
    if selected_id is None:
        raise ManifestMediaError(404, "record media asset is unavailable")
    selected = next((item for item in manifest.assets if item.id == selected_id), None)
    if selected is None:
        raise ManifestMediaError(404, "record media asset is unavailable")
    if operation == "download":
        # Catalog rows written before v2.1 only declared inspection assets. Preserve
        # their download behavior while requiring the explicit role for new support
        # files that cannot be raster-inspected.
        if "download" not in selected.roles and not (
            manifest.contract_version == "2.0" and "inspection" in selected.roles
        ):
            raise ManifestMediaError(404, "record media asset is unavailable")
    elif operation in {"preview", "embedding"}:
        if not {"preview", "inspection"}.intersection(selected.roles):
            raise ManifestMediaError(404, "record media asset is unavailable")
    elif "inspection" not in selected.roles:
        raise ManifestMediaError(404, "record media asset is unavailable")
    return selected


def resolve_manifest_asset(
    raw_manifest: CatalogMediaManifestDraft | object,
    settings: Settings,
    *,
    asset_id: str | None = None,
    operation: ManifestMediaOperation = "inspection",
) -> ResolvedManifestAsset:
    """Resolve exactly one manifest asset beneath one configured non-symlink root."""

    manifest = _validated_manifest(raw_manifest)
    selected = _selected_asset(manifest, asset_id=asset_id, operation=operation)
    relative_parts = (*Path(manifest.product_root).parts, *Path(selected.relative_path).parts)
    matches: list[Path] = []
    symlink_seen = False
    for configured_root in settings.media_roots:
        try:
            if configured_root.is_symlink():
                symlink_seen = True
                continue
            root = configured_root.resolve(strict=True)
            candidate = root.joinpath(*relative_parts)
            current = root
            unsafe = False
            for part in relative_parts:
                current = current / part
                if stat.S_ISLNK(current.lstat().st_mode):
                    symlink_seen = True
                    unsafe = True
                    break
            if unsafe:
                continue
            resolved = candidate.resolve(strict=True)
            if not resolved.is_relative_to(root):
                raise ManifestMediaError(403, "record media is outside configured roots")
            if resolved.is_file():
                matches.append(resolved)
        except FileNotFoundError:
            continue
        except OSError:
            continue
    if not matches:
        if symlink_seen:
            raise ManifestMediaError(403, "record media contains a symbolic link")
        raise ManifestMediaError(404, "record media asset is unavailable")
    if len(matches) != 1:
        raise ManifestMediaError(409, "record media asset resolution is ambiguous")

    path = matches[0]
    size = path.stat().st_size
    if size != selected.byte_size:
        raise ManifestMediaError(409, "record media asset size has changed")
    suffix = path.suffix.casefold()
    if operation != "download" and suffix not in SUPPORTED_MEDIA_SUFFIXES:
        raise ManifestMediaError(415, "record media format is unsupported")
    source_limit = (
        settings.max_manifest_media_source_bytes
        if suffix in WINDOWED_RASTER_SUFFIXES
        else settings.max_media_source_bytes
    )
    if operation != "download" and size > source_limit:
        raise ManifestMediaError(413, "media source exceeds configured byte limit")
    if operation == "download" and selected.sha256 is not None:
        _verify_download_checksum(path, selected.sha256)
    annotation_path: Path | None = None
    if selected.georeferencing_annotation_path is not None:
        asset_parts = Path(selected.relative_path).parts
        product_root = path.parents[len(asset_parts) - 1]
        annotation_parts = Path(selected.georeferencing_annotation_path).parts
        candidate = product_root.joinpath(*annotation_parts)
        current = product_root
        try:
            for part in annotation_parts:
                current = current / part
                if stat.S_ISLNK(current.lstat().st_mode):
                    raise ManifestMediaError(
                        403, "record media annotation contains a symbolic link"
                    )
            annotation_path = candidate.resolve(strict=True)
        except OSError as exc:
            raise ManifestMediaError(409, "record media annotation is unavailable") from exc
        if not annotation_path.is_relative_to(product_root) or not annotation_path.is_file():
            raise ManifestMediaError(403, "record media annotation is outside the product root")
    return ResolvedManifestAsset(
        path=path,
        manifest=manifest,
        asset=selected,
        annotation_path=annotation_path,
    )

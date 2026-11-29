# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded host-local media reads for the backend embedding path."""

from __future__ import annotations

import base64
import mimetypes
import os
import stat
from pathlib import Path
from urllib.parse import unquote, urlparse

from geonemo.client.catalog import CatalogMediaManifestDraft
from geonemo.core.config import Settings

from .manifest_media import ManifestMediaError, resolve_manifest_asset
from .media_inspection import render_preview, source_description

# The recipe of manifest_image_data_url's rendering, which works for any manifest raster.
# The value keeps its original name, so the recipe's identity does not change.
DISPLAY_RECIPE = "sentinel-display-v1"


class UnsafeMediaInputError(ValueError):
    def __init__(self, message: str, *, category: str = "media_input") -> None:
        super().__init__(message)
        self.category = category


def _image_signature(value):
    # Reads may update atime; only file identity/content and access-mode changes
    # invalidate an immutable source read.
    return (
        value.st_dev,
        value.st_ino,
        value.st_mode,
        value.st_size,
        value.st_mtime_ns,
        value.st_ctime_ns,
    )


def image_bytes(
    source_uri: str, settings: Settings, *, max_bytes: int | None = None
) -> tuple[bytes, str]:
    """Read an ordinary image from an admitted media root within the byte limit."""
    parsed = urlparse(source_uri)
    if parsed.scheme not in {"", "file"} or parsed.netloc not in {"", "localhost"}:
        raise UnsafeMediaInputError(
            "image embedding accepts only host-local paths under configured media roots"
        )
    raw_path = unquote(parsed.path) if parsed.scheme == "file" else source_uri
    requested = Path(raw_path).expanduser()
    if requested.is_symlink():
        raise UnsafeMediaInputError("media path must be a regular non-symlink file")
    path = requested.resolve(strict=True)
    roots = [root.expanduser().resolve() for root in settings.media_roots]
    if not any(path.is_relative_to(root) for root in roots):
        raise UnsafeMediaInputError("media path is outside configured media roots")
    if not path.is_file() or path.is_symlink():
        raise UnsafeMediaInputError("media path must be a regular non-symlink file")
    byte_limit = min(
        settings.max_ingest_media_bytes,
        max_bytes if max_bytes is not None else settings.max_ingest_media_bytes,
    )
    if byte_limit < 1:
        raise UnsafeMediaInputError(
            "media byte limit must be positive", category="budget_exhausted"
        )
    size = path.stat().st_size
    if size > byte_limit:
        raise UnsafeMediaInputError(
            "media input exceeds the configured byte limit", category="budget_exhausted"
        )
    media_type = mimetypes.guess_type(path.name)[0]
    if media_type is None or not media_type.startswith("image/"):
        raise UnsafeMediaInputError("media input must have a recognized image type")
    before = path.stat()
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(descriptor, "rb") as stream:
        opened = os.fstat(stream.fileno())
        if not stat.S_ISREG(opened.st_mode) or _image_signature(opened) != _image_signature(before):
            raise UnsafeMediaInputError("media changed before reading")
        content = stream.read(byte_limit + 1)
        finished = os.fstat(stream.fileno())
    if (
        _image_signature(finished) != _image_signature(before)
        or _image_signature(path.stat()) != _image_signature(before)
        or path.resolve(strict=True) != path
    ):
        raise UnsafeMediaInputError("media changed during reading")
    if len(content) > byte_limit:
        raise UnsafeMediaInputError(
            "media input exceeds the configured byte limit", category="budget_exhausted"
        )
    return content, media_type


def image_data_url(source_uri: str, settings: Settings) -> str:
    content, media_type = image_bytes(source_uri, settings)
    return f"data:{media_type};base64,{base64.b64encode(content).decode('ascii')}"


def manifest_image_data_url(
    manifest: CatalogMediaManifestDraft | object,
    settings: Settings,
) -> tuple[str, str, str]:
    """Render one deterministic, bounded manifest asset for multimodal embedding."""

    try:
        selected = resolve_manifest_asset(manifest, settings, operation="embedding")
    except ManifestMediaError as exc:
        raise UnsafeMediaInputError(
            "manifest media could not be resolved",
            category="manifest_resolution",
        ) from exc

    try:
        description = source_description(
            selected.path,
            {},
            require_windowed=selected.requires_windowed_read,
        )
        pixel_count = int(description["width"]) * int(description["height"])
        pixel_limit = (
            settings.max_manifest_media_pixels
            if selected.requires_windowed_read
            else settings.max_media_pixels
        )
        if pixel_count > pixel_limit:
            raise UnsafeMediaInputError(
                "manifest media exceeds the configured pixel limit",
                category="raster_rendering",
            )
        body = render_preview(
            selected.path,
            max_width=1024,
            max_height=1024,
            bands=None,
            stretch="percentile",
            require_windowed=selected.requires_windowed_read,
        )
    except UnsafeMediaInputError:
        raise
    except Exception as exc:  # noqa: BLE001 - raster libraries raise varied errors
        raise UnsafeMediaInputError(
            "manifest media could not be rendered",
            category="raster_rendering",
        ) from exc

    if len(body) > min(settings.max_ingest_media_bytes, settings.max_media_response_bytes):
        raise UnsafeMediaInputError(
            "rendered media exceeds the configured byte limit",
            category="raster_rendering",
        )
    data_url = f"data:image/jpeg;base64,{base64.b64encode(body).decode('ascii')}"
    return data_url, selected.asset.id, DISPLAY_RECIPE

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded server-directory discovery for the console ingest workflow."""

from __future__ import annotations

import hashlib
import mimetypes
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image

from geonemo.client.catalog import CatalogRecordDraft
from geonemo.core.config import Settings

from .media_inputs import image_bytes


class UnsafeIngestDirectoryError(ValueError):
    """Raised when a requested directory is outside the configured media roots."""


@dataclass(frozen=True)
class DiscoveredMedia:
    path: Path
    root: Path

    @property
    def relative_path(self) -> str:
        return self.path.relative_to(self.root).as_posix()

    @property
    def record_id(self) -> str:
        # Include the resolved root so identical relative names in separate
        # allowlisted roots cannot overwrite one another. Only the digest is
        # public; the host path remains a backend implementation detail.
        identity = f"{self.root}\0{self.relative_path}"
        digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:32]
        return f"media_{digest}"


def resolve_ingest_directory(value: str, settings: Settings) -> tuple[Path, Path]:
    """Resolve an absolute or root-relative directory without escaping media roots."""

    if "\x00" in value:
        raise UnsafeIngestDirectoryError("ingest directory contains an invalid character")
    roots: list[Path] = []
    for configured_root in settings.media_roots:
        try:
            root = configured_root.expanduser().resolve(strict=True)
        except OSError:
            continue
        if root.is_dir():
            roots.append(root)
    requested = Path(value).expanduser()
    candidates = [requested] if requested.is_absolute() else [root / requested for root in roots]
    for candidate in candidates:
        try:
            resolved = candidate.resolve(strict=True)
        except OSError:
            continue
        containing = next((root for root in roots if resolved.is_relative_to(root)), None)
        if containing is None:
            continue
        if not resolved.is_dir() or candidate.is_symlink():
            continue
        return resolved, containing
    raise UnsafeIngestDirectoryError(
        "ingest directory must be an existing directory under a configured media root"
    )


def discover_media(directory: Path, root: Path, *, limit: int) -> tuple[DiscoveredMedia, ...]:
    """Return deterministic regular image files without following directory symlinks."""

    discovered: list[DiscoveredMedia] = []
    for path in sorted(directory.rglob("*")):
        if path.is_symlink() or not path.is_file():
            continue
        resolved = path.resolve(strict=True)
        if not resolved.is_relative_to(root):
            continue
        media_type = mimetypes.guess_type(path.name)[0]
        if media_type is None or not media_type.startswith("image/"):
            continue
        discovered.append(DiscoveredMedia(path=resolved, root=root))
        if len(discovered) > limit:
            raise UnsafeIngestDirectoryError(
                f"ingest directory exceeds the configured {limit}-file limit"
            )
    return tuple(discovered)


def catalog_draft(media: DiscoveredMedia, settings: Settings) -> CatalogRecordDraft:
    """Build a bounded catalog draft while keeping absolute host paths private."""

    content, media_type = image_bytes(str(media.path), settings)
    with Image.open(BytesIO(content)) as image:
        width, height = image.size
        image_format = image.format or ""
    checksum = hashlib.sha256(content).hexdigest()
    metadata: dict[str, Any] = {
        "filename": media.path.name,
        "relative_path": media.relative_path,
        "width": width,
        "height": height,
        "format": image_format,
        "source_checksum": checksum,
        "media_type": Image.MIME.get(image_format) or media_type,
    }
    return CatalogRecordDraft(
        id=media.record_id,
        source_uri=str(media.path),
        metadata=metadata,
    )


__all__ = [
    "DiscoveredMedia",
    "UnsafeIngestDirectoryError",
    "catalog_draft",
    "discover_media",
    "resolve_ingest_directory",
]

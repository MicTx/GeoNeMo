# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Immutable bounded source assets; public callers only see opaque IDs and hashes."""

from __future__ import annotations

import base64
import hashlib
import os
import tempfile
from pathlib import Path

from geonemo.client.layers import LayerAssetReceipt, LayerRasterResult

from .contracts import LayerError


class LayerAssets:
    max_bytes = 4 * 1024 * 1024

    def __init__(self, layers, root):
        self.layers, self.root = layers, Path(root)
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)

    def _admit(
        self,
        principal,
        collection_id,
        layer_id,
        record_id,
        asset_id,
        *,
        write=False,
        record_revision=None,
        layer_version=None,
    ):
        layer = self.layers.descriptor(principal, collection_id, layer_id)
        self.layers.authorize(principal, layer, "ingest" if write else "asset_read")
        if not write:
            self.layers.adapter(layer, "asset_read")
        row = self.layers.read(
            principal,
            collection_id,
            layer_id,
            record_id,
            revision_id=record_revision,
            layer_version=layer_version,
        )
        asset = next((a for a in row.assets if a.id == asset_id), None)
        if asset is None:
            raise LayerError("NOT_FOUND", "record does not declare this asset")
        return row, asset

    def put(self, principal, collection_id, layer_id, record_id, asset_id, upload):
        row, asset = self._admit(
            principal, collection_id, layer_id, record_id, asset_id, write=True
        )
        try:
            content = base64.b64decode(upload.content_base64, validate=True)
        except ValueError:
            raise LayerError("INVALID_ASSET", "asset must use valid base64") from None
        if len(content) > self.max_bytes or len(content) != asset.byte_length:
            raise LayerError("INVALID_ASSET", "asset byte length exceeds its declared contract")
        digest = hashlib.sha256(content).hexdigest()
        if digest != asset.content_digest:
            raise LayerError("INVALID_ASSET", "asset checksum does not match its declaration")
        descriptor, temporary = tempfile.mkstemp(prefix=".asset-", dir=self.root)
        try:
            with os.fdopen(descriptor, "wb") as output:
                output.write(content)
                output.flush()
                os.fsync(output.fileno())
            try:
                os.link(temporary, self.root / digest)
            except FileExistsError:
                if (self.root / digest).read_bytes() != content:
                    raise LayerError(
                        "INVALID_ASSET", "existing asset integrity check failed"
                    ) from None
            directory = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            os.unlink(temporary)
        return LayerAssetReceipt(
            asset_id=asset_id,
            content_digest=digest,
            byte_length=len(content),
            record_revision=row.revision_id,
        )

    def read(
        self,
        principal,
        collection_id,
        layer_id,
        record_id,
        asset_id,
        *,
        record_revision=None,
        layer_version=None,
    ):
        row, asset = self._admit(
            principal,
            collection_id,
            layer_id,
            record_id,
            asset_id,
            record_revision=record_revision,
            layer_version=layer_version,
        )
        path = self.root / asset.content_digest
        if path.is_symlink():
            raise LayerError("INVALID_ASSET", "asset integrity check failed")
        try:
            with path.open("rb") as source:
                content = source.read(self.max_bytes + 1)
        except FileNotFoundError:
            raise LayerError("NOT_FOUND", "asset content has not been imported") from None
        if (
            len(content) != asset.byte_length
            or len(content) > self.max_bytes
            or (hashlib.sha256(content).hexdigest() != asset.content_digest)
        ):
            raise LayerError("INVALID_ASSET", "asset integrity check failed")
        return row, asset, content

    def window(self, principal, collection_id, layer_id, record_id, asset_id, request):
        import numpy as np
        import rasterio
        from rasterio.io import MemoryFile
        from rasterio.windows import Window

        layer = self.layers.descriptor(principal, collection_id, layer_id)
        self.layers.authorize(principal, layer, "raster_window")
        self.layers.adapter(layer, "raster_window")
        row, asset, content = self.read(
            principal,
            collection_id,
            layer_id,
            record_id,
            asset_id,
            record_revision=request.record_revision,
            layer_version=request.layer_version,
        )
        if asset.media_type not in {"image/tiff", "image/geotiff"}:
            raise LayerError("DISABLED_CAPABILITY", "native windows require a supported TIFF asset")
        try:
            with (
                rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_PAM_ENABLED=False),
                MemoryFile(content) as file,
                file.open(driver="GTiff") as source,
            ):
                if (
                    source.driver != "GTiff"
                    or max(request.bands) > source.count
                    or (
                        request.column + request.width > source.width
                        or request.row + request.height > source.height
                    )
                ):
                    raise LayerError("INVALID_WINDOW", "window is outside the native raster grid")
                window = Window(request.column, request.row, request.width, request.height)
                block_bytes = max(h * w for h, w in source.block_shapes) * source.count * 16
                if block_bytes > 64 * 1024 * 1024:
                    raise LayerError(
                        "BUDGET_EXHAUSTED", "native raster blocks exceed the decode budget"
                    )
                data = source.read(request.bands, window=window, masked=True)
                valid = ~np.ma.getmaskarray(data) & np.isfinite(data.data)
                values = data.data.astype(object)
                values[~valid] = None
                return LayerRasterResult(
                    record_revision=row.revision_id,
                    asset_id=asset_id,
                    content_digest=asset.content_digest,
                    width=request.width,
                    height=request.height,
                    bands=request.bands,
                    dtype=str(data.dtype),
                    crs=source.crs.to_string() if source.crs else None,
                    transform=list(source.window_transform(window))[:6],
                    values=values.tolist(),
                )
        except LayerError:
            raise
        except Exception:
            raise LayerError(
                "INVALID_ASSET", "asset is not a supported bounded native raster"
            ) from None

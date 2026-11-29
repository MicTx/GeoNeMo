# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Catalog bytes and complete SAFE products through existing Services resolvers."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace

from geonemo.core.parts import runtime_parts

from ..collection_metadata import MEDIA_ASSETS_FIELD
from ..manifest_media import (
    ManifestMediaError,
    _selected_asset,
    _validated_manifest,
    resolve_manifest_asset,
)
from ..media_inputs import UnsafeMediaInputError, image_bytes
from .contracts import RetrievalError, canonical
from .sources import CatalogSources

SAFE_MEDIA_TYPE = "application/vnd.sentinel-2.safe"


def _receipt(product):
    # Hash the scientific inventory, including member paths, without returning
    # private locators. Physical relocation does not change scientific identity.
    assets = [
        {
            key: getattr(asset, key)
            for key in (
                "id",
                "relative_path",
                "semantic_role",
                "media_type",
                "byte_size",
                "sha256",
                "polarization",
                "spectral_band",
                "resolution_m",
            )
        }
        for asset in product.assets
    ]
    for asset in assets:
        asset["semantic_role"] = asset["semantic_role"] or "support"
    name = getattr(product, "canonical_safe_name", None) or getattr(
        product, "canonical_product_name", None
    )
    inventory = canonical(
        {
            "product": name,
            "product_type": product.product_type,
            "inventory_sha256": product.inventory_sha256,
            "tree_sha256": product.tree_sha256,
            "assets": sorted(assets, key=lambda asset: asset["id"]),
        }
    )
    return canonical({"safe_inventory": hashlib.sha256(inventory.encode()).hexdigest()}).encode()


def _product_resolver(runtime):
    parts = runtime_parts(runtime)
    return parts.product_resolvers[0](runtime) if parts.product_resolvers else None


class CatalogProducts(CatalogSources):
    """One catalog authority for ordinary media and bounded Sentinel-2 SAFE inputs.

    SAFE input bytes are a checksum-bound inventory receipt. Preparation resolves
    and verifies the actual members privately; it never accepts paths from callers.
    The product byte bound includes every member verified by the existing resolver,
    separately from the pipeline's receipt and prepared-tensor byte bounds.
    """

    def __init__(
        self, runtime, *, allowed, read_content=None, max_product_bytes=8 * 1024**3, scopes=()
    ):
        if not 0 < max_product_bytes <= 32 * 1024**3:
            raise ValueError("invalid SAFE product byte budget")
        self.runtime = runtime
        super().__init__(
            runtime.catalog_for_collection,
            allowed=allowed,
            read_content=read_content or self._read_media,
            scopes=scopes,
        )
        # The registered product resolver (the Sentinel pack's), if any.
        self.resolver = _product_resolver(runtime)
        self.max_product_bytes = max_product_bytes

    def _read_media(self, collection, record, *, max_bytes):
        if not self.runtime.settings.media_gateway_enabled:
            raise RetrievalError("DISABLED_CAPABILITY", "catalog media is disabled")
        try:
            if record.payload.get(MEDIA_ASSETS_FIELD) is None:
                content, _media_type = image_bytes(
                    record.payload.get("source_uri") or record.payload.get("source_locator") or "",
                    self.runtime.settings,
                    max_bytes=max_bytes,
                )
                if len(content) > max_bytes:
                    raise RetrievalError("BUDGET_EXHAUSTED", "catalog content exceeds byte budget")
                return content
            resolved = resolve_manifest_asset(
                record.payload.get(MEDIA_ASSETS_FIELD),
                self.runtime.settings,
                operation="embedding",
            )
            if resolved.asset.byte_size > max_bytes:
                raise RetrievalError("BUDGET_EXHAUSTED", "catalog content exceeds byte budget")
            with resolved.path.open("rb") as stream:
                return stream.read(max_bytes + 1)
        except UnsafeMediaInputError as exc:
            if exc.category == "budget_exhausted":
                raise RetrievalError(
                    "BUDGET_EXHAUSTED", "catalog content exceeds byte budget"
                ) from None
            raise RetrievalError("SOURCE_UNAVAILABLE", "catalog media is unavailable") from None
        except (ManifestMediaError, OSError):
            raise RetrievalError("SOURCE_UNAVAILABLE", "catalog media is unavailable") from None

    def _product(self, record):
        raw = record.payload.get(MEDIA_ASSETS_FIELD)
        if raw is None:
            return None
        try:
            product = _validated_manifest(raw)
        except ManifestMediaError:
            raise RetrievalError("UNVERIFIED_SOURCE", "catalog manifest is invalid") from None
        if product.completeness != "complete-safe":
            return None
        if "MSIL2A" not in (product.canonical_safe_name or "").upper():
            raise RetrievalError("INCOMPATIBLE_RECIPE", "SAFE retrieval requires Sentinel-2 L2A")
        if (
            len(product.assets) > 512
            or sum(a.byte_size for a in product.assets) > self.max_product_bytes
        ):
            raise RetrievalError("BUDGET_EXHAUSTED", "SAFE inventory exceeds product budget")
        return product

    def _revision(self, collection, record):
        product = self._product(record)
        if product is None:
            raw = record.payload.get(MEDIA_ASSETS_FIELD)
            if raw is None:
                return super()._revision(collection, record)
            try:
                asset = _selected_asset(
                    _validated_manifest(raw), asset_id=None, operation="embedding"
                )
            except ManifestMediaError:
                raise RetrievalError(
                    "UNVERIFIED_SOURCE", "catalog media selection is invalid"
                ) from None
            row = replace(
                record,
                payload=record.payload
                | {
                    "source_checksum": asset.sha256,
                    "media_type": asset.media_type,
                },
            )
            source = super()._revision(collection, row)
            return replace(
                source,
                metadata_json=canonical(json.loads(source.metadata_json) | {"asset_id": asset.id}),
            )
        receipt = _receipt(product)
        # Reuse the catalog's public metadata allowlist and collection identity.
        row = replace(
            record,
            payload=record.payload
            | {
                "source_checksum": hashlib.sha256(receipt).hexdigest(),
                "media_type": SAFE_MEDIA_TYPE,
            },
        )
        return super()._revision(collection, row)

    def read(self, source, *, max_bytes):
        if source.media_type != SAFE_MEDIA_TYPE:
            return super().read(source, max_bytes=max_bytes)
        collection, record_id = self._key(source.source_id)
        record = self._record(collection, record_id)
        if self._revision(collection, record) != source:
            raise RetrievalError("STALE_SOURCE", "catalog SAFE revision differs")
        product = self._product(record)
        if product is None:
            raise RetrievalError("UNVERIFIED_SOURCE", "complete SAFE inventory is required")
        content = _receipt(product)
        if len(content) > max_bytes:
            raise RetrievalError("BUDGET_EXHAUSTED", "SAFE receipt exceeds byte budget")
        return content

    def resolve_safe(self, source, content):
        if source.authority != "catalog" or source.media_type != SAFE_MEDIA_TYPE:
            raise RetrievalError("INCOMPATIBLE_RECIPE", "Clay requires a catalog SAFE source")
        if content != self.read(source, max_bytes=4096):
            raise RetrievalError("UNVERIFIED_SOURCE", "SAFE inventory receipt differs")
        collection, record_id = self._key(source.source_id)
        if self.resolver is None:
            raise RetrievalError("DISABLED_CAPABILITY", "SAFE products are unavailable")
        product = self.resolver.resolve(collection, record_id)
        if _receipt(product) != content or self.read(source, max_bytes=4096) != content:
            raise RetrievalError("STALE_SOURCE", "SAFE inventory changed during resolution")
        return product

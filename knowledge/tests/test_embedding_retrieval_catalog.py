# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real catalog manifest resolution gates SAFE preparation before model invocation."""

import hashlib
from importlib.metadata import entry_points
from types import SimpleNamespace

import pytest

from geonemo.client.catalog import CatalogMediaAssetDraft, CatalogMediaManifestDraft
from geonemo.core.parts import PartRegistry
from geonemo.knowledge.collection_metadata import MEDIA_ASSETS_FIELD
from geonemo.knowledge.embedding_retrieval.catalog import SAFE_MEDIA_TYPE, CatalogProducts
from geonemo.knowledge.embedding_retrieval.contracts import RetrievalError
from geonemo.knowledge.spatial_catalog.types import SearchHit


@pytest.fixture
def catalog_product(tmp_path):
    if not entry_points(group="geonemo.client.complete_products", name="complete-safe"):
        # A complete SAFE manifest needs the Sentinel client's checks (#99, section 2.7).
        pytest.skip("needs the Sentinel client's complete-safe checks")
    product = tmp_path / "private-root" / "S2A_MSIL2A_TEST.SAFE"
    product.mkdir(parents=True)
    content = b"offline verified member"
    path = product / "B02.jp2"
    path.write_bytes(content)
    assets = []
    members = [
        (f"{band}.jp2", "measurement", band, 10 if band in {"B02", "B03", "B04", "B08"} else 20)
        for band in ("B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12")
    ]
    members += [("SCL.jp2", "classification", "SCL", 20)]
    members += [
        (name, "metadata", None, None)
        for name in ("manifest.safe", "MTD_MSIL2A.xml", "GRANULE/MTD_TL.xml")
    ]
    for i, (name, role, band, resolution) in enumerate(members):
        member = product / name
        member.parent.mkdir(parents=True, exist_ok=True)
        member.write_bytes(content)
        assets.append(
            CatalogMediaAssetDraft(
                id=f"a{i}",
                label=name,
                roles=("inspection", "download"),
                relative_path=name,
                media_type="application/octet-stream",
                byte_size=len(content),
                sha256=hashlib.sha256(content).hexdigest(),
                semantic_role=role,
                spectral_band=band,
                resolution_m=resolution,
            )
        )
    manifest = CatalogMediaManifestDraft(
        contract_version="2.1",
        product_root=str(product.relative_to(tmp_path)),
        assets=tuple(assets),
        default_inspection_asset_id="a0",
        canonical_safe_name=product.name,
        product_type="S2MSI2A",
        completeness="complete-safe",
        inventory_sha256="1" * 64,
        tree_sha256="2" * 64,
        total_byte_size=len(content) * len(assets),
    )
    record = SearchHit("scene", 0, {MEDIA_ASSETS_FIELD: manifest.model_dump()})
    allowed = [True]
    runtime = SimpleNamespace(
        settings=SimpleNamespace(
            media_gateway_enabled=True,
            media_roots=[tmp_path],
            max_manifest_media_download_bytes=1024,
            max_manifest_media_source_bytes=1024,
            max_media_source_bytes=1024,
        ),
        catalog_for_collection=lambda _: SimpleNamespace(
            get_records=lambda ids: [record] if record.id in ids else []
        ),
    )
    adapter = CatalogProducts(
        runtime, allowed=lambda *_: allowed[0], read_content=lambda *a, **kw: path.read_bytes()
    )
    return adapter, record, path, allowed


def test_safe_resolution_is_unavailable_without_a_product_resolver_part(catalog_product):
    # The SAFE member resolver comes from a part (the Sentinel pack's); without one the
    # receipt still reads, but resolution is a disabled capability.
    adapter, record, path, allowed = catalog_product
    runtime = SimpleNamespace(**vars(adapter.runtime), parts=PartRegistry())
    products = CatalogProducts(
        runtime, allowed=lambda *_: allowed[0], read_content=lambda *a, **kw: path.read_bytes()
    )
    assert products.resolver is None
    source = products.source("imagery", record.id)
    receipt = products.read(source, max_bytes=4096)
    assert source.media_type == SAFE_MEDIA_TYPE
    with pytest.raises(RetrievalError, match="SAFE products are unavailable"):
        products.resolve_safe(source, receipt)


def test_safe_inventory_change_invalidates_revision_and_ordinary_media_still_works(catalog_product):
    adapter, record, path, _ = catalog_product
    source = adapter.source("imagery", record.id)
    receipt = adapter.read(source, max_bytes=4096)
    record.payload[MEDIA_ASSETS_FIELD]["assets"][0]["sha256"] = "3" * 64
    assert adapter.eligible([source], historical=False) == set()
    with pytest.raises(RetrievalError, match="revision differs"):
        adapter.resolve_safe(source, receipt)
    record.payload = {
        "source_checksum": hashlib.sha256(path.read_bytes()).hexdigest(),
        "media_type": "image/png",
    }
    ordinary = adapter.source("imagery", record.id)
    assert adapter.read(ordinary, max_bytes=1024) == path.read_bytes()

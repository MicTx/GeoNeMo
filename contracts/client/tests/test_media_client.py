# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib
from importlib.metadata import entry_points

import httpx
import pytest
from pydantic import ValidationError

from geonemo.client import (
    MEDIA_CONTRACT_VERSION,
    FakeGeoNeMoClient,
    FakeMediaClient,
    MediaClient,
    MediaContent,
    MediaHistogram,
    MediaInspection,
    MediaPixel,
    NotFoundError,
    ProductFile,
    ProductManifest,
    ProductManifestPage,
    ProtocolError,
)

# The complete-safe checks are the Sentinel client's (#99); without it, these tests skip
# (design section 2.7).
needs_safe_checks = pytest.mark.skipif(
    not entry_points(group="geonemo.client.complete_products", name="complete-safe"),
    reason="needs the Sentinel client's complete-safe checks",
)


def _inspection() -> dict:
    return {
        "contract_version": MEDIA_CONTRACT_VERSION,
        "collection": "imagery",
        "record_id": "scene-1",
        "format": "GTiff",
        "mode": "uint16",
        "width": 512,
        "height": 256,
        "bands": ["Red"],
        "band_count": 1,
        "band_names": ["Red"],
        "dtypes": ["uint16"],
        "nodata": 0,
        "crs": "EPSG:4326",
        "geo_bbox": [-10.0, 20.0, -9.0, 21.0],
        "byte_size": 2048,
        "tile_size": 256,
        "max_level": 1,
        "native_values": True,
    }


def _histogram() -> dict:
    return {
        "sampled": True,
        "sample_size": 2,
        "value_kind": "native",
        "bands": [
            {
                "band": 1,
                "min": 1.0,
                "max": 2.0,
                "mean": 1.5,
                "stddev": 0.5,
                "counts": [1, 1],
                "edges": [1.0, 1.5, 2.0],
            }
        ],
        "bins": 2,
        "channels": ["Band 1"],
        "channel_names": ["Red"],
        "values": [[1, 1]],
    }


def _product_file(path: str, content: bytes, *, asset_id: str) -> dict:
    return {
        "id": asset_id,
        "safe_relative_path": path,
        "role": "measurement",
        "media_type": "image/tiff",
        "byte_size": len(content),
        "sha256": hashlib.sha256(content).hexdigest(),
        "polarization": "VV",
    }


def _product_page(*, files: list[dict], next_cursor: str | None) -> dict:
    return {
        "contract_version": "2.1",
        "collection": "imagery",
        "record_id": "scene-1",
        "canonical_safe_name": "S1_TEST.SAFE",
        "product_type": "sentinel-1-iw-grd-cog-safe",
        "completeness": "complete-safe",
        "inventory_sha256": "a" * 64,
        "tree_sha256": "b" * 64,
        "total_byte_size": 6,
        "total_files": 2,
        "files": files,
        "next_cursor": next_cursor,
    }


@needs_safe_checks
def test_product_manifest_types_and_client_follow_deterministic_pages():
    first_file = _product_file("annotation/a.xml", b"abc", asset_id="annotation-a")
    first_file.update({"role": "annotation", "media_type": "application/xml"})
    second_file = _product_file("measurement/vv.tiff", b"def", asset_id="vv")
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        assert request.url.path.endswith("/product-manifest")
        cursor = request.url.params.get("cursor")
        return httpx.Response(
            200,
            json=_product_page(
                files=[first_file] if cursor is None else [second_file],
                next_cursor="page-2" if cursor is None else None,
            ),
            request=request,
        )

    client = MediaClient(
        "https://services.example.test",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    manifest = client.product_manifest("imagery", "scene-1", page_size=1)

    assert isinstance(manifest, ProductManifest)
    assert all(isinstance(item, ProductFile) for item in manifest.files)
    assert [item.id for item in manifest.files] == ["annotation-a", "vv"]
    assert len(seen) == 2
    assert dict(seen[0].url.params) == {"limit": "1"}
    assert dict(seen[1].url.params) == {"limit": "1", "cursor": "page-2"}

    compatible = _product_page(files=[first_file], next_cursor="next")
    compatible["contract_version"] = "2.8"
    compatible["future"] = True
    assert ProductManifestPage.model_validate(compatible).contract_version == "2.8"
    with pytest.raises(ValidationError, match="2.1 or newer"):
        ProductManifestPage.model_validate({**compatible, "contract_version": "2.0"})
    with pytest.raises(ValidationError, match="compatible 2.x"):
        ProductManifestPage.model_validate({**compatible, "contract_version": "3.0"})


def test_product_files_reject_unsafe_paths():
    item = _product_file("measurement/vv.tiff", b"abc", asset_id="vv")
    with pytest.raises(ValidationError, match="portable relative"):
        ProductFile.model_validate({**item, "safe_relative_path": "../vv.tiff"})
    with pytest.raises(ValidationError, match="portable relative"):
        ProductFile.model_validate({**item, "safe_relative_path": "measurement/vv\n.tiff"})
    with pytest.raises(ValidationError, match="portable relative"):
        ProductFile.model_validate({**item, "safe_relative_path": "measurement/vv-é.tiff"})


@needs_safe_checks
def test_product_manifest_rejects_unsafe_names_duplicates_and_inconsistent_pages():
    item = _product_file("measurement/vv.tiff", b"abc", asset_id="vv")
    with pytest.raises(ValidationError, match="portable name"):
        ProductManifestPage.model_validate(
            {**_product_page(files=[item], next_cursor=None), "canonical_safe_name": "S1\n.SAFE"}
        )
    with pytest.raises(ValidationError, match="duplicate file IDs"):
        ProductManifestPage.model_validate(
            _product_page(files=[item, {**item, "safe_relative_path": "other"}], next_cursor=None)
        )

    def handler(request: httpx.Request) -> httpx.Response:
        cursor = request.url.params.get("cursor")
        payload = _product_page(files=[item], next_cursor="next" if cursor is None else None)
        if cursor is not None:
            payload["inventory_sha256"] = "c" * 64
        return httpx.Response(200, json=payload, request=request)

    client = MediaClient(
        "https://services.example.test",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(ProtocolError, match="changed between pages"):
        client.product_manifest("imagery", "scene-1", page_size=1)

    def empty_handler(request: httpx.Request) -> httpx.Response:
        payload = _product_page(
            files=[item] if "cursor" not in request.url.params else [], next_cursor="next"
        )
        return httpx.Response(200, json=payload, request=request)

    stalled = MediaClient(
        "https://services.example.test",
        client=httpx.Client(transport=httpx.MockTransport(empty_handler)),
    )
    with pytest.raises(ProtocolError, match="made no progress"):
        stalled.product_manifest("imagery", "scene-1", page_size=1)


def test_download_to_streams_resumes_verifies_and_atomically_promotes(tmp_path):
    content = b"abcdefghij"
    digest = hashlib.sha256(content).hexdigest()
    inventory = "c" * 64
    target = tmp_path / "measurement" / "vv.tiff"
    target.parent.mkdir()
    partial = target.with_name("vv.tiff.part")
    partial.write_bytes(content[:4])
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        start, end = (
            int(value) for value in request.headers["Range"].removeprefix("bytes=").split("-")
        )
        return httpx.Response(
            206,
            content=content[start : end + 1],
            headers={
                "Content-Range": f"bytes {start}-{end}/10",
                "X-GeoNemo-Media-Asset": "vv",
                "X-GeoNemo-Asset-SHA256": digest,
                "X-GeoNemo-SAFE-Inventory-SHA256": inventory,
                "X-GeoNemo-SAFE-Relative-Path": "measurement/vv.tiff",
                "ETag": f'"{digest}"',
            },
            request=request,
        )

    client = MediaClient(
        "https://services.example.test",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    result = client.download_to(
        "imagery",
        "scene-1",
        target,
        asset="vv",
        expected_byte_size=len(content),
        expected_sha256=digest,
        expected_inventory_sha256=inventory,
        expected_safe_relative_path="measurement/vv.tiff",
        chunk_size=4096,
        range_size=3,
    )

    assert result.path == target
    assert result.resumed_from == 4
    assert target.read_bytes() == content
    assert not partial.exists()
    assert [request.headers["Range"] for request in seen] == ["bytes=4-6", "bytes=7-9"]
    assert all(dict(request.url.params) == {"asset": "vv"} for request in seen)


def test_download_to_keeps_destination_and_discards_failed_verification(tmp_path):
    expected = b"expected"
    target = tmp_path / "asset.bin"
    target.write_bytes(b"existing")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"corrupt!", request=request)

    client = MediaClient(
        "https://services.example.test",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(ProtocolError, match="size or SHA-256"):
        client.download_to(
            "imagery",
            "scene-1",
            target,
            asset="vv",
            expected_byte_size=len(expected),
            expected_sha256=hashlib.sha256(expected).hexdigest(),
            chunk_size=4096,
        )
    assert target.read_bytes() == b"existing"
    assert not target.with_name("asset.bin.part").exists()


def test_download_to_accepts_legacy_fresh_200_without_buffering(tmp_path):
    content = b"legacy-full-response"
    digest = hashlib.sha256(content).hexdigest()

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Range"] == f"bytes=0-{len(content) - 1}"
        return httpx.Response(200, content=content, request=request)

    client = MediaClient(
        "https://services.example.test",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    target = tmp_path / "legacy.bin"
    result = client.download_to(
        "imagery",
        "scene-1",
        target,
        asset="legacy",
        expected_byte_size=len(content),
        expected_sha256=digest,
        chunk_size=4096,
    )
    assert result.resumed_from == 0
    assert target.read_bytes() == content


def test_download_to_restarts_corrupt_full_length_partial(tmp_path):
    content = b"correct-body"
    digest = hashlib.sha256(content).hexdigest()
    target = tmp_path / "asset.bin"
    target.with_name("asset.bin.part").write_bytes(b"x" * len(content))

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Range"] == f"bytes=0-{len(content) - 1}"
        return httpx.Response(200, content=content, request=request)

    client = MediaClient(
        "https://services.example.test",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    result = client.download_to(
        "imagery",
        "scene-1",
        target,
        asset="vv",
        expected_byte_size=len(content),
        expected_sha256=digest,
        chunk_size=4096,
    )
    assert result.resumed_from == 0
    assert target.read_bytes() == content


def test_media_client_uses_catalog_owned_versioned_routes_and_typed_results():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        path = request.url.path
        if path.endswith("/inspect"):
            return httpx.Response(200, json=_inspection(), request=request)
        if path.endswith("/preview"):
            return httpx.Response(
                200,
                content=b"jpeg-preview",
                headers={
                    "Content-Type": "image/jpeg",
                    "X-GeoNemo-Media-Role": "source",
                    "X-GeoNemo-Media-Asset": "quicklook",
                },
                request=request,
            )
        if "/tiles/1/0/0" in path:
            return httpx.Response(
                200,
                content=b"png-tile",
                headers={"Content-Type": "image/png"},
                request=request,
            )
        if path.endswith("/pixel"):
            return httpx.Response(
                200,
                json={
                    "x": 2,
                    "y": 3,
                    "values": [7],
                    "value": [7],
                    "nodata": False,
                    "lonlat": [-9.5, 20.5],
                },
                request=request,
            )
        if path.endswith("/histogram"):
            return httpx.Response(200, json=_histogram(), request=request)
        if path.endswith("/download"):
            assert request.headers["Range"] == "bytes=0-3"
            return httpx.Response(
                206,
                content=b"TIFF",
                headers={
                    "Content-Type": "image/tiff",
                    "Content-Range": "bytes 0-3/2048",
                    "Content-Disposition": 'attachment; filename="scene-1.tif"',
                },
                request=request,
            )
        if path.endswith("/georeferenced-window"):
            return httpx.Response(
                200,
                content=b"geotiff-window",
                headers={
                    "Content-Type": "image/tiff",
                    "X-GeoNemo-Media-Role": "manifest",
                    "X-GeoNemo-Media-Asset": "vv",
                    "X-GeoNemo-Media-Georeferencing": "safe_annotation_gcps",
                },
                request=request,
            )
        raise AssertionError(path)

    client = MediaClient(
        "https://services.example.test",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    inspection = client.inspect("imagery", "scene-1")
    assert inspection.width == 512
    assert inspection.contract_version == MEDIA_CONTRACT_VERSION
    preview = client.preview("imagery", "scene-1", bands=(1,), max_width=512)
    assert preview.media_type == "image/jpeg"
    assert preview.media_role == "source"
    assert preview.asset_id == "quicklook"
    assert preview.sha256 == hashlib.sha256(b"jpeg-preview").hexdigest()
    assert client.tile("imagery", "scene-1", z=1, x=0, y=0).content == b"png-tile"
    assert client.pixel("imagery", "scene-1", x=2, y=3).values == (7,)
    assert client.histogram("imagery", "scene-1", bins=2).bands[0].mean == 1.5
    download = client.download("imagery", "scene-1", byte_range=(0, 3))
    assert download.filename == "scene-1.tif"
    assert download.content_range == "bytes 0-3/2048"
    window = client.georeferenced_window(
        "imagery",
        "scene-1",
        x=0,
        y=0,
        width=16,
        height=8,
        output_width=8,
        output_height=4,
        asset="vv",
    )
    assert window.media_type == "image/tiff"
    assert window.asset_id == "vv"
    assert window.georeferencing_method == "safe_annotation_gcps"

    assert all("scene-1" not in request.url.path for request in seen)
    assert all("b64.c2NlbmUtMQ" in request.url.path for request in seen)
    assert dict(seen[1].url.params) == {
        "max_width": "512",
        "max_height": "1024",
        "stretch": "percentile",
        "bands": "1",
    }
    assert dict(seen[-1].url.params) == {
        "x": "0",
        "y": "0",
        "width": "16",
        "height": "8",
        "output_width": "8",
        "output_height": "4",
        "asset": "vv",
    }


def test_media_inspection_accepts_compatible_minor_versions_only():
    compatible = {
        **_inspection(),
        "contract_version": "2.7",
        "future_field": True,
        "assets": [
            {
                "id": "vv",
                "label": "VV",
                "roles": ["inspection"],
                "media_type": "image/tiff",
                "byte_size": 1,
                "future_asset_field": True,
            }
        ],
        "georeferencing": {
            "status": "supported",
            "method": "affine_crs",
            "crs": "EPSG:4326",
            "future_georeferencing_field": True,
        },
    }
    parsed = MediaInspection.model_validate(compatible)
    assert parsed.contract_version == "2.7"
    assert parsed.assets[0].id == "vv"
    with pytest.raises(ValidationError, match="compatible 2.x"):
        MediaInspection.model_validate({**_inspection(), "contract_version": "3.0"})
    without_version = _inspection()
    without_version.pop("contract_version")
    with pytest.raises(ValidationError, match="contract_version"):
        MediaInspection.model_validate(without_version)

    assert MediaPixel.model_validate(
        {"x": 0, "y": 0, "values": [1], "value": [1], "nodata": False, "future": 1}
    ).values == (1,)
    assert (
        MediaHistogram.model_validate(
            {
                **_histogram(),
                "future": 1,
                "bands": [{**_histogram()["bands"][0], "future": 1}],
            }
        ).bins
        == 2
    )


def test_media_client_enforces_caller_byte_and_parameter_bounds():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=b"oversized",
            headers={"Content-Type": "image/jpeg"},
            request=request,
        )

    client = MediaClient(
        "https://services.example.test",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    with pytest.raises(ProtocolError, match="caller byte limit"):
        client.preview("imagery", "scene-1", max_bytes=4)
    with pytest.raises(ValueError, match="preview dimensions"):
        client.preview("imagery", "scene-1", max_width=10)
    with pytest.raises(ValueError, match="one to three"):
        client.preview("imagery", "scene-1", bands=(1, 2, 3, 4))
    with pytest.raises(ValueError, match="exceeds max_bytes"):
        client.download("imagery", "scene-1", byte_range=(0, 10), max_bytes=4)
    with pytest.raises(ValueError, match="safe characters"):
        client.inspect("imagery", "scene-1", asset="../unsafe")
    with pytest.raises(ValueError, match="safe characters"):
        client.inspect("imagery", "scene-1", asset="é")
    with pytest.raises(ValueError, match="between 1 and 4096"):
        client.georeferenced_window("imagery", "scene-1", x=0, y=0, width=4097, height=1)
    with pytest.raises(ValueError, match="4000000"):
        client.georeferenced_window(
            "imagery",
            "scene-1",
            x=0,
            y=0,
            width=1,
            height=1,
            output_width=4096,
            output_height=4096,
        )


def test_media_client_propagates_asset_selection():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        path = request.url.path
        if path.endswith("/inspect"):
            payload = _inspection()
            payload.update(
                {
                    "selected_asset_id": "vv",
                    "preview_asset_id": "quicklook",
                    "default_inspection_asset_id": "vv",
                    "assets": [
                        {
                            "id": "vv",
                            "label": "VV polarization",
                            "roles": ["inspection"],
                            "media_type": "image/tiff",
                            "byte_size": 2048,
                            "polarization": "VV",
                        }
                    ],
                }
            )
            return httpx.Response(200, json=payload, request=request)
        if path.endswith("/pixel"):
            return httpx.Response(
                200,
                json={
                    "x": 1,
                    "y": 2,
                    "values": [7],
                    "value": [7],
                    "nodata": False,
                },
                request=request,
            )
        if path.endswith("/histogram"):
            return httpx.Response(200, json=_histogram(), request=request)
        return httpx.Response(
            200,
            content=b"asset",
            headers={"X-GeoNemo-Media-Asset": "vv"},
            request=request,
        )

    client = MediaClient(
        "https://services.example.test",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    inspected = client.inspect("imagery", "scene-1", asset="vv")
    assert inspected.selected_asset_id == "vv"
    assert inspected.assets[0].polarization == "VV"
    assert client.preview("imagery", "scene-1", asset="vv").asset_id == "vv"
    assert client.tile("imagery", "scene-1", z=1, x=0, y=0, asset="vv").asset_id == "vv"
    assert client.pixel("imagery", "scene-1", x=1, y=2, asset="vv").value == (7,)
    assert client.histogram("imagery", "scene-1", bins=2, asset="vv").bins == 2
    assert client.download("imagery", "scene-1", asset="vv").asset_id == "vv"
    assert (
        client.georeferenced_window(
            "imagery", "scene-1", x=0, y=0, width=1, height=1, asset="vv"
        ).asset_id
        == "vv"
    )
    assert len(seen) == 7
    assert all(dict(request.url.params)["asset"] == "vv" for request in seen)


def test_fake_aggregate_exposes_media_with_bounded_preview_and_native_results():
    preview_bytes = b"preview"
    preview = MediaContent(
        content=preview_bytes,
        media_type="image/jpeg",
        sha256=hashlib.sha256(preview_bytes).hexdigest(),
        byte_size=len(preview_bytes),
        media_role="source",
    )
    media = FakeMediaClient()
    media.add_record(
        MediaInspection.model_validate(_inspection()),
        preview=preview,
        histogram=MediaHistogram.model_validate(_histogram()),
    )
    media.add_pixel(
        "imagery",
        "scene-1",
        MediaPixel(x=1, y=2, values=(9,), value=(9,), nodata=False),
    )
    window_bytes = b"fake-geotiff"
    media.add_georeferenced_window(
        "imagery",
        "scene-1",
        x=0,
        y=0,
        width=8,
        height=8,
        content=MediaContent(
            content=window_bytes,
            media_type="image/tiff",
            sha256=hashlib.sha256(window_bytes).hexdigest(),
            byte_size=len(window_bytes),
            georeferencing_method="affine_crs",
        ),
    )

    services = FakeGeoNeMoClient(media=media)
    assert services.media.inspect("imagery", "scene-1").record_id == "scene-1"
    assert services.media.preview("imagery", "scene-1").content == preview_bytes
    assert services.media.pixel("imagery", "scene-1", x=1, y=2).value == (9,)
    assert (
        services.media.georeferenced_window(
            "imagery", "scene-1", x=0, y=0, width=8, height=8
        ).content
        == window_bytes
    )
    assert "media" in {capability.name for capability in services.discover().capabilities}


@needs_safe_checks
def test_fake_media_client_supports_product_manifests_and_atomic_download(tmp_path):
    body = b"fake-product"
    item = ProductFile.model_validate(_product_file("measurement/vv.tiff", body, asset_id="vv"))
    manifest = ProductManifest.model_validate(
        _product_page(files=[item.model_dump(mode="json")], next_cursor=None)
        | {"total_files": 1, "total_byte_size": len(body)}
    )
    media = FakeMediaClient()
    media.add_product_manifest(manifest, files={"vv": body})

    page = media.product_manifest_page("imagery", "scene-1", limit=1)
    assert page.files == (item,)
    assert media.product_manifest("imagery", "scene-1") == manifest
    target = tmp_path / "vv.tiff"
    target.with_name("vv.tiff.part").write_bytes(body[:4])
    result = media.download_to(
        "imagery",
        "scene-1",
        target,
        asset="vv",
        expected_byte_size=len(body),
        expected_sha256=item.sha256,
        expected_inventory_sha256=manifest.inventory_sha256,
        expected_safe_relative_path=item.safe_relative_path,
    )
    assert result.resumed_from == 4
    assert target.read_bytes() == body


def test_fake_media_client_selects_explicit_assets_for_all_six_operations():
    def content(value: bytes) -> MediaContent:
        return MediaContent(
            content=value,
            media_type="application/octet-stream",
            sha256=hashlib.sha256(value).hexdigest(),
            byte_size=len(value),
        )

    media = FakeMediaClient()
    vv_inspection = MediaInspection.model_validate(_inspection())
    media.add_record(
        vv_inspection,
        preview=content(b"vv-preview"),
        download=content(b"vv-download"),
        histogram=MediaHistogram.model_validate(_histogram()),
        asset="vv",
    )
    media.add_tile("imagery", "scene-1", z=1, x=0, y=0, content=content(b"vv-tile"), asset="vv")
    media.add_pixel(
        "imagery",
        "scene-1",
        MediaPixel(x=1, y=2, values=(9,), value=(9,), nodata=False),
        asset="vv",
    )
    media.add_georeferenced_window(
        "imagery",
        "scene-1",
        x=0,
        y=0,
        width=8,
        height=8,
        output_width=4,
        output_height=4,
        bands=(1,),
        content=content(b"vv-window").model_copy(
            update={"georeferencing_method": "safe_annotation_gcps"}
        ),
        asset="vv",
    )

    assert media.inspect("imagery", "scene-1", asset="vv").selected_asset_id == "vv"
    assert media.preview("imagery", "scene-1", asset="vv").asset_id == "vv"
    assert media.tile("imagery", "scene-1", z=1, x=0, y=0, asset="vv").asset_id == "vv"
    assert media.pixel("imagery", "scene-1", x=1, y=2, asset="vv").value == (9,)
    assert media.histogram("imagery", "scene-1", bins=2, asset="vv").bins == 2
    ranged = media.download("imagery", "scene-1", byte_range=(0, 1), asset="vv")
    assert ranged.content == b"vv"
    assert ranged.asset_id == "vv"
    assert (
        media.georeferenced_window(
            "imagery",
            "scene-1",
            x=0,
            y=0,
            width=8,
            height=8,
            output_width=4,
            output_height=4,
            bands=(1,),
            asset="vv",
        ).asset_id
        == "vv"
    )

    with pytest.raises(NotFoundError, match="unavailable"):
        media.georeferenced_window(
            "imagery",
            "scene-1",
            x=0,
            y=0,
            width=8,
            height=8,
            output_width=8,
            output_height=8,
            bands=(1,),
            asset="vv",
        )

    with pytest.raises(NotFoundError, match="unavailable"):
        media.preview("imagery", "scene-1", asset="vh")

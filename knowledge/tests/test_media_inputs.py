# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Manifest-backed embedding input and shared media-resolution tests."""

from __future__ import annotations

import base64
import hashlib
from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from geonemo.client.catalog import CatalogMediaAssetDraft, CatalogMediaManifestDraft
from geonemo.core.config import Settings
from geonemo.knowledge.manifest_media import ManifestMediaError, resolve_manifest_asset
from geonemo.knowledge.media_inputs import (
    DISPLAY_RECIPE,
    UnsafeMediaInputError,
    manifest_image_data_url,
)

rasterio = pytest.importorskip("rasterio")


def _settings(media_root, **overrides) -> Settings:
    values = {
        "media_roots": [media_root],
        "max_manifest_media_source_bytes": 2 * 1024**3,
        "max_manifest_media_pixels": 1_000_000_000,
        "max_media_source_bytes": 100 * 1024**2,
        "max_media_pixels": 100_000_000,
        "max_ingest_media_bytes": 20 * 1024**2,
        "max_media_response_bytes": 20 * 1024**2,
        **overrides,
    }
    return Settings(_env_file=None, **values)


def _asset(
    *,
    asset_id: str,
    relative_path: str,
    byte_size: int,
    roles: tuple[str, ...],
    media_type: str,
) -> CatalogMediaAssetDraft:
    return CatalogMediaAssetDraft(
        id=asset_id,
        label=asset_id,
        roles=roles,
        relative_path=relative_path,
        media_type=media_type,
        byte_size=byte_size,
    )


def _decoded_image(data_url: str) -> Image.Image:
    prefix, encoded = data_url.split(",", 1)
    assert prefix == "data:image/jpeg;base64"
    image = Image.open(BytesIO(base64.b64decode(encoded)))
    image.load()
    return image


def _tree_state(root) -> list[tuple[str, int, int]]:
    return sorted(
        (path.relative_to(root).as_posix(), path.lstat().st_size, path.lstat().st_mtime_ns)
        for path in root.rglob("*")
    )


def test_manifest_embedding_prefers_native_s1_and_is_deterministic(tmp_path) -> None:
    product = tmp_path / "sentinel" / "s1.SAFE"
    measurement = product / "measurement"
    preview_dir = product / "preview"
    measurement.mkdir(parents=True)
    preview_dir.mkdir()
    preview = preview_dir / "quicklook.jpg"
    Image.new("RGB", (32, 16), (250, 0, 0)).save(preview)
    native = measurement / "scene-vv.tiff"
    horizontal = np.arange(2048, dtype=np.uint16)[None, :]
    values = np.repeat(horizontal, 1024, axis=0)
    with rasterio.open(
        native,
        "w",
        driver="GTiff",
        width=2048,
        height=1024,
        count=1,
        dtype="uint16",
    ) as dataset:
        dataset.write(values, 1)
    manifest = CatalogMediaManifestDraft(
        contract_version="2.0",
        product_root="sentinel/s1.SAFE",
        assets=(
            _asset(
                asset_id="quicklook",
                relative_path="preview/quicklook.jpg",
                byte_size=preview.stat().st_size,
                roles=("preview",),
                media_type="image/jpeg",
            ),
            _asset(
                asset_id="vv",
                relative_path="measurement/scene-vv.tiff",
                byte_size=native.stat().st_size,
                roles=("inspection",),
                media_type="image/tiff",
            ),
        ),
        preview_asset_id="quicklook",
        default_inspection_asset_id="vv",
    )
    before = _tree_state(tmp_path)

    first = manifest_image_data_url(manifest, _settings(tmp_path))
    second = manifest_image_data_url(manifest, _settings(tmp_path))

    assert first == second
    data_url, selected_asset_id, recipe = first
    assert selected_asset_id == "vv"
    assert recipe == DISPLAY_RECIPE == "sentinel-display-v1"
    with _decoded_image(data_url) as image:
        assert image.format == "JPEG"
        assert image.mode == "RGB"
        assert image.size == (1024, 512)
        red, green, blue = image.getpixel((512, 256))
        assert max(red, green, blue) - min(red, green, blue) <= 2
    assert _tree_state(tmp_path) == before


def test_manifest_embedding_supports_s2_jp2_and_preview_only_fallback(tmp_path) -> None:
    s2_product = tmp_path / "sentinel" / "s2.SAFE"
    s2_product.mkdir(parents=True)
    jp2 = s2_product / "TCI_20m.jp2"
    values = np.arange(128 * 64, dtype=np.uint16).reshape((64, 128))
    try:
        with rasterio.open(
            jp2,
            "w",
            driver="JP2OpenJPEG",
            width=128,
            height=64,
            count=3,
            dtype="uint16",
        ) as dataset:
            dataset.write(np.stack((values, values + 100, values + 200)))
    except Exception as exc:  # pragma: no cover - depends on the GDAL build
        pytest.skip(f"JP2OpenJPEG writer is unavailable: {exc}")
    s2_manifest = CatalogMediaManifestDraft(
        contract_version="2.0",
        product_root="sentinel/s2.SAFE",
        assets=(
            _asset(
                asset_id="tci-20m",
                relative_path="TCI_20m.jp2",
                byte_size=jp2.stat().st_size,
                roles=("inspection",),
                media_type="image/jp2",
            ),
        ),
        default_inspection_asset_id="tci-20m",
    )

    data_url, selected_asset_id, _recipe = manifest_image_data_url(s2_manifest, _settings(tmp_path))
    assert selected_asset_id == "tci-20m"
    with _decoded_image(data_url) as image:
        assert image.size == (128, 64)
        assert image.mode == "RGB"

    preview_product = tmp_path / "sentinel" / "preview-only.SAFE"
    preview_product.mkdir()
    preview = preview_product / "quicklook.png"
    Image.new("RGB", (40, 20), (10, 20, 30)).save(preview)
    preview_manifest = CatalogMediaManifestDraft(
        contract_version="2.0",
        product_root="sentinel/preview-only.SAFE",
        assets=(
            _asset(
                asset_id="quicklook",
                relative_path="quicklook.png",
                byte_size=preview.stat().st_size,
                roles=("preview",),
                media_type="image/png",
            ),
        ),
        preview_asset_id="quicklook",
    )

    fallback_url, fallback_id, fallback_recipe = manifest_image_data_url(
        preview_manifest, _settings(tmp_path)
    )
    assert fallback_id == "quicklook"
    assert fallback_recipe == DISPLAY_RECIPE
    with _decoded_image(fallback_url) as image:
        assert image.size == (40, 20)


def test_manifest_embedding_does_not_fallback_from_invalid_native_asset(tmp_path) -> None:
    product = tmp_path / "sentinel" / "missing-native.SAFE"
    product.mkdir(parents=True)
    preview = product / "quicklook.jpg"
    Image.new("RGB", (20, 10), (1, 2, 3)).save(preview)
    manifest = CatalogMediaManifestDraft(
        contract_version="2.0",
        product_root="sentinel/missing-native.SAFE",
        assets=(
            _asset(
                asset_id="quicklook",
                relative_path="quicklook.jpg",
                byte_size=preview.stat().st_size,
                roles=("preview",),
                media_type="image/jpeg",
            ),
            _asset(
                asset_id="vv",
                relative_path="missing-vv.tiff",
                byte_size=100,
                roles=("inspection",),
                media_type="image/tiff",
            ),
        ),
        preview_asset_id="quicklook",
        default_inspection_asset_id="vv",
    )

    with pytest.raises(UnsafeMediaInputError) as failure:
        manifest_image_data_url(manifest, _settings(tmp_path))
    assert failure.value.category == "manifest_resolution"
    assert str(failure.value) == "manifest media could not be resolved"
    assert "missing-vv" not in str(failure.value)


def test_manifest_embedding_enforces_source_pixel_and_generated_byte_limits(tmp_path) -> None:
    product = tmp_path / "sentinel" / "bounded.SAFE"
    product.mkdir(parents=True)
    native = product / "scene.tiff"
    with rasterio.open(
        native,
        "w",
        driver="GTiff",
        width=32,
        height=16,
        count=1,
        dtype="uint16",
    ) as dataset:
        dataset.write(np.arange(32 * 16, dtype=np.uint16).reshape((16, 32)), 1)
    manifest = CatalogMediaManifestDraft(
        contract_version="2.0",
        product_root="sentinel/bounded.SAFE",
        assets=(
            _asset(
                asset_id="vv",
                relative_path="scene.tiff",
                byte_size=native.stat().st_size,
                roles=("inspection",),
                media_type="image/tiff",
            ),
        ),
        default_inspection_asset_id="vv",
    )

    with pytest.raises(UnsafeMediaInputError) as source_failure:
        manifest_image_data_url(
            manifest,
            _settings(tmp_path, max_manifest_media_source_bytes=1),
        )
    assert source_failure.value.category == "manifest_resolution"

    with pytest.raises(UnsafeMediaInputError) as pixel_failure:
        manifest_image_data_url(
            manifest,
            _settings(tmp_path, max_manifest_media_pixels=1),
        )
    assert pixel_failure.value.category == "raster_rendering"
    assert "pixel limit" in str(pixel_failure.value)

    with pytest.raises(UnsafeMediaInputError) as output_failure:
        manifest_image_data_url(
            manifest,
            _settings(tmp_path, max_ingest_media_bytes=1),
        )
    assert output_failure.value.category == "raster_rendering"
    assert "byte limit" in str(output_failure.value)


def test_shared_manifest_resolver_preserves_ambiguous_and_symlink_failures(tmp_path) -> None:
    product = tmp_path / "sentinel" / "resolver.SAFE"
    product.mkdir(parents=True)
    native = product / "scene.tiff"
    Image.new("L", (8, 8), 12).save(native)
    manifest = CatalogMediaManifestDraft(
        contract_version="2.0",
        product_root="sentinel/resolver.SAFE",
        assets=(
            _asset(
                asset_id="vv",
                relative_path="scene.tiff",
                byte_size=native.stat().st_size,
                roles=("inspection",),
                media_type="image/tiff",
            ),
        ),
        default_inspection_asset_id="vv",
    )
    legacy = resolve_manifest_asset(
        manifest.model_dump(mode="json", exclude={"contract_version"}),
        _settings(tmp_path),
    )
    assert legacy.manifest.contract_version == "2.0"

    (product / "annotation").write_text("not a directory", encoding="utf-8")
    annotated_asset = CatalogMediaAssetDraft.model_validate(
        {
            **manifest.assets[0].model_dump(mode="json"),
            "georeferencing_required": True,
            "georeferencing_annotation_path": "annotation/scene.xml",
        }
    )
    malformed_annotation_manifest = manifest.model_copy(update={"assets": (annotated_asset,)})
    with pytest.raises(ManifestMediaError) as annotation_failure:
        resolve_manifest_asset(malformed_annotation_manifest, _settings(tmp_path))
    assert (annotation_failure.value.status_code, annotation_failure.value.detail) == (
        409,
        "record media annotation is unavailable",
    )

    ambiguous = _settings(tmp_path)
    ambiguous.media_roots = [tmp_path, tmp_path]
    with pytest.raises(ManifestMediaError) as ambiguous_failure:
        resolve_manifest_asset(manifest, ambiguous)
    assert (ambiguous_failure.value.status_code, ambiguous_failure.value.detail) == (
        409,
        "record media asset resolution is ambiguous",
    )

    linked = product / "linked.tiff"
    linked.symlink_to(native)
    linked_manifest = manifest.model_copy(
        update={"assets": (manifest.assets[0].model_copy(update={"relative_path": "linked.tiff"}),)}
    )
    with pytest.raises(ManifestMediaError) as symlink_failure:
        resolve_manifest_asset(linked_manifest, _settings(tmp_path))
    assert (symlink_failure.value.status_code, symlink_failure.value.detail) == (
        403,
        "record media contains a symbolic link",
    )


def test_download_role_and_checksum_are_enforced_for_v21(tmp_path) -> None:
    product = tmp_path / "sentinel" / "download.SAFE"
    product.mkdir(parents=True)
    path = product / "scene.tiff"
    path.write_bytes(b"original")
    asset = _asset(
        asset_id="vv",
        relative_path="scene.tiff",
        byte_size=path.stat().st_size,
        roles=("inspection",),
        media_type="image/tiff",
    )
    legacy = CatalogMediaManifestDraft(
        contract_version="2.0",
        product_root="sentinel/download.SAFE",
        assets=(asset,),
        default_inspection_asset_id="vv",
    )
    assert (
        resolve_manifest_asset(
            legacy, _settings(tmp_path), asset_id="vv", operation="download"
        ).path
        == path
    )

    missing_role = legacy.model_copy(update={"contract_version": "2.1"})
    with pytest.raises(ManifestMediaError, match="unavailable"):
        resolve_manifest_asset(
            missing_role,
            _settings(tmp_path),
            asset_id="vv",
            operation="download",
        )

    checksummed = asset.model_copy(
        update={
            "roles": ("inspection", "download"),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    )
    v21 = legacy.model_copy(update={"contract_version": "2.1", "assets": (checksummed,)})
    assert (
        resolve_manifest_asset(v21, _settings(tmp_path), asset_id="vv", operation="download").path
        == path
    )
    path.write_bytes(b"mutation")
    with pytest.raises(ManifestMediaError, match="checksum has changed"):
        resolve_manifest_asset(
            v21,
            _settings(tmp_path),
            asset_id="vv",
            operation="download",
        )

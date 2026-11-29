# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the Sentinel pack registers with core (moved from core/tests/test_parts.py)."""

from __future__ import annotations

import pytest

from geonemo.core import parts


def test_profiles_declare_only_input_types_the_toolkit_or_a_pack_provides(monkeypatch):
    from geonemo.knowledge.embedding_models import EmbeddingProfile

    profile = {
        "id": "clay",
        "name": "Clay",
        "model_id": "clay",
        "model_identity": "clay",
        "model_revision": "1",
        "preprocessing_revision": "1",
        "dimension": 4,
        "input_types": ["sentinel2"],
        "adapter": "clay-triton",
    }
    monkeypatch.setenv(parts.PARTS_ENV, "geonemo.packs.sentinel.part")
    assert EmbeddingProfile.model_validate(profile).input_types == ["sentinel2"]
    monkeypatch.setenv(parts.PARTS_ENV, "geonemo.packs.clay.part")
    with pytest.raises(ValueError, match="unsupported embedding input types: sentinel2"):
        EmbeddingProfile.model_validate(profile)


def test_annotations_georeference_rasters_only_with_the_sentinel_part(monkeypatch, tmp_path):
    import numpy as np
    import rasterio

    from geonemo.knowledge.media_georeferencing import resolve_raster_georeferencing

    raster = tmp_path / "plain.tif"
    with rasterio.open(
        raster, "w", driver="GTiff", width=4, height=4, count=1, dtype="uint8"
    ) as dataset:
        dataset.write(np.zeros((1, 4, 4), dtype="uint8"))
    monkeypatch.setenv(parts.PARTS_ENV, "geonemo.packs.clay.part")
    result = resolve_raster_georeferencing(raster, annotation_path=tmp_path / "annotation.xml")
    assert not result.supported and "no installed pack" in result.reason
    monkeypatch.setenv(parts.PARTS_ENV, "geonemo.packs.sentinel.part")
    result = resolve_raster_georeferencing(raster, annotation_path=tmp_path / "annotation.xml")
    assert not result.supported and "annotation is unusable" in result.reason

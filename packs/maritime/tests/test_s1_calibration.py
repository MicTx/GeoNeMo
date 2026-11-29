# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
import rasterio

from geonemo.packs.maritime.vessel_detection.preflight import validate_s1_manifest
from geonemo.packs.maritime.vessel_detection.runtime_contract import RuntimeContractError
from geonemo.packs.maritime.vessel_detection.runtime_postprocess import wgs84_points
from geonemo.packs.maritime.vessel_detection.runtime_s1_calibration import (
    NODATA_DB,
    _azimuth_factor,
    _azimuth_vectors,
    calibrate_grd,
    validate_s1_inputs,
)
from geonemo.packs.sentinel.resolver import CollectionResolutionError
from s1_fixture import s1_product


@pytest.mark.parametrize("georef", ["affine", "embedded", "annotation"])
@pytest.mark.parametrize("corrected", [True, False])
def test_calibration_reference_power_and_pixel_centers(tmp_path, georef, corrected):
    selected, manifest = s1_product(tmp_path, georef=georef, corrected=corrected)
    validate_s1_manifest(manifest)
    vh, vv = calibrate_grd(selected, tmp_path / "output")
    expected = 10 * np.log10((64 if corrected else 64 - 4 * 2) / 16)
    for path in (vh, vv):
        with rasterio.open(path) as src:
            data = src.read(1)
            assert data[0, 0] == NODATA_DB
            assert data[1:, :] == pytest.approx(expected, abs=1e-5)
            assert src.tags()["preprocessing_profile"] == "native-grid-calibration-noise-v2"
            assert wgs84_points([{"pixel_x": 3, "pixel_y": 2}], src)[0] == pytest.approx(
                (50.03, 39.98), abs=1e-8
            )


def test_azimuth_interpolation_and_inclusive_disjoint_blocks(tmp_path):
    selected, _ = s1_product(tmp_path)
    path = selected["noise_vv"]
    path.write_text(path.read_text().replace("2 2", "1 3"))
    vectors = _azimuth_vectors(path)
    factors, covered = _azimuth_factor(vectors, np.array([0, 2.5, 5]), np.array([0, 7, 8]))
    assert factors[:, :2] == pytest.approx(np.array([[1, 1], [2, 2], [3, 3]]))
    assert covered[:, :2].all()
    assert not covered[:, 2].any()


@pytest.mark.parametrize(
    ("role", "old", "new", "error"),
    [
        ("noise_vv", "<noiseAzimuthLut>2 2", "<noiseAzimuthLut>nan 2", "azimuth"),
        ("noise_vv", "<lastRangeSample>7", "<lastRangeSample>6", "cover valid"),
        ("calibration_vv", "<sigmaNought>4 4", "<sigmaNought>0 4", "positive"),
        ("annotation_vv", "false", "unknown", "image metadata"),
        ("noise_vv", "<polarisation>VV", "<polarisation>VH", "headers"),
        ("manifest", ' meta-noise-vv"', '"', "manifest-linked"),
    ],
)
def test_invalid_metadata_fails_before_dispatch(tmp_path, role, old, new, error):
    selected, manifest = s1_product(tmp_path)
    path = selected[role]
    path.write_text(path.read_text().replace(old, new))
    with pytest.raises(CollectionResolutionError, match=error):
        validate_s1_manifest(manifest)


def test_overlap_rejected_and_preapplied_noise_is_not_subtracted(tmp_path):
    selected, _ = s1_product(tmp_path)
    path = selected["noise_vv"]
    content = path.read_text()
    block = content[
        content.index("<noiseAzimuthVector>") : content.index("</noiseAzimuthVector>")
        + len("</noiseAzimuthVector>")
    ]
    path.write_text(
        content.replace("</noiseAzimuthVectorList>", block + "</noiseAzimuthVectorList>")
    )
    with pytest.raises(RuntimeContractError, match="overlap"):
        validate_s1_inputs(selected)
    for pol in ("vv", "vh"):
        annotation = selected[f"annotation_{pol}"]
        annotation.write_text(annotation.read_text().replace("false", "true"))
    validate_s1_inputs(selected)


def test_polarization_grid_mismatch_rejected(tmp_path):
    selected, _ = s1_product(tmp_path)
    path = selected["annotation_vh"]
    path.write_text(path.read_text().replace("<longitude>50.", "<longitude>51."))
    with pytest.raises(RuntimeContractError, match="geolocation grids"):
        validate_s1_inputs(selected)


def test_polarization_gcps_must_match_even_when_2d_transform_matches(tmp_path):
    selected, _ = s1_product(tmp_path)
    path = selected["annotation_vh"]
    # Elevation does not change this 2D GCP transform, but belongs to the source
    # geolocation grid and must not differ silently between polarizations.
    path.write_text(path.read_text().replace("</longitude>", "</longitude><height>10</height>", 1))
    with pytest.raises(RuntimeContractError, match="geolocation grids"):
        validate_s1_inputs(selected)


def test_polarization_gcps_allow_equivalent_point_order(tmp_path):
    selected, _ = s1_product(tmp_path)
    path = selected["annotation_vh"]
    text = path.read_text()
    start = text.index("<geolocationGridPoint>")
    end = text.index("</geolocationGridPointList>")
    closing = "</geolocationGridPoint>"
    points = [item + closing for item in text[start:end].split(closing) if item]
    path.write_text(text[:start] + "".join(reversed(points)) + text[end:])
    validate_s1_inputs(selected)


def test_adjacent_azimuth_blocks_cover_shared_boundaries_exactly(tmp_path):
    selected, _ = s1_product(tmp_path)
    path = selected["noise_vv"]
    text = path.read_text()
    start, end = (
        text.index("<noiseAzimuthVector>"),
        text.index("</noiseAzimuthVector>") + len("</noiseAzimuthVector>"),
    )
    block = text[start:end]
    left = block.replace("<lastRangeSample>7", "<lastRangeSample>3")
    right = block.replace("<firstRangeSample>0", "<firstRangeSample>4").replace("2 2", "3 3")
    path.write_text(text[:start] + left + right + text[end:])
    vectors = _azimuth_vectors(path)
    factor, covered = _azimuth_factor(vectors, np.array([0, 5]), np.array([0, 3, 4, 7]))
    assert covered.all()
    assert np.array_equal(factor, [[2, 2, 3, 3], [2, 2, 3, 3]])
    validate_s1_inputs(selected)


def test_uncovered_nodata_border_is_allowed_but_valid_pixels_are_rejected(tmp_path):
    selected, _ = s1_product(tmp_path)
    for pol in ("vv", "vh"):
        with rasterio.open(selected[f"measurement_{pol}"], "r+") as src:
            data = src.read(1)
            data[:, 0] = 0
            src.write(data, 1)
        path = selected[f"noise_{pol}"]
        path.write_text(path.read_text().replace("<firstRangeSample>0", "<firstRangeSample>1"))
    validate_s1_inputs(selected)
    with rasterio.open(selected["measurement_vv"], "r+") as src:
        data = src.read(1)
        data[2, 0] = 8
        src.write(data, 1)
    with pytest.raises(RuntimeContractError, match="cover valid"):
        validate_s1_inputs(selected)


def test_pinned_original_detector_noise_reference():
    import json
    from pathlib import Path

    reference = json.loads(
        (Path(__file__).parent / "fixtures/s1/pinned-noise-reference.json").read_text()
    )
    blocks = [
        (*block[:4], np.asarray(block[4]), np.asarray(block[5], dtype="float32"))
        for block in reference["blocks"]
    ]
    factor, covered = _azimuth_factor(
        blocks, np.asarray(reference["rows"]), np.asarray(reference["columns"])
    )
    assert np.array_equal(covered, reference["covered"])
    assert np.allclose(factor, reference["azimuth_factor"], rtol=0, atol=1e-7)
    sigma = 10 * np.log10(
        (reference["dn"] ** 2 - reference["range_noise"] * factor)
        / reference["calibration_divisor"] ** 2
    )
    assert np.allclose(sigma, reference["sigma_zero_db"], rtol=0, atol=1e-6)

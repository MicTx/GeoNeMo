# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import rasterio
from PIL import Image
from rasterio.control import GroundControlPoint
from rasterio.transform import from_origin

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = (
    ROOT / "skills/geonemo-sentinel-1-vessel-detection/scripts/render_vessel_report.py"
)
S2_TEST = (
    ROOT
    / "script_tests/geonemo-sentinel-2-vessel-detection/test_render_vessel_report.py"
)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


s2 = load(S2_TEST, "s2_fixture")
sar = load(SCRIPT, "sar_renderer")


def fixture(tmp_path, method="affine_crs", count=1):
    staging = tmp_path / "staging"
    staging.mkdir()
    path = staging / "VV.tif"
    rows, cols = np.indices((64, 64))
    pixels = (100 + rows * 5 + cols * 3).astype("uint16")
    pixels[0, 0] = 0
    profile = dict(
        driver="GTiff", width=64, height=64, count=1, dtype="uint16", nodata=0
    )
    if method == "affine_crs":
        profile.update(
            crs="EPSG:4326", transform=from_origin(3.9995, 52.0005, 0.001, 0.001)
        )
    with rasterio.open(path, "w", **profile) as src:
        src.write(pixels, 1)
        if method == "embedded_gcps":
            src.gcps = (
                [
                    GroundControlPoint(
                        row=r + 0.5, col=c + 0.5, x=4 + c * 0.001, y=52 - r * 0.001
                    )
                    for r, c in ((0, 0), (0, 63), (63, 0), (63, 63))
                ],
                rasterio.crs.CRS.from_epsg(4326),
            )
    descriptor = dict(
        band="VV",
        collection="sentinel-1",
        record_id="S1-VISUAL",
        asset_id="vv",
        media_contract_version="2.1",
        media_type="image/tiff",
        media_role="source",
        georeferencing_method=method,
        file="VV.tif",
        sha256=s2.digest(path),
    )
    if method == "safe_annotation_gcps":
        text = "<product><adsHeader><polarisation>VV</polarisation><mode>IW</mode></adsHeader>"
        text += "<numberOfSamples>64</numberOfSamples><numberOfLines>64</numberOfLines>"
        text += '<geolocationGridPointList count="4">'
        for r, c in ((0, 0), (0, 63), (63, 0), (63, 63)):
            text += f"<geolocationGridPoint><line>{r}</line><pixel>{c}</pixel><latitude>{52 - r * 0.001}</latitude><longitude>{4 + c * 0.001}</longitude></geolocationGridPoint>"
        text += "</geolocationGridPointList></product>"
        annotation = staging / "annotation.xml"
        annotation.write_text(text)
        descriptor["annotation"] = dict(
            file=annotation.name, sha256=s2.digest(annotation), asset_id="annotation-vv"
        )
    page = s2.result_page(
        [s2.candidate(f"candidate-{i:03d}", 4.032, 51.968) for i in range(count)]
    )
    page["sensor"] = "sentinel-1"
    page["source"].update(
        collection="sentinel-1",
        record_id="S1-VISUAL",
        product_type="GRD",
        canonical_product_name="S1-VISUAL.SAFE",
    )
    page["provenance"]["preprocessing_profile"] = "native-grid-calibration-noise-v2"
    return staging, dict(result_pages=[page], bands=[descriptor]), pixels


@pytest.mark.parametrize(
    "method", ["affine_crs", "embedded_gcps", "safe_annotation_gcps"]
)
def test_native_pixels_alignment_provenance_and_determinism(tmp_path, method):
    staging, payload, pixels = fixture(tmp_path, method)
    response = sar.render(payload, staging, staging / "out")
    manifest = response["data"]["manifest"]
    assert manifest["candidate_visualization"][0]["source_pixel"] == [32, 32]
    assert manifest["display"]["georeferencing_method"] == method
    assert manifest["counts"]["table_candidates"] == 1
    assert manifest["bands"][0]["sha256"] == payload["bands"][0]["sha256"]
    if method == "safe_annotation_gcps":
        assert (
            manifest["annotation_source"]["sha256"]
            == payload["bands"][0]["annotation"]["sha256"]
        )
    html = (staging / "out/report.html").read_text()
    assert "candidate-000" in html and "Sentinel-1" in html and "Wheel: zoom" in html
    with Image.open(staging / "out/overview.png") as image:
        assert image.mode == "L"
        assert image.size == (64, 64)
        value = int(
            sar.gray(
                np.ma.array(pixels),
                *[manifest["display"]["stretch"][0][k] for k in ("low", "high")],
            )[32, 32]
        )
        assert image.getpixel((32, 32)) == value
        assert image.getpixel((52, 32)) == 0
        assert image.getpixel((51, 32)) == 255
    png = (staging / "out/overview.png").read_bytes()
    assert png[24:26] == b"\x08\x00"  # Eight-bit grayscale IHDR, without RGB expansion.
    sar.render(payload, staging, staging / "repeat")
    for name in (
        "overview.png",
        "candidate-sheet-001.png",
        "report.html",
        "manifest.json",
    ):
        assert (staging / "out" / name).read_bytes() == (
            staging / "repeat" / name
        ).read_bytes()


def test_complete_paginated_table_with_bounded_sheets(tmp_path):
    staging, payload, _ = fixture(tmp_path, count=203)
    first = payload["result_pages"][0]
    second = json.loads(json.dumps(first))
    second["detections"] = first["detections"][100:]
    first["detections"] = first["detections"][:100]
    first["next_cursor"] = "next"
    payload["result_pages"].append(second)
    manifest = sar.render(payload, staging, staging / "out")["data"]["manifest"]
    assert manifest["counts"]["table_candidates"] == 203
    assert manifest["counts"]["visualized_candidates"] == 200
    assert len(list((staging / "out").glob("candidate-sheet*.png"))) == 10
    assert "candidate-202" in (staging / "out/report.html").read_text()


def test_zero_detections_keeps_scene_and_empty_table(tmp_path):
    staging, payload, _ = fixture(tmp_path, count=0)
    manifest = sar.render(payload, staging, staging / "out")["data"]["manifest"]
    assert manifest["counts"]["detector_total"] == 0
    assert (staging / "out/overview.png").exists()
    assert not list((staging / "out").glob("candidate-sheet*.png"))


@pytest.mark.parametrize(
    "fault", ["source_changed", "annotation_changed", "wrong_sensor", "symlink"]
)
def test_rejects_unverified_inputs_before_reporting(tmp_path, fault):
    staging, payload, _ = fixture(tmp_path, "safe_annotation_gcps")
    if fault == "source_changed":
        (staging / "VV.tif").write_bytes(b"changed")
    elif fault == "annotation_changed":
        (staging / "annotation.xml").write_text("<changed/>")
    elif fault == "wrong_sensor":
        payload["result_pages"][0]["sensor"] = "sentinel-2"
    else:
        (staging / "VV.tif").rename(staging / "real.tif")
        (staging / "VV.tif").symlink_to("real.tif")
    with pytest.raises(sar.InputError):
        sar.render(payload, staging, staging / "out")


def saved_input(staging, payload):
    import copy
    page = copy.deepcopy(payload.pop("result_pages")[0])
    aggregate = {key: value for key, value in page.items() if key != "next_cursor"}
    extension = {key: value for key, value in aggregate.items() if key != "schema_version"}
    extension.update(
        service_result_schema=aggregate["schema_version"],
        analysis_digest=sar.sha256_bytes(sar.canonical(aggregate)),
        page_digests=[sar.sha256_bytes(sar.canonical(page))],
    )
    payload["artifact"] = {
        "artifact_id": "gkb_sar_saved", "content_hash": "c" * 64,
        "metadata": {"gkb_schema": "1.0", "artifact_id": "gkb_sar_saved",
                     "kind": "observation", "document_type": "finding",
                     "extensions": {"geonemo.ship-detection/v4": extension}},
    }
    descriptor = payload["bands"][0]
    assets = [(descriptor, "measurement")]
    if "annotation" in descriptor:
        assets.append((descriptor["annotation"], "annotation"))
    rows = [{"asset_id": asset["asset_id"], "semantic_role": role,
             "polarization": "VV", "sha256": asset["sha256"],
             "byte_size": (staging / asset["file"]).stat().st_size}
            for asset, role in assets]
    payload["media_receipts"] = {
        "discovery": {"media_contract_version": "2.1"},
        "manifest": {"source": extension["source"], "complete": True},
        "inspection": rows,
        "downloads": [{**row, "http_role": "manifest"} for row in rows],
    }
    return payload


@pytest.mark.parametrize("method", ["affine_crs", "embedded_gcps", "safe_annotation_gcps"])
@pytest.mark.parametrize("count", [0, 203])
def test_saved_sar_artifact_without_original_run_or_pages(tmp_path, method, count):
    staging, payload, _ = fixture(tmp_path, method, count)
    payload = saved_input(staging, payload)
    result = sar.render(payload, staging, staging / "out")
    manifest = result["data"]["manifest"]
    assert manifest["artifact"]["artifact_id"] == "gkb_sar_saved"
    assert manifest["counts"]["table_candidates"] == count
    assert manifest["media_receipts"] == payload["media_receipts"]
    html = (staging / "out/report.html").read_text()
    assert "geonemo-ship-report-ready" in html
    for i in range(count):
        assert f"candidate-{i:03d}" in html
    with Image.open(staging / "out/overview.png") as image:
        assert image.mode == "L" and image.size == (64, 64)
    assert "result_pages" not in payload


@pytest.mark.parametrize("field,value", [
    ("http_role", "source"), ("semantic_role", "source"),
    ("polarization", "VH"), ("sha256", "d" * 64), ("byte_size", 1),
])
def test_saved_sar_rejects_unverified_media(tmp_path, field, value):
    staging, payload, _ = fixture(tmp_path, "safe_annotation_gcps")
    payload = saved_input(staging, payload)
    payload["media_receipts"]["downloads"][0][field] = value
    with pytest.raises(sar.InputError):
        sar.render(payload, staging, staging / "out")
    assert not (staging / "out/report.html").exists()


@pytest.mark.parametrize("fault", ["source", "digest", "sensor", "incomplete", "both-inputs", "annotation-receipt"])
def test_saved_sar_rejects_inconsistent_identity_and_candidate_bundle(tmp_path, fault):
    staging, payload, _ = fixture(tmp_path, "safe_annotation_gcps")
    payload = saved_input(staging, payload)
    detection = payload["artifact"]["metadata"]["extensions"]["geonemo.ship-detection/v4"]
    if fault == "source":
        payload["media_receipts"]["manifest"]["source"] = {"record_id": "neighbor"}
    elif fault == "digest":
        detection["analysis_digest"] = "a" * 64
    elif fault == "sensor":
        detection["sensor"] = "sentinel-2"
    elif fault == "incomplete":
        detection["total"] = 2
    elif fault == "both-inputs":
        payload["result_pages"] = []
    else:
        payload["media_receipts"]["downloads"].pop()
    with pytest.raises(sar.InputError):
        sar.render(payload, staging, staging / "out")

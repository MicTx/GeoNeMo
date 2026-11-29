# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import ValidationError

from geonemo.packs.maritime.vessel_detection.runtime_contract import (
    RuntimeContractError,
    VesselWorkerInput,
    verified_assets,
)
from geonemo.packs.maritime.vessel_detection.runtime_entrypoint import _paths, _request_path
from geonemo.packs.maritime.vessel_detection.runtime_postprocess import deduplicate_cross_tile
from geonemo.packs.maritime.vessel_detection.runtime_preprocessing import (
    s2_add_offset,
    s2_scale_dn,
    validate_s2_product_support,
)
from geonemo.packs.maritime.vessel_detection.runtime_profiles import S1, S2, S2_BANDS
from geonemo.packs.maritime.vessel_detection.runtime_result import build_result
from geonemo.packs.maritime.vessel_detection.runtime_s2_allenai import (
    CHECKPOINT,
    _configs,
    _enforce_pipeline_runtime_policy,
    _force_restricted_checkpoint_load,
    raster_relative_position,
)


def test_worker_runtime_import_does_not_load_server_configuration() -> None:
    root = Path(__file__).parents[3]
    # Worker jobs still name the entrypoint by its old module name (decision P63).
    for name in (
        "geonemo.packs.maritime.vessel_detection.runtime_entrypoint",
        "geonemo_services.tools.vessel_detection.runtime_entrypoint",
    ):
        subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import importlib, sys; "
                    f"importlib.import_module({name!r}); "
                    "assert 'geonemo.core.config' not in sys.modules; "
                    "assert 'geonemo_services.config' not in sys.modules"
                ),
            ],
            cwd=root,
            check=True,
        )


def _request(tmp_path: Path, *, level: str = "L2A") -> VesselWorkerInput:
    content = b"one band"
    asset = tmp_path / "product/B02.tif"
    asset.parent.mkdir(parents=True)
    asset.write_bytes(content)
    return VesselWorkerInput.model_validate(
        {
            "schema_version": "vessel-worker-input/v1",
            "run_id": "run-1",
            "profile": "s2-allenai-nine-band-v1",
            "sensor": "sentinel-2",
            "source": {
                "collection": "imagery",
                "record_id": "record-1",
                "canonical_product_name": "S2A_TEST.SAFE",
                "product_type": "S2MSI2A" if level == "L2A" else "S2MSI1C",
                "inventory_sha256": "1" * 64,
                "tree_sha256": "2" * 64,
            },
            "processing_level": level,
            "processing_baseline": 500,
            "assets": [
                {
                    "id": "b02",
                    "relative_path": "product/B02.tif",
                    "semantic_role": "measurement",
                    "media_type": "image/tiff",
                    "byte_size": len(content),
                    "sha256": hashlib.sha256(content).hexdigest(),
                    "spectral_band": "B02",
                    "resolution_m": 10,
                }
            ],
        }
    )


def test_worker_contract_accepts_l2a_and_rejects_sensor_profile_mismatch(tmp_path: Path) -> None:
    request = _request(tmp_path)
    assert request.processing_level == "L2A"
    payload = request.model_dump(mode="json")
    payload["sensor"] = "sentinel-1"
    with pytest.raises(ValidationError, match="profile does not match sensor"):
        VesselWorkerInput.model_validate(payload)


def test_worker_contract_rejects_paths_and_changed_staged_bytes(tmp_path: Path) -> None:
    request = _request(tmp_path)
    assert verified_assets(request, tmp_path)["b02"] == (tmp_path / "product/B02.tif")
    (tmp_path / "product/B02.tif").write_bytes(b"tampered")
    with pytest.raises(RuntimeContractError, match="staged asset (size|checksum) changed"):
        verified_assets(request, tmp_path)
    payload = request.model_dump(mode="json")
    payload["assets"][0]["relative_path"] = "../escape.tif"
    with pytest.raises(ValidationError, match="canonical relative POSIX"):
        VesselWorkerInput.model_validate(payload)


def test_worker_contract_accepts_checksum_bound_empty_support_metadata(
    tmp_path: Path,
) -> None:
    request = _request(tmp_path)
    empty = tmp_path / "support" / "empty.xml"
    empty.parent.mkdir(parents=True)
    empty.write_bytes(b"")
    asset = request.assets[0].model_copy(
        update={
            "id": "empty-support",
            "relative_path": "support/empty.xml",
            "byte_size": 0,
            "sha256": hashlib.sha256(b"").hexdigest(),
        }
    )
    request = request.model_copy(update={"assets": (asset,)})

    assert verified_assets(request, tmp_path) == {"empty-support": empty.resolve()}


def test_s2_scaling_is_baseline_aware_for_l1c_and_validated_l2a() -> None:
    assert s2_add_offset("L1C", 399) == 0
    assert s2_add_offset("L1C", 400) == -1000
    assert s2_add_offset("L2A", 500) == -1000
    values = np.array([0, 999, 1000, 11000, 12000], dtype="uint16")
    assert s2_scale_dn(values, level="L2A", baseline=500).tolist() == [0, 0, 0, 10000, 10000]


def test_s2_runtime_requires_processing_level_specific_metadata_roles(tmp_path: Path) -> None:
    request = _request(tmp_path, level="L1C")
    template = request.assets[0]
    product_metadata = template.model_copy(
        update={
            "id": "product-metadata",
            "relative_path": "MTD_MSIL1C.xml",
            "semantic_role": "metadata",
            "spectral_band": None,
            "resolution_m": None,
        }
    )
    tile_metadata = template.model_copy(
        update={
            "id": "tile-metadata",
            "relative_path": "GRANULE/G1/MTD_TL.xml",
            "semantic_role": "metadata",
            "spectral_band": None,
            "resolution_m": None,
        }
    )
    request = request.model_copy(
        update={"assets": (*request.assets, product_metadata, tile_metadata)}
    )

    validate_s2_product_support(request)
    wrong_role = product_metadata.model_copy(update={"semantic_role": "support"})
    invalid = request.model_copy(
        update={"assets": (*request.assets[:1], wrong_role, tile_metadata)}
    )
    with pytest.raises(RuntimeContractError, match="correctly classified product and tile"):
        validate_s2_product_support(invalid)
    l2a_with_l1c_metadata = request.model_copy(update={"processing_level": "L2A"})
    with pytest.raises(RuntimeContractError, match="S2 L2A requires correctly classified"):
        validate_s2_product_support(l2a_with_l1c_metadata)


def test_s2_absolute_projection_pixels_are_made_raster_relative() -> None:
    # rslearn reports absolute projection-pixel positions. A non-zero raster origin
    # must be removed exactly once before rasterio applies the affine transform.
    assert raster_relative_position(
        1007.25,
        -1950.5,
        origin_column=1000,
        origin_row=-2000,
    ) == (7.25, 49.5)
    with pytest.raises(RuntimeContractError, match="non-finite position"):
        raster_relative_position(float("nan"), 1, origin_column=0, origin_row=0)


def test_s2_generated_dataset_keeps_required_tile_store(tmp_path: Path) -> None:
    inputs = {band: tmp_path / f"{band}.tif" for band in S2_BANDS}
    model_path, dataset_path = _configs(tmp_path, inputs)
    import yaml

    model = yaml.safe_load(model_path.read_text(encoding="utf-8"))
    assert model["management_dir"] is None
    assert model["data"]["init_args"]["use_map_all_crops_dataset"] is True
    assert model["data"]["init_args"]["num_workers"] == 0
    assert model["data"]["class_path"].endswith(".PreparedS2DataModule")
    assert model["data"]["init_args"]["prepared_bands"] == {
        band: str(inputs[band]) for band in S2_BANDS
    }
    assert [callback["class_path"] for callback in model["trainer"]["callbacks"]] == [
        "rslearn.train.prediction_writer.RslearnWriter"
    ]
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    assert dataset["tile_store"] == {
        "class_path": "rslearn.tile_stores.default.DefaultTileStore",
        "init_args": {"geotiff_options": {"compress": "none"}},
    }


def test_s2_checkpoint_load_and_prediction_cli_side_effects_are_restricted(
    tmp_path: Path,
) -> None:
    load_calls = []

    class FakeTorch:
        def load(self, *args, **kwargs):
            load_calls.append((args, kwargs))
            return "loaded"

    torch = FakeTorch()
    _force_restricted_checkpoint_load(torch)
    assert torch.load(CHECKPOINT, map_location="cpu") == "loaded"
    assert load_calls[-1][1]["weights_only"] is True
    torch.load(Path("/tmp/unrelated.ckpt"), weights_only=False)
    assert load_calls[-1][1]["weights_only"] is False

    predict_calls = []

    def predict(*args, **kwargs):
        predict_calls.append((args, kwargs))

    pipeline = SimpleNamespace(run_model_predict=predict)
    _enforce_pipeline_runtime_policy(pipeline, tmp_path / "lightning")
    pipeline.run_model_predict("config", "dataset", extra_args=["--existing", "value"])
    assert predict_calls[-1][1]["extra_args"] == [
        "--existing",
        "value",
        "--weights_only",
        "true",
        "--ckpt_path",
        str(CHECKPOINT),
        "--trainer.default_root_dir",
        str(tmp_path / "lightning"),
        "--trainer.logger",
        "false",
    ]


def test_cross_tile_deduplication_preserves_dense_same_tile_candidates() -> None:
    proposals = [
        {"pixel_x": 10, "pixel_y": 10, "score": 0.9, "tile_id": "a"},
        {"pixel_x": 11, "pixel_y": 11, "score": 0.8, "tile_id": "a"},
        {"pixel_x": 10.5, "pixel_y": 10.5, "score": 0.7, "tile_id": "b"},
    ]
    result = deduplicate_cross_tile(proposals)
    assert [(item["tile_id"], item["score"]) for item in result] == [("a", 0.9), ("a", 0.8)]


def test_s2_result_has_fixed_provenance_and_no_generic_l2a_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = _request(tmp_path)
    monkeypatch.setenv(
        "GEONEMO_VESSEL_WORKER_IMAGE",
        "registry.example/geonemo-s2@sha256:" + "a" * 64,
    )
    result = build_result(
        request,
        S2,
        [{"score": 0.75, "pixel_x": 1, "pixel_y": 2, "tile_id": "one"}],
        [(3.0, 4.0)],
    )
    assert result.total == 1
    assert result.provenance.checkpoint_sha256 == S2.checkpoint_sha256
    assert "DOMAIN_SHIFT_UNVALIDATED" not in result.limitations
    assert result.detections[0].calibrated is False


def test_s1_result_always_surfaces_native_preprocessing_limitations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = _request(tmp_path).model_copy(
        update={
            "profile": "s1-circlenet-b5-fold0-v2",
            "sensor": "sentinel-1",
            "processing_level": "GRD",
            "processing_baseline": None,
        }
    )
    # model_copy intentionally bypasses validation to isolate result behavior.
    monkeypatch.setenv(
        "GEONEMO_VESSEL_WORKER_IMAGE",
        "registry.example/geonemo-s1@sha256:" + "b" * 64,
    )
    result = build_result(request, S1, [], [])
    assert result.total == 0
    assert "S1_ORBIT_CORRECTION_NOT_APPLIED" in result.limitations
    assert "S1_TERRAIN_CORRECTION_NOT_APPLIED" in result.limitations
    assert "S1_XVIEW3_PREPROCESSING_PARITY_NOT_ESTABLISHED" in result.limitations


def test_platform_storage_paths_are_fixed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEMO_JOB_PERSISTENT_JOB_STORAGE_PATH", "/job")
    monkeypatch.setenv("NEMO_JOB_EPHEMERAL_TASK_STORAGE_PATH", "/task")
    monkeypatch.delenv("NEMO_JOB_STEP_CONFIG_FILE_PATH", raising=False)
    assert _request_path() == Path("/job/input/request.json")
    assert _paths() == (Path("/job/input/product"), Path("/job/output/result.json"))
    monkeypatch.setenv("NEMO_JOB_STEP_CONFIG_FILE_PATH", "/platform/config.json")
    assert _request_path() == Path("/platform/config.json")


def test_worker_images_are_sensor_specific_pinned_and_offline() -> None:
    root = Path(__file__).resolve().parents[3] / "packs/maritime/images"
    s1 = (root / "s1.Dockerfile").read_text(encoding="utf-8")
    s2 = (root / "s2.Dockerfile").read_text(encoding="utf-8")
    for text, profile in (
        (s1, "s1-circlenet-b5-fold0-v2"),
        (s2, "s2-allenai-nine-band-v1"),
    ):
        assert "@sha256:" in next(line for line in text.splitlines() if line.startswith("FROM "))
        assert f"GEONEMO_VESSEL_COMPILED_PROFILE={profile}" in text
        assert "ENTRYPOINT" in text
        assert "curl " not in text and "wget " not in text and "git clone" not in text


def test_private_runtime_metrics_preserve_the_public_result(monkeypatch, tmp_path):
    from geonemo.packs.maritime.vessel_detection import runtime_entrypoint as entrypoint

    request = _request(tmp_path)
    monkeypatch.setenv("GEONEMO_VESSEL_WORKER_IMAGE", "registry.invalid/s2@sha256:" + "a" * 64)
    path = tmp_path / "request.json"
    path.write_text(request.model_dump_json())
    monkeypatch.setattr(entrypoint, "_request_path", lambda: path)
    monkeypatch.setattr(entrypoint, "infer", lambda *args: ([], []))
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            cuda=SimpleNamespace(
                max_memory_allocated=lambda: 1024,
                device_count=lambda: 1,
            )
        ),
    )
    output = tmp_path / "output/result.json"
    entrypoint.run(expected_profile=S2.name, input_root=tmp_path, output=output)
    actual = json.loads(output.read_text())
    expected = build_result(request, S2, [], []).model_dump(mode="json")
    assert actual.pop("completed_at")
    expected.pop("completed_at")
    assert actual == expected
    metrics = json.loads((output.parent / "runtime-metrics.json").read_text())
    assert metrics["run_id"] == request.run_id and metrics["profile"] == S2.name
    assert metrics["elapsed_seconds"] > 0 and metrics["peak_rss_bytes"] > 0
    assert metrics["cuda_device_count"] == 1 and metrics["peak_cuda_allocated_bytes"] == 1024
    assert not list(output.parent.glob("*.tmp"))

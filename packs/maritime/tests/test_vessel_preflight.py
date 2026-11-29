# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path

import pytest

from geonemo.packs.maritime.client.vessel_detection import CollectionRecordRef, VesselSensor
from geonemo.packs.maritime.vessel_detection.models import WorkerAsset, WorkerManifest
from geonemo.packs.maritime.vessel_detection.preflight import preflight_representative_products
from geonemo.packs.sentinel.resolver import _manifest_sensor
from s1_fixture import s1_product


@pytest.mark.parametrize(
    ("product_type", "canonical_name"),
    [
        ("S2MSI1C", ""),
        ("S2MSIL1C", ""),
        ("Sentinel-2 MSI L1C", ""),
        ("L1C", "S2A_MSIL1C_20260915T000000_N0511_R000_T00AAA_20260915T000000.SAFE"),
        ("MSI1C", "S2C_MSIL1C_20260915T000000_N0511_R000_T00AAA_20260915T000000.SAFE"),
    ],
)
def test_manifest_sensor_recognizes_strict_s2_l1c_forms(
    product_type: str, canonical_name: str
) -> None:
    assert _manifest_sensor(product_type, canonical_name) is VesselSensor.SENTINEL_2


@pytest.mark.parametrize(
    ("product_type", "canonical_name"),
    [
        ("L1C", ""),
        ("L1C", "LANDSAT_L1C_PRODUCT.SAFE"),
        ("L1C", "S1A_IW_GRDH_TEST.SAFE"),
        ("L1C", "S2A_MSIL2A_20260915T000000_N0511_R000_T00AAA_20260915T000000.SAFE"),
        ("unknown", "S2A_MSIL1C_20260915T000000_N0511_R000_T00AAA_20260915T000000.SAFE"),
    ],
)
def test_manifest_sensor_does_not_infer_s2_from_ambiguous_or_mismatched_l1c(
    product_type: str, canonical_name: str
) -> None:
    assert _manifest_sensor(product_type, canonical_name) is None


class _RepresentativeResolver:
    def __init__(self, asset_path: Path) -> None:
        self.asset_path = asset_path
        self.calls: list[tuple[VesselSensor, CollectionRecordRef]] = []
        _, self.s1_manifest = s1_product(asset_path.parent)

    def resolve(self, sensor: VesselSensor, source: CollectionRecordRef) -> WorkerManifest:
        self.calls.append((sensor, source))
        if sensor is VesselSensor.SENTINEL_1:
            return self.s1_manifest.model_copy(update={"source": source})
        return WorkerManifest(
            sensor=sensor,
            source=source,
            canonical_product_name=(
                "S1A_IW_GRDH_TEST.SAFE"
                if sensor is VesselSensor.SENTINEL_1
                else "S2A_MSIL2A_TEST.SAFE"
            ),
            product_type=("Sentinel-1 GRD" if sensor is VesselSensor.SENTINEL_1 else "S2MSI2A"),
            inventory_sha256="1" * 64,
            tree_sha256="2" * 64,
            assets=(
                WorkerAsset(
                    id="representative-asset",
                    path=self.asset_path,
                    relative_path="manifest.safe",
                    semantic_role="manifest",
                    media_type="application/xml",
                    byte_size=self.asset_path.stat().st_size,
                    sha256="3" * 64,
                ),
            ),
        )


def test_representative_product_preflight_is_read_only_and_checks_both_sensors(
    tmp_path: Path,
) -> None:
    asset = tmp_path / "manifest.safe"
    asset.write_text("fixture", encoding="utf-8")
    resolver = _RepresentativeResolver(asset)
    s1 = CollectionRecordRef(collection="imagery", record_id="s1-record")
    s2 = CollectionRecordRef(collection="imagery", record_id="s2-record")

    result = preflight_representative_products(
        object(), sentinel1=s1, sentinel2=s2, resolver=resolver
    )

    assert resolver.calls == [
        (VesselSensor.SENTINEL_1, s1),
        (VesselSensor.SENTINEL_2, s2),
    ]
    assert result["status"] == "ready"
    assert result["mutations"] == 0
    assert result["jobs_submitted"] == 0
    assert [item["status"] for item in result["checks"]] == [
        "complete-safe",
        "complete-safe",
    ]


def test_representative_product_preflight_fails_closed_on_empty_manifest(
    tmp_path: Path,
) -> None:
    class EmptyResolver(_RepresentativeResolver):
        def resolve(self, sensor, source):  # noqa: ANN001
            return super().resolve(sensor, source).model_copy(update={"assets": ()})

    asset = tmp_path / "manifest.safe"
    asset.write_text("fixture", encoding="utf-8")
    source = CollectionRecordRef(collection="imagery", record_id="record")
    with pytest.raises(RuntimeError, match="not a complete SAFE"):
        preflight_representative_products(
            object(),
            sentinel1=source,
            sentinel2=source,
            resolver=EmptyResolver(asset),
        )

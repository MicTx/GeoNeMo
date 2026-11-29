# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Worker contract and deterministic CPU implementation for development."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from typing import Protocol

from geonemo.core.version import __version__
from geonemo.packs.maritime.client.vessel_detection import (
    PointGeometry,
    VesselCandidate,
    VesselDetectionResult,
    VesselRuntimeProvenance,
    VesselSensor,
    VesselSourceProvenance,
)

from .models import WorkerManifest
from .runtime_profiles import S1, S2


class VesselWorker(Protocol):
    def infer(self, run_id: str, manifest: WorkerManifest) -> VesselDetectionResult: ...


class DeterministicVesselWorker:
    """CPU fixture worker proving lifecycle and collection integration without a model."""

    def infer(self, run_id: str, manifest: WorkerManifest) -> VesselDetectionResult:
        digest = hashlib.sha256(
            f"{manifest.sensor.value}\0{manifest.inventory_sha256}".encode()
        ).digest()
        longitude = round((int.from_bytes(digest[:4], "big") / (2**32 - 1)) * 360 - 180, 7)
        latitude = round((int.from_bytes(digest[4:8], "big") / (2**32 - 1)) * 180 - 90, 7)
        confidence = round(0.05 + (digest[8] / 255) * 0.9, 6)
        candidate_args: dict[str, object] = {}
        score_type = "detector_score"
        if manifest.sensor is VesselSensor.SENTINEL_1:
            score_type = "objectness"
            candidate_args = {
                "objectness": confidence,
                "vessel_probability": round(0.05 + (digest[9] / 255) * 0.9, 6),
                "fishing_probability": round(0.05 + (digest[10] / 255) * 0.9, 6),
                "estimated_length_m": round(5 + digest[11] / 2, 1),
            }
        detection = VesselCandidate(
            id="candidate-000001",
            geometry=PointGeometry(coordinates=(longitude, latitude)),
            confidence=confidence,
            score_type=score_type,
            **candidate_args,
        )
        if manifest.sensor is VesselSensor.SENTINEL_1:
            limitations = (
                "S1_PREPROCESSING_PARITY_UNVALIDATED",
                "DEVELOPMENT_FAKE_INFERENCE",
            )
        else:
            limitations = ("DOMAIN_SHIFT_UNVALIDATED", "DEVELOPMENT_FAKE_INFERENCE")
        # Mock the current result contract while making fake inference explicit.
        profile = S1 if manifest.sensor is VesselSensor.SENTINEL_1 else S2
        return VesselDetectionResult(
            run_id=run_id,
            sensor=manifest.sensor,
            source=VesselSourceProvenance(
                collection=manifest.source.collection,
                record_id=manifest.source.record_id,
                product_type=manifest.product_type,
                canonical_product_name=manifest.canonical_product_name,
                inventory_sha256=manifest.inventory_sha256,
                tree_sha256=manifest.tree_sha256,
            ),
            detections=(detection,),
            total=1,
            limitations=limitations,
            provenance=VesselRuntimeProvenance(
                service_version=__version__,
                tool_version="vessel-detection/v1",
                preprocessing_profile=profile.preprocessing,
                model=profile.model,
                model_revision=profile.model_revision,
                checkpoint_sha256=profile.checkpoint_sha256,
                worker_image="development-fake@sha256:" + "0" * 64,
            ),
            completed_at=datetime.now(UTC),
        )


__all__ = ["DeterministicVesselWorker", "VesselWorker"]

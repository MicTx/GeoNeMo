# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the public result from bounded detector proposals."""

from __future__ import annotations

import os
from datetime import UTC, datetime
from typing import Any

from geonemo.core.version import __version__
from geonemo.packs.maritime.client.vessel_detection import (
    PointGeometry,
    VesselCandidate,
    VesselDetectionResult,
    VesselRuntimeProvenance,
    VesselSensor,
    VesselSourceProvenance,
)

from .runtime_contract import RuntimeContractError, VesselWorkerInput
from .runtime_profiles import RuntimeProfile

MAX_CANDIDATES = 50_000


def build_result(
    request: VesselWorkerInput,
    profile: RuntimeProfile,
    proposals: list[dict[str, Any]],
    coordinates: list[tuple[float, float]],
) -> VesselDetectionResult:
    if len(proposals) != len(coordinates) or len(proposals) > MAX_CANDIDATES:
        raise RuntimeContractError("detector result violates the candidate bound")
    detections = []
    for index, (proposal, coordinate) in enumerate(
        zip(proposals, coordinates, strict=True), start=1
    ):
        score = float(proposal["score"])
        extra: dict[str, Any] = {}
        score_type = "detector_score"
        if request.sensor is VesselSensor.SENTINEL_1:
            score_type = "objectness"
            extra = {
                "objectness": score,
                "vessel_probability": proposal.get("vessel_probability"),
                "fishing_probability": proposal.get("fishing_probability"),
                "estimated_length_m": proposal.get("estimated_length_m"),
            }
        detections.append(
            VesselCandidate(
                id=f"candidate-{index:06d}",
                geometry=PointGeometry(coordinates=coordinate),
                confidence=score,
                score_type=score_type,
                **extra,
            )
        )
    worker_image = os.environ.get("GEONEMO_VESSEL_WORKER_IMAGE", "")
    if "@sha256:" not in worker_image:
        raise RuntimeContractError("worker image digest was not injected by the server profile")
    return VesselDetectionResult(
        run_id=request.run_id,
        sensor=request.sensor,
        source=VesselSourceProvenance(**request.source.model_dump()),
        detections=tuple(detections),
        total=len(detections),
        limitations=profile.limitations,
        provenance=VesselRuntimeProvenance(
            service_version=__version__,
            tool_version="vessel-detection/v1",
            preprocessing_profile=profile.preprocessing,
            model=profile.model,
            model_revision=profile.model_revision,
            checkpoint_sha256=profile.checkpoint_sha256,
            worker_image=worker_image,
        ),
        completed_at=datetime.now(UTC),
    )

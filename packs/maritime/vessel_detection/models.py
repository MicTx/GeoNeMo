# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Internal records shared by vessel detection stores, resolvers, and workers."""

from __future__ import annotations

from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict

from geonemo.packs.maritime.client.vessel_detection import (
    CollectionRecordRef,
    VesselDetectionResult,
    VesselDetectionRun,
    VesselRunError,
    VesselRunPhase,
    VesselRunStatus,
    VesselSensor,
)
from geonemo.tools.runs.controller import LeasedRun

from ...sentinel.manifests import WorkerAsset, WorkerManifest


class InternalModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


@dataclass
class StoredVesselRun:
    project_id: str
    idempotency_key: str
    request_fingerprint: str
    run: VesselDetectionRun
    result: VesselDetectionResult | None = None


# The tool-run engine's lease record; ``run`` is a VesselDetectionRun.
LeasedVesselRun = LeasedRun


__all__ = [
    "CollectionRecordRef",
    "LeasedVesselRun",
    "StoredVesselRun",
    "VesselDetectionResult",
    "VesselDetectionRun",
    "VesselRunError",
    "VesselRunPhase",
    "VesselRunStatus",
    "VesselSensor",
    "WorkerAsset",
    "WorkerManifest",
]

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Immutable model and preprocessing identities for production worker images."""

from __future__ import annotations

from dataclasses import dataclass

S1_PROFILE = "s1-circlenet-b5-fold0-v2"
S2_PROFILE = "s2-allenai-nine-band-v1"


@dataclass(frozen=True)
class RuntimeProfile:
    name: str
    preprocessing: str
    model: str
    model_revision: str
    checkpoint_sha256: str
    limitations: tuple[str, ...]


S1 = RuntimeProfile(
    name=S1_PROFILE,
    preprocessing="native-grid-calibration-noise-v2",
    model="xview3-circlenet-efficientnet-b5-fold0",
    model_revision="c0cb66bffaf7f02a42710d5251e716b3e78511b8",
    checkpoint_sha256="d5a5313db02d37c6ffd13ecf044ee94e0350c2f9bf7225c62f7d7095a8eaf6ee",
    limitations=(
        "S1_ORBIT_CORRECTION_NOT_APPLIED",
        "S1_TERRAIN_CORRECTION_NOT_APPLIED",
        "S1_XVIEW3_PREPROCESSING_PARITY_NOT_ESTABLISHED",
        "S1_NATIVE_GRID_PRODUCT_GEOLOCATION",
        "S1_LENGTH_ESTIMATES_UNAVAILABLE_ON_NATIVE_GRID",
        "S1_BORDER_NOISE_CORRECTION_NOT_APPLIED",
    ),
)
S2 = RuntimeProfile(
    name=S2_PROFILE,
    preprocessing="allenai-s2-nine-band-nearest-l1c-l2a-lossless-v4",
    model="allenai-sentinel2-vessel-detection",
    model_revision="3da8944d69adb33db34b9bd8a30c361cefcc18ce",
    checkpoint_sha256="2547ad10516cecc2471bfcdfdb0ff195b2a95a7c94385a46a3827025a0621f72",
    limitations=(
        "CONFIDENCE_IS_UNCALIBRATED_DETECTOR_SCORE",
        "CLOUD_SHADOW_WAKE_OCCLUSION_AND_RESOLUTION_CAN_LIMIT_DETECTION",
    ),
)
PROFILES = {S1.name: S1, S2.name: S2}

S2_BANDS = ("B04", "B03", "B02", "B05", "B06", "B07", "B08", "B11", "B12")
S2_NATIVE_RESOLUTION = {
    **{band: 10.0 for band in ("B02", "B03", "B04", "B08")},
    **{band: 20.0 for band in ("B05", "B06", "B07", "B11", "B12")},
}

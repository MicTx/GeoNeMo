# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The maritime pack's settings (moved from core/tests/test_config_contract.py)."""

from __future__ import annotations

from geonemo.core.config import Settings


def test_s2_can_be_enabled_independently_while_s1_release_gates_remain_closed() -> None:
    settings = Settings(
        _env_file=None,
        vessel_detection_enabled=True,
        vessel_detection_s1_enabled=False,
        vessel_detection_s2_enabled=True,
        vessel_s1_license_approved=False,
        vessel_s1_azimuth_noise_accepted=False,
    )

    assert not settings.vessel_sensor_enabled("sentinel-1")
    assert settings.vessel_sensor_enabled("sentinel-2")

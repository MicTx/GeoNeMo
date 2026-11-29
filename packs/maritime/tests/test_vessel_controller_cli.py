# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

from typer.testing import CliRunner

from geonemo.core import cli, heartbeats
from geonemo.packs.maritime.client.vessel_detection import VesselSensor
from geonemo.packs.maritime.vessel_detection import controller
from geonemo.packs.maritime.vessel_detection.runtime_profiles import S1, S2
from geonemo.packs.sentinel import resolver
from geonemo.tools.platform import sdk


def test_real_controller_cli_accepts_both_compiled_sensor_profiles(tmp_path, monkeypatch):
    closed = []
    runtime = SimpleNamespace(
        settings=SimpleNamespace(
            vessel_sensor_enabled=lambda sensor: True,
            vessel_s2_warm_worker_enabled=False,
            vessel_s1_worker_image="registry.invalid/s1@sha256:" + "a" * 64,
            vessel_s2_worker_image="registry.invalid/s2@sha256:" + "b" * 64,
            vessel_platform_api_key=None,
            vessel_platform_endpoint="http://platform.invalid",
            vessel_platform_workspace="default",
            vessel_job_staging_root=tmp_path,
            vessel_worker_timeout_seconds=3600,
            vessel_controller_lease_seconds=60,
            vessel_controller_max_attempts=1,
        ),
        vessel_detection_store=object(),
        error_reporter=SimpleNamespace(capture=lambda *_args, **_kwargs: None),
        close=lambda: closed.append("runtime"),
    )
    monkeypatch.setattr(cli, "_runtime", lambda: runtime)
    monkeypatch.setattr(
        heartbeats,
        "start_component_heartbeat",
        lambda *_: SimpleNamespace(close=lambda: closed.append("heartbeat")),
    )
    monkeypatch.setattr(sdk, "create_sdk", lambda **_: SimpleNamespace())
    monkeypatch.setattr(resolver, "ManifestCollectionResolver", lambda _: object())
    captured = {}

    class Controller:
        def __init__(self, store, source, jobs, **kwargs):
            captured["sensors"] = kwargs["enabled_sensors"]
            # Keep the real Jobs adapter construction and profile validation.
            captured["s1"] = jobs.expected_profile(VesselSensor.SENTINEL_1)
            captured["s2"] = jobs.expected_profile(VesselSensor.SENTINEL_2)

        def process_once(self):
            return {"processed": 0}

    monkeypatch.setattr(controller, "ProductionVesselController", Controller)
    result = CliRunner().invoke(cli.app, ["vessel", "controller", "--once"])

    assert result.exit_code == 0, result.exception
    assert captured["sensors"] == (VesselSensor.SENTINEL_1, VesselSensor.SENTINEL_2)
    assert captured["s1"].preprocessing_profile == S1.preprocessing
    assert captured["s2"].preprocessing_profile == S2.preprocessing
    assert closed == ["heartbeat", "runtime"]

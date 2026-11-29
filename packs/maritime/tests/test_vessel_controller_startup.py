# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Controller entrypoint initializes S2 before processing durable run leases."""

from types import SimpleNamespace

import pytest

from geonemo.core import cli
from geonemo.packs.maritime.client.vessel_detection import VesselSensor
from geonemo.packs.maritime.vessel_detection import cli as vessel_cli
from geonemo.packs.maritime.vessel_detection import controller, warm_jobs


@pytest.mark.parametrize(
    ("sensors", "warm_enabled", "expected_warm"),
    [
        ((VesselSensor.SENTINEL_2,), True, True),
        ((VesselSensor.SENTINEL_2,), False, False),
        ((VesselSensor.SENTINEL_1,), True, False),
        ((), True, False),
    ],
)
def test_startup_selects_compiled_profiles_and_initializes_before_processing(
    monkeypatch, tmp_path, sensors, warm_enabled, expected_warm
):
    events = []
    settings = SimpleNamespace(
        vessel_sensor_enabled=lambda sensor: sensor in sensors,
        vessel_s1_worker_image="registry.invalid/s1@sha256:" + "a" * 64,
        vessel_s2_worker_image="registry.invalid/s2@sha256:" + "b" * 64,
        vessel_s2_warm_worker_enabled=warm_enabled,
        vessel_platform_api_key=None,
        vessel_platform_endpoint="http://platform.invalid",
        vessel_platform_workspace="default",
        vessel_worker_timeout_seconds=3600,
        vessel_job_staging_root=tmp_path,
        vessel_controller_lease_seconds=30,
        vessel_controller_max_attempts=3,
    )
    runtime = SimpleNamespace(
        settings=settings,
        vessel_detection_store=object(),
        error_reporter=None,
        close=lambda: events.append("runtime_closed"),
    )
    monkeypatch.setattr(cli, "_runtime", lambda: runtime)
    monkeypatch.setattr(cli, "_emit", lambda value: None)
    monkeypatch.setattr(
        "geonemo.core.heartbeats.start_component_heartbeat",
        lambda *args: SimpleNamespace(close=lambda: events.append("heartbeat_closed")),
    )
    monkeypatch.setattr("geonemo.tools.platform.sdk.create_sdk", lambda **kwargs: object())

    class Warm:
        def __init__(self, base):
            self.base = base

        def initialize(self):
            events.append("initialized")

        def close(self):
            events.append("jobs_closed")
            self.base.close()

    class Controller:
        def __init__(self, store, resolver, jobs, **kwargs):
            assert isinstance(jobs, Warm) is expected_warm
            base = jobs.base if expected_warm else jobs
            for sensor in sensors:
                assert base.expected_profile(sensor).worker_image
            if expected_warm:
                assert events == ["initialized"]

        def process_once(self):
            events.append("processed")
            return {}

    monkeypatch.setattr(warm_jobs, "InitializedS2JobsClient", Warm)
    monkeypatch.setattr(controller, "ProductionVesselController", Controller)
    vessel_cli.vessel_controller(once=True)
    assert ("initialized" in events) is expected_warm
    assert ("processed" in events) is bool(sensors)
    assert events[-1] == "runtime_closed"
    assert "heartbeat_closed" in events

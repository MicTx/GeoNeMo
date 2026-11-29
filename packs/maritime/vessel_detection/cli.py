# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Admin commands of the maritime pack's vessel detection.

The maritime part registers these with the admin CLI (``geonemo-services vessel``).
"""

from __future__ import annotations

import os
import socket
from typing import Annotated

import typer


def _core():
    """The admin CLI's shared helpers, looked up when a command runs."""
    from geonemo.core import cli

    return cli


def vessel_controller(
    once: Annotated[bool, typer.Option(help="Process at most one vessel run.")] = False,
) -> None:
    """Reconcile durable vessel runs with private NeMo Platform GPU jobs."""
    import httpx

    from geonemo.core.heartbeats import start_component_heartbeat
    from geonemo.packs.maritime.client.vessel_detection import VesselSensor
    from geonemo.packs.sentinel.resolver import ManifestCollectionResolver
    from geonemo.tools.platform.sdk import create_sdk

    from .controller import ProductionVesselController
    from .jobs import SdkNeMoPlatformVesselJobsClient, VesselJobProfile
    from .runtime_profiles import S1_PROFILE, S2_PROFILE

    runtime = _core()._runtime()
    heartbeat = start_component_heartbeat(runtime, "vessel-controller")
    client = None
    jobs = None
    try:
        enabled = tuple(
            sensor
            for sensor in (VesselSensor.SENTINEL_1, VesselSensor.SENTINEL_2)
            if runtime.settings.vessel_sensor_enabled(sensor.value)
        )
        if not enabled:
            if once:
                _core()._emit({"status": "disabled", "enabled_sensors": []})
                return
            from geonemo.core.heartbeats import heartbeat_sleep

            while True:
                heartbeat_sleep(runtime, "vessel-controller", 60)
        if runtime.vessel_detection_store is None:
            raise RuntimeError("vessel detection is unavailable")
        images = {
            VesselSensor.SENTINEL_1: runtime.settings.vessel_s1_worker_image,
            VesselSensor.SENTINEL_2: runtime.settings.vessel_s2_worker_image,
        }
        if any(not images[sensor] for sensor in enabled):
            raise RuntimeError("enabled vessel sensor has no digest-pinned worker image")
        token = (
            runtime.settings.vessel_platform_api_key.get_secret_value()
            if runtime.settings.vessel_platform_api_key
            else None
        )
        headers = {"Authorization": f"Bearer {token}"} if token else None
        client = httpx.Client(timeout=30, headers=headers, follow_redirects=False)
        sdk = create_sdk(
            base_url=runtime.settings.vessel_platform_endpoint,
            workspace=runtime.settings.vessel_platform_workspace,
            access_token=token,
            timeout_seconds=30,
            http_client=client,
        )
        profiles = {
            sensor: VesselJobProfile(
                sensor=sensor,
                name=S1_PROFILE if sensor is VesselSensor.SENTINEL_1 else S2_PROFILE,
                image=str(images[sensor]),
                timeout_seconds=runtime.settings.vessel_worker_timeout_seconds,
            )
            for sensor in enabled
        }
        jobs = SdkNeMoPlatformVesselJobsClient(
            sdk=sdk,
            native_client=client,
            endpoint=runtime.settings.vessel_platform_endpoint,
            workspace=runtime.settings.vessel_platform_workspace,
            staging_root=runtime.settings.vessel_job_staging_root,
            profiles=profiles,
        )
        if VesselSensor.SENTINEL_2 in enabled and runtime.settings.vessel_s2_warm_worker_enabled:
            from .warm_jobs import InitializedS2JobsClient

            jobs = InitializedS2JobsClient(jobs)
            jobs.initialize()
        controller = ProductionVesselController(
            runtime.vessel_detection_store,
            ManifestCollectionResolver(runtime),
            jobs,
            worker_id=f"{socket.gethostname()}-{os.getpid()}",
            enabled_sensors=enabled,
            lease_seconds=runtime.settings.vessel_controller_lease_seconds,
            max_attempts=runtime.settings.vessel_controller_max_attempts,
            error_reporter=runtime.error_reporter,
        )
        if once:
            _core()._emit(controller.process_once())
        else:
            controller.run_forever(poll_seconds=runtime.settings.vessel_controller_poll_seconds)
    finally:
        heartbeat.close()
        if jobs is not None:
            jobs.close()
        elif client is not None:
            client.close()
        runtime.close()


def _store(settings):
    from .postgres_store import PostgresVesselDetectionStore

    return PostgresVesselDetectionStore(settings.resolve_tools_migration_database_url())


def ensure_schema(settings) -> None:
    _store(settings).ensure_schema()


def verify_schema(settings) -> None:
    _store(settings).verify_schema()


def register_cli(cli) -> None:
    group = cli.group("vessel", help="Operate private vessel detection workers.")
    group.command("controller")(vessel_controller)
    cli.add_migration("tools", 50, ensure=ensure_schema, verify=verify_schema)

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The maritime pack's part: vessel detection and Ship visualizations.

Core loads this module from the parts list (``geonemo_services.parts``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

# The pack's GKB extension schemas (Ship v4) and the manifest that pins them (P68).
SCHEMAS = Path(__file__).resolve().parents[1] / "schemas"


def attach_ship_visualizations(runtime: Any) -> None:
    from geonemo.packs.maritime.gkb.ship_visualization import ShipVisualizationService

    runtime.ship_visualizations = ShipVisualizationService(runtime)


def attach_vessel_detection(runtime: Any) -> None:
    if not runtime.settings.vessel_detection_enabled or not (
        runtime.settings.vessel_detection_s1_enabled or runtime.settings.vessel_detection_s2_enabled
    ):
        return
    try:
        from geonemo.packs.sentinel.resolver import (
            ManifestCollectionResolver,
            StaticCollectionResolver,
        )
        from geonemo.tools.platform_jobs import PlatformJobCapabilities

        from .controller import VesselDetectionController
        from .memory import MemoryVesselDetectionStore
        from .postgres_store import PostgresVesselDetectionStore
        from .worker import DeterministicVesselWorker

        if runtime.settings.vessel_detection_development_mode:
            settings = runtime.settings
            # The agent service's settings are loaded only where its part is; the toolkit's
            # API process knows agents run when it forwards to the agent service (#95).
            if getattr(settings, "agents_enabled", False) or "agent-service" in (
                getattr(settings, "api_service_endpoints", None) or {}
            ):
                # Managed controllers and the API must see the same fixture
                # results, with the catalog's actual checksummed provenance.
                store = PostgresVesselDetectionStore(runtime.settings.resolve_tools_database_url())
                store.verify_schema()
                resolver = ManifestCollectionResolver(runtime)
            else:
                store = MemoryVesselDetectionStore()
                resolver = StaticCollectionResolver()
            runtime.vessel_detection_controller = VesselDetectionController(
                store,
                resolver,
                DeterministicVesselWorker(),
                asynchronous=True,
            )
        else:
            store = PostgresVesselDetectionStore(runtime.settings.resolve_tools_database_url())
            store.verify_schema()
        runtime.vessel_detection_store = store
        from .visual_report import VesselVisualReportService

        runtime.vessel_visual_reports = VesselVisualReportService(runtime)
        runtime.vessel_job_capabilities = PlatformJobCapabilities.from_file(
            runtime.settings.vessel_platform_job_capabilities_file,
            gpu_counts={"vessel": 1},  # one GPU per vessel worker (decision P134)
        )
        # Production controllers and GPU workers run out of process. The API only
        # persists queued work when development mode is disabled.
    except Exception as exc:  # noqa: BLE001 - readiness reports unavailable domain
        runtime.vessel_detection_store = None
        runtime.vessel_detection_controller = None
        runtime.vessel_job_capabilities = None
        runtime.vessel_visual_reports = None
        runtime.error_reporter.capture(
            exc,
            component="vessel-detection",
            operation="runtime:store",
        )


def _ship_visualization_router():
    from geonemo.packs.maritime.api.ship_visualization import router

    return router


def _vessel_detection_router():
    from geonemo.packs.maritime.api.vessel_detection import router

    return router


def _validate_ship_extensions(extensions) -> None:
    from geonemo.packs.maritime.client.ship import validate_ship_extensions

    validate_ship_extensions(extensions)


def _register_cli(cli) -> None:
    from .cli import register_cli

    register_cli(cli)


def _verify_ship_assets(gkb_root) -> None:
    from geonemo.packs.maritime.gkb.ship_assets import verify_retained

    verify_retained(gkb_root)


def _skip_ship_asset(parts) -> bool:
    from geonemo.packs.maritime.gkb.ship_assets import backup_skips

    return backup_skips(parts)


def _capability(runtime):
    from geonemo.client.discovery import ServiceCapability

    return ServiceCapability(
        name="vessel_detection",
        available=runtime.vessel_detection_store is not None,
        routes=(
            "/v1/vessel-detection/sentinel-1/runs",
            "/v1/vessel-detection/sentinel-2/runs",
            "/v1/vessel-detection/runs/{run_id}",
            "/v1/vessel-detection/runs/{run_id}/result",
            "/v1/vessel-detection/runs/{run_id}/cancel",
        ),
        description="Asynchronous single-product Sentinel vessel detection.",
    )


def _service_probes(runtime):
    from .status_probes import service_probes

    return service_probes(runtime)


def _settings():
    from .settings import VesselDetectionSettings

    return VesselDetectionSettings


def _workload_tools(request, runtime, principal, body):
    from .workload import workload_tools

    return workload_tools(request, runtime, principal, body)


def _publication_check(runtime, workload, artifact):
    from .publication import check_publication

    return check_publication(runtime, workload, artifact)


def _operation_state(runtime, operation, project_id, collections):
    from .workload import operation_state

    return operation_state(runtime, operation, project_id, collections)


def register(registry) -> None:
    registry.add_settings(_settings)
    # The runtime attributes this part owns (decision P132); the runtime closes the last three.
    registry.add_runtime_slots(
        "vessel_job_capabilities",
        "vessel_visual_reports",
        close=("ship_visualizations", "vessel_detection_store", "vessel_detection_controller"),
    )
    from geonemo.packs.maritime.client.ship import SHIP_NAMESPACES

    registry.add_gkb_extensions(SCHEMAS)
    registry.add_extension_validator(SHIP_NAMESPACES, _validate_ship_extensions)
    registry.add_gkb_operations("ship-assets", verify=_verify_ship_assets, skip=_skip_ship_asset)
    registry.add_cli(_register_cli)
    registry.on_runtime("knowledge", attach_ship_visualizations)
    registry.on_runtime("tools", attach_vessel_detection)
    registry.add_router(69, _ship_visualization_router)
    registry.add_router(70, _vessel_detection_router)
    registry.add_capability(100, _capability)
    registry.add_service_probes(140, _service_probes)
    # An agent's workload credential calls the pack's routes with the pack's tools, and its
    # durable tasks wait on the pack's runs and visualizations.
    registry.add_workload_routes(_workload_tools)
    registry.add_operation_states(("detection", "report", "visualization"), _operation_state)
    # What a durable task publishes about Ship detections matches their evidence (P213).
    registry.add_publication_check(
        _publication_check,
        # (geonemo.packs.maritime.client.ship.DETECTION and regional_evidence.NAMESPACE)
        extensions=("geonemo.ship-detection/", "geonemo.regional-ship-assessment/"),
    )

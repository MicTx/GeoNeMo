# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The order in which the parts that ship compose into core's discovery and status.

Moved from core/tests/test_parts.py and core/tests/test_health.py: these check the default
parts list as a whole, so they need every part on it and skip when one is missing (design
section 2.7).
"""

from __future__ import annotations

import importlib
from types import SimpleNamespace

import pytest

from geonemo.core import parts
from geonemo.core.api.health import runtime_service_probes
from test_parts import _status_runtime


def _every_default_part():
    # The parts this checkout's parts list names (deploy/development/parts.yaml).
    for name in parts.part_names()[0]:
        try:
            importlib.import_module(name)
        except ModuleNotFoundError:
            return False
    return True


pytestmark = pytest.mark.skipif(
    not _every_default_part(), reason="needs every part on the default parts list"
)


def test_parts_add_their_capabilities_and_probes_in_order():
    from geonemo.core.api.discovery import _capabilities
    from geonemo.core.api.health import runtime_service_probes

    runtime = _status_runtime(parts.load_parts())
    assert [capability.name for capability in _capabilities(runtime)] == [
        "gkb",
        "gkb_projection",
        "catalog",
        "media",
        "l1b_ortho",
        "console",
        "embedding",
        "retrieval",
        "telemetry",
        "status",
        "vessel_detection",
        "agent_service",
        "inference_connections",
        "mcp",
    ]
    probes = [probe.service_id for probe in runtime_service_probes(runtime)]
    assert probes[probes.index("health-monitor") :] == [
        "health-monitor",
        "telemetry-retention",
        "nemo-platform",
        "nemo-platform-jobs",
        "agent-controller",
        "vessel-tools-postgres",
        "vessel-platform",
        "vessel-platform-jobs",
        "vessel-controller",
        "phoenix",
    ]


def test_status_store_probes_do_not_need_the_monitoring_part():
    """Core owns status history and heartbeats (#92): the probes are on with or without it."""
    from geonemo.core.api.health import runtime_service_probes

    store_probes = {
        "telemetry-postgres",
        "health-monitor",
        "gkb-projection-worker",
        "gkb-maintenance",
        "agent-controller",
        "vessel-controller",
    }
    with_monitoring = _status_runtime(parts.load_parts())
    assert len(with_monitoring.parts.heartbeat_events) == 1
    without_monitoring = _status_runtime(
        parts.load_parts(
            (
                "geonemo.reference.orchestration.agent_service.part",
                "geonemo.packs.maritime.vessel_detection.part",
            )
        )
    )
    assert without_monitoring.parts.heartbeat_events == []
    for runtime in (with_monitoring, without_monitoring):
        enabled = {probe.service_id for probe in runtime_service_probes(runtime) if probe.enabled}
        assert store_probes <= enabled


def test_default_runtime_probe_registry_is_declarative_and_complete() -> None:
    touched: list[str] = []

    class Component:
        def ping(self):
            touched.append("ping")
            return True

    runtime = SimpleNamespace(
        settings=SimpleNamespace(
            gkb_projection_enabled=True,
            services_api_endpoint="http://services-api:8000",
            mcp_endpoint="http://services-mcp:8200",
            phoenix_endpoint="http://phoenix:6006",
            status_stale_after_seconds=180,
        ),
        status_store=Component(),
        telemetry_store=Component(),
        artifact_catalog=Component(),
        writer_lease=SimpleNamespace(),
        spatial_catalog=Component(),
        vector_store=Component(),
        repository=SimpleNamespace(catalog_orphan_count=lambda: 0),
    )

    probes = runtime_service_probes(runtime)

    assert touched == []
    assert {probe.service_id for probe in probes} == {
        "geonemo-services-api",
        "services-mcp",
        "telemetry-postgres",
        "gkb-postgres",
        "gkb-writer-set",
        "catalog-postgres",
        "embedding-retrieval",
        "retrieval-worker",
        "gkb-projection-worker",
        "gkb-maintenance",
        "health-monitor",
        "telemetry-retention",
        "nemo-platform",
        "nemo-platform-jobs",
        "agent-controller",
        "vessel-tools-postgres",
        "vessel-platform",
        "vessel-platform-jobs",
        "vessel-controller",
        "phoenix",
    }

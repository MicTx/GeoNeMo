# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the maritime pack registers with core (moved from core/tests/test_parts.py)."""

from __future__ import annotations

import pytest

from geonemo.core import parts


def test_the_maritime_part_checks_ship_extensions(monkeypatch):
    from geonemo.packs.maritime.client.ship import SHIP_NAMESPACES

    monkeypatch.delenv(parts.PARTS_ENV, raising=False)
    registry = parts.load_parts()
    checked = set().union(*(namespaces for namespaces, _ in registry.extension_validators))
    assert set(SHIP_NAMESPACES) <= checked


def test_the_maritime_part_owns_its_retained_gkb_assets(monkeypatch):
    from geonemo.packs.maritime.gkb.ship_assets import backup_skips

    monkeypatch.delenv(parts.PARTS_ENV, raising=False)
    registry = parts.load_parts()
    assert [entry.directory for entry in registry.gkb_operations] == ["ship-assets"]
    assert backup_skips(("report", ".lock"))
    assert backup_skips(("report", ".promotion-1", "tile.png"))
    assert not backup_skips(("report", "tile.png"))


def test_a_symlinked_retained_root_fails_verification(tmp_path):
    from geonemo.packs.maritime.gkb.ship_assets import verify_retained

    (tmp_path / "elsewhere").mkdir()
    (tmp_path / ".operations").mkdir()
    (tmp_path / ".operations" / "ship-assets").symlink_to(tmp_path / "elsewhere")
    with pytest.raises(ValueError, match="unsafe"):
        verify_retained(tmp_path)


def test_settings_compose_the_toolkit_and_the_loaded_parts(monkeypatch, tmp_path):
    from geonemo.core.config import compose_settings

    config = tmp_path / "services.yaml"
    config.write_text("vessel_reports: {max_candidates: 11}\nstatus: {stale_after_seconds: 99}\n")
    monkeypatch.setenv("GEONEMO_SERVICES_CONFIG", str(config))
    monkeypatch.setenv("GEONEMO_VESSEL_DETECTION_ENABLED", "true")

    # Core's settings with the toolkit tiers' (decision P131), and no part's.
    toolkit = compose_settings(parts.load_parts(()))
    assert not any(name.startswith(("vessel_", "clay_")) for name in toolkit.model_fields)
    assert toolkit().status_stale_after_seconds == 99

    maritime = compose_settings(parts.load_parts(("geonemo.packs.maritime.vessel_detection.part",)))
    settings = maritime()
    assert settings.vessel_detection_enabled is True
    assert settings.vessel_report_max_candidates == 11
    assert settings.status_stale_after_seconds == 99
    assert not hasattr(settings, "agents_enabled")


def test_the_vessel_and_ship_runtime_slots_are_the_maritime_parts():
    """The maritime part owns the vessel and Ship slots (decision P132)."""
    from dataclasses import fields

    from geonemo.core.config import Settings
    from geonemo.core.runtime import ServiceRuntime

    slots = {
        "vessel_detection_store",
        "vessel_detection_controller",
        "vessel_job_capabilities",
        "vessel_visual_reports",
        "ship_visualizations",
    }
    assert not {field.name for field in fields(ServiceRuntime)} & slots
    maritime = parts.load_parts(("geonemo.packs.maritime.vessel_detection.part",))
    assert slots <= set(maritime.runtime_slots)
    runtime = ServiceRuntime(settings=Settings(_env_file=None), config=None, parts=maritime)
    assert all(getattr(runtime, name) is None for name in slots)


def test_the_maritime_part_names_the_tools_for_its_routes_and_its_operations(monkeypatch):
    # The agent service names no maritime tool or operation: the pack registers both.
    from types import SimpleNamespace

    from fastapi import HTTPException

    monkeypatch.delenv(parts.PARTS_ENV, raising=False)
    registry = parts.load_parts(("geonemo.packs.maritime.vessel_detection.part",))
    assert set(registry.operation_states) == {"detection", "report", "visualization"}
    # Knowledge names the tools for the toolkit's routes first (decision P212).
    knowledge, tools = registry.workload_routes
    assert knowledge.__module__ == "geonemo.knowledge.part"
    runtime = SimpleNamespace(
        vessel_detection_store=SimpleNamespace(
            get_run=lambda key, project_id: SimpleNamespace(
                source=SimpleNamespace(collection="north")
            )
        )
    )
    principal = SimpleNamespace(grant={"collections": ["north"]})

    def request(method, path, **params):
        return SimpleNamespace(
            url=SimpleNamespace(path=path), method=method, headers={}, path_params=params
        )

    # Toolkit routes are the orchestration's to grant.
    assert tools(request("GET", "/v1/media/north/r1/visual"), runtime, principal, {}) is None
    assert (
        tools(request("GET", "/v1/gkb/artifacts/a/ship-visualization"), runtime, principal, {})
        is None
    )
    assert tools(
        request("POST", "/v1/vessel-detection/sentinel-1/runs"), runtime, principal, {}
    ) == {"sentinel_1_vessel_detection_start"}
    assert tools(
        request("GET", "/v1/vessel-detection/runs/run/result", run_id="run"), runtime, principal, {}
    ) == {"vessel_detection_get_result", "ship_finding_publish"}
    principal.grant["collections"] = ["south"]
    with pytest.raises(HTTPException, match="outside workload collections"):
        tools(request("GET", "/v1/vessel-detection/runs/run", run_id="run"), runtime, principal, {})

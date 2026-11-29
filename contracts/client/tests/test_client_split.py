# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The toolkit client attaches only toolkit areas; the old name rebuilds every area (P36).

The optional areas live in their parts (#99); their old names still resolve.
"""

import importlib
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

import geonemo.client as toolkit
import geonemo_services_client as compat


def _part_clients_installed() -> bool:
    """Whether every part's client is installed; the standalone toolkit has none (2.7)."""
    from geonemo.client import _moved

    for new in _moved.MOVED.values():
        try:
            if importlib.util.find_spec(new.rsplit(".", 1)[0]) is None:
                return False
        except ModuleNotFoundError:
            return False
    return True


needs_part_clients = pytest.mark.skipif(
    not _part_clients_installed(), reason="needs every part's client (design section 2.7)"
)

OPTIONAL_AREAS = (
    "inference",
    "agents",
    "agent_traces",
    "telemetry",
    "vessel_detection",
    "execution",
)


def test_the_toolkit_client_attaches_only_toolkit_areas():
    with toolkit.GeoNeMoClient("https://services.example.test") as client:
        assert not [area for area in OPTIONAL_AREAS if hasattr(client, area)]
        assert not hasattr(client.gkb, "ship_visualization")
    assert not {"TelemetryClient", "VesselDetectionClient", "AgentScopeV1"} & set(toolkit.__all__)


@needs_part_clients
def test_the_compatibility_client_rebuilds_every_area():
    with compat.GeoNemoServicesClient("https://services.example.test") as client:
        assert all(hasattr(client, area) for area in OPTIONAL_AREAS)
        assert client.telemetry.base_url == client.gkb.base_url
        assert client.gkb.ship_visualization
    assert compat.ServicesClient is compat.GeoNemoServicesClient
    assert compat.FakeGeoNemoServicesClient().telemetry
    for name in ("TelemetryClient", "VesselDetectionClient", "AgentScopeV1", "VesselSensor"):
        assert name in compat.__all__ and getattr(compat, name)


@needs_part_clients
def test_the_maritime_area_registers_the_ship_extension_budget():
    from geonemo.client._models import _large_extensions
    from geonemo.client.ship import SHIP_NAMESPACES

    assert [(label, namespaces) for label, namespaces, _ in _large_extensions()] == [
        ("Ship extensions", SHIP_NAMESPACES)
    ]


def test_the_compatibility_package_skips_a_missing_area(monkeypatch):
    real = importlib.import_module

    def absent(name, *args, **kwargs):
        if name == "geonemo.client.telemetry":
            raise ModuleNotFoundError(name, name=name)
        return real(name, *args, **kwargs)

    monkeypatch.setattr(compat.importlib, "import_module", absent)
    assert compat._optional("telemetry", "TelemetryClient") is None


@needs_part_clients
def test_the_compatibility_package_imports_an_optional_area_on_first_use():
    program = """
import sys
def areas():
    return {name for name in sys.modules if name.startswith("geonemo.client.")}
import geonemo.client, geonemo.client.models
toolkit = areas()
import geonemo_services_client
import geonemo_services_client.client, geonemo_services_client.fakes
import geonemo_services_client.gkb, geonemo_services_client.models
assert areas() == toolkit, sorted(areas() - toolkit)
from geonemo_services_client import TelemetryClient
assert areas() - toolkit == {"geonemo.client.telemetry"}
"""
    result = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@needs_part_clients
def test_old_submodule_paths_keep_the_names_that_moved():
    from geonemo_services_client.client import ServicesClient
    from geonemo_services_client.fakes import FakeGeoNeMoClient, FakeTelemetryClient
    from geonemo_services_client.gkb import GkbClient, GkbShipVisualization
    from geonemo_services_client.models import ArtifactDraft, ErrorRecord

    ship = importlib.import_module("geonemo.client.ship")
    assert GkbClient is toolkit.GkbClient and GkbShipVisualization is ship.GkbShipVisualization
    assert FakeGeoNeMoClient is toolkit.FakeGeoNeMoClient and FakeTelemetryClient
    assert ArtifactDraft is toolkit.ArtifactDraft and ErrorRecord
    assert ServicesClient is compat.GeoNemoServicesClient
    assert not hasattr(importlib.import_module("geonemo.client.gkb"), "GkbShipVisualization")


@needs_part_clients
def test_the_cli_takes_its_connection_commands_from_the_inference_area():
    from geonemo.client import cli

    areas = cli._command_areas()
    assert [area.__name__ for area in areas] == [
        "geonemo.reference.orchestration.agent_service.client.inference"
    ]
    assert areas[0].COMMANDS == {"gateways", "connections", "models"}


def test_the_toolkit_package_ships_only_toolkit_areas():
    from geonemo.client import _moved

    source = Path(toolkit.__file__).parent
    assert not [area for area in _moved.MOVED if (source / f"{area}.py").exists()]


@needs_part_clients
def test_old_area_names_resolve_to_the_parts_modules():
    from geonemo.client import _moved

    for area, new in _moved.MOVED.items():
        module = importlib.import_module(new)
        assert importlib.import_module(f"geonemo.client.{area}") is module
        assert importlib.import_module(f"geonemo_services_client.{area}") is module
        assert module.__spec__.name == new


def test_an_area_whose_part_is_absent_is_missing_under_its_old_name(monkeypatch):
    from geonemo.client import _moved

    monkeypatch.setitem(_moved.MOVED, "absent_area", "geonemo.packs.absent.client.area")
    assert importlib.util.find_spec("geonemo.client.absent_area") is None

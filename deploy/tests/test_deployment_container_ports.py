# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deployment port ownership tolerates disappearance and fails closed otherwise."""

import importlib.util
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "deployment_container_ports", ROOT / "deploy/production/deployment_container_ports.py"
)
ports = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ports)
FIRST = "1" * 64
SECOND = "2" * 64


def result(value=None, *, error=""):
    return SimpleNamespace(returncode=int(bool(error)), stdout=json.dumps(value), stderr=error)


def owner(container_id=SECOND, **changes):
    return {
        "id": container_id,
        "name": "/fixture",
        "project": "geonemo-services-production",
        "running": True,
        "ports": {"443/tcp": [{"HostIp": "0.0.0.0", "HostPort": "443"}]},
        **changes,
    }


def runner_with(inventories, inspections):
    calls = []
    inventories = iter(inventories)

    def run(command, **kwargs):
        calls.append(command)
        assert kwargs["capture_output"] and kwargs["text"]
        if command[1] == "ps":
            assert command == ["docker", "ps", "--quiet", "--no-trunc"] and kwargs["check"]
            inventory = next(inventories)
            if isinstance(inventory, Exception):
                raise inventory
            return SimpleNamespace(stdout="\n".join(inventory))
        assert command[:4] == ["docker", "inspect", "--format", ports.INSPECT_FORMAT]
        assert kwargs["check"] is False
        return inspections[command[-1]]

    return run, calls


def test_disappearing_container_requires_not_found_and_fresh_absence():
    run, calls = runner_with(
        [[FIRST, SECOND], [SECOND]],
        {FIRST: result(error=f"Error: No such object: {FIRST}\n"), SECOND: result(owner())},
    )
    captured = ports.snapshot(run)
    assert captured == [
        {
            "id": SECOND,
            "name": "/fixture",
            "project": "geonemo-services-production",
            "ports": ["443"],
        }
    ]
    assert [call[1] for call in calls] == ["ps", "inspect", "ps", "inspect"]
    assert "Config.Env" not in ports.INSPECT_FORMAT
    assert "{{json .}}" not in ports.INSPECT_FORMAT


@pytest.mark.parametrize(
    "message",
    ["permission denied", "cannot connect to Docker daemon", "Error: No such object: another-id"],
)
def test_non_not_found_inspection_errors_never_become_disappearance(message):
    run, calls = runner_with([[FIRST]], {FIRST: result(error=message)})
    with pytest.raises(RuntimeError, match="could not inspect"):
        ports.snapshot(run)
    assert [call[1] for call in calls] == ["ps", "inspect"]


def test_not_found_but_still_running_is_an_error():
    run, _ = runner_with(
        [[FIRST], [FIRST]], {FIRST: result(error=f"Error: No such object: {FIRST}")}
    )
    with pytest.raises(RuntimeError, match="could not inspect"):
        ports.snapshot(run)


def test_failing_fresh_inventory_cannot_admit_a_missing_container():
    run, _ = runner_with(
        [[FIRST], subprocess.CalledProcessError(1, ["docker", "ps"])],
        {FIRST: result(error=f"Error response from daemon: No such container: {FIRST}")},
    )
    with pytest.raises(subprocess.CalledProcessError):
        ports.snapshot(run)


def test_stopped_container_is_proven_not_to_own_running_ports():
    run, _ = runner_with([[FIRST]], {FIRST: result(owner(FIRST, running=False))})
    assert ports.snapshot(run) == []


@pytest.mark.parametrize(
    "changes",
    [
        {"id": SECOND},
        {"running": "true"},
        {"project": {}},
        {"ports": []},
        {"ports": {"443/tcp": "invalid"}},
        {"ports": {"443/tcp": [{"HostPort": "not-a-port"}]}},
        {"ports": {"443/tcp": [{"HostPort": "0"}]}},
    ],
)
def test_malformed_inspection_cannot_hide_ownership(changes):
    run, _ = runner_with([[FIRST]], {FIRST: result(owner(FIRST, **changes))})
    with pytest.raises(ValueError):
        ports.snapshot(run)


@pytest.mark.parametrize("project", ["agent-harness", "geonemo-services-production"])
def test_existing_approved_project_ownership_is_preserved(project):
    ports.check_conflicts([{"name": "/approved", "project": project, "ports": ["443"]}])


@pytest.mark.parametrize("port", sorted(ports.PROTECTED_PORTS))
def test_unrelated_published_port_still_blocks_deployment(port):
    with pytest.raises(ValueError, match=f"host port {port} is owned by unrelated container"):
        ports.check_conflicts([{"name": "/unrelated", "project": "other", "ports": [port]}])


def test_script_uses_checked_snapshot_and_retains_host_socket_probes():
    script = (ROOT / "deploy/production/deploy-production.sh").read_text()
    start = script.index(
        "container_ports=$(python3 deploy/production/deployment_container_ports.py)"
    )
    end = script.index("# Docker's bind syntax", start)
    preflight = script[start:end]
    assert "docker inspect" not in preflight
    assert '.project == "agent-harness" or .project == "geonemo-services-production"' in preflight
    assert "for target_port in 443 3000 8000 8200 18000 18200 13000" in preflight
    assert "--network host --user 0 --cap-drop ALL --cap-add NET_BIND_SERVICE" in preflight
    assert '"$target_port" || fail "replacement port $target_port is already in use"' in preflight


def test_unrelated_ports_are_not_reserved_by_the_service_topology():
    ports.check_conflicts([{"name": "/unrelated", "project": "other", "ports": ["6333", "6334"]}])
    assert {"443", "3000", "8000", "8200", "5432", "4000", "6006", "4317"} == ports.PROTECTED_PORTS

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Production activation rejects silent opt-out, permission drift and unsafe drains."""

import copy
import importlib.util
import json
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT / "deploy/production"))
import production_gpu_controls as controls  # noqa: E402
from live_services_rollout import RolloutError  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "gpu_acceptance", ROOT / "deploy/production/check-production-gpu-status.py"
)
acceptance = importlib.util.module_from_spec(spec)
spec.loader.exec_module(acceptance)


def test_reviewed_pool_has_five_physical_devices_and_all_authenticated_operators():
    settings = controls.launch_settings()
    assert len(json.loads(settings[controls.POOL])) == 5
    assert json.loads(settings[controls.OPERATORS]) == []
    assert settings[controls.ALL_OPERATORS] == "1"
    assert controls.activation_changes("services-api", {}, settings) == {
        controls.POOL, controls.OPERATORS, controls.ALL_OPERATORS,
    }


@pytest.mark.parametrize("key,value", [
    (controls.POOL, "[]"), (controls.POOL, '["GPU-extra"]'),
    (controls.ALL_OPERATORS, "0"), (controls.OPERATORS, '["someone-else"]'),
])
def test_initial_activation_cannot_weaken_the_reviewed_configuration(key, value):
    settings = controls.launch_settings()
    settings[key] = value
    with pytest.raises(ValueError, match="reviewed"):
        controls.activation_changes("services-api", {}, settings)


def test_initial_activation_cannot_override_a_previously_selected_pool():
    with pytest.raises(ValueError, match="separate reviewed"):
        controls.activation_changes("services-api", {controls.POOL: '["GPU-old"]'},
                                    controls.launch_settings())


def status():
    return {"revision": 3, "applied_revision": 3, "can_manage": False, "observed_at": time.time(),
            "gpus": [{"uuid": u, "selected": True, "enabled": False, "present": True}
                     for u in json.loads(controls.launch_settings()[controls.POOL])]}


def test_acceptance_preserves_disabled_choices_and_requires_the_complete_pool():
    payload = status()
    acceptance.check(payload)
    for change in ("missing", "unapplied", "privileged", "absent", "stale", "initially-disabled"):
        bad = copy.deepcopy(payload)
        if change == "missing":
            bad["gpus"].pop()
        elif change == "unapplied":
            bad["applied_revision"] = 2
        elif change == "privileged":
            bad["can_manage"] = True
        elif change == "absent":
            bad["gpus"][0]["present"] = False
        elif change == "stale":
            bad["observed_at"] -= 100
        else:
            bad["revision"] = bad["applied_revision"] = 1
        with pytest.raises(ValueError):
            acceptance.check(bad)


def test_canaries_respect_independent_clay_and_allocator_switches():
    payload = status()
    assert acceptance.canary_plan(payload) == {"clay": False, "vessel": False}
    clay_uuid = controls.devices()["1"]
    for gpu in payload["gpus"]:
        gpu["enabled"] = gpu["uuid"] == clay_uuid
    assert acceptance.canary_plan(payload) == {"clay": True, "vessel": False}
    for gpu in payload["gpus"]:
        gpu["enabled"] = gpu["uuid"] != clay_uuid
    assert acceptance.canary_plan(payload) == {"clay": False, "vessel": True}


class DrainDocker:
    def __init__(self, counts, workers=()):
        self.counts = iter(counts)
        self.workers = iter(workers)
        self.commands = []

    def run(self, *args):
        self.commands.append(args)
        if controls.DRAIN_CHECK in args:
            return json.dumps(next(self.counts))
        if args == ("ps", "-q"):
            return next(self.workers)
        return ""

    def inspect(self, identity):
        return {"Name": "/geonemo-vsl-s2-retained", "HostConfig": {"DeviceRequests": [{}]}}


def inventory():
    return {u: int(i) for i, u in controls.devices().items()}


def test_activation_waits_for_work_and_natural_resident_exit_without_stopping_workers():
    docker = DrainDocker([{"vessels": 1}, {"vessels": 0}, {"vessels": 0}], ["worker", ""])
    controls.drain_legacy_workers(docker, "api", {"Id": "controller"}, inventory(),
                                  sleep=lambda _: None)
    mutations = [c for c in docker.commands if c[0] in {"stop", "start", "kill", "rm"}]
    assert mutations == [("stop", "controller")]


def test_activation_restores_controller_if_work_races_with_quiescence():
    docker = DrainDocker([{"vessels": 0}, {"vessels": 1}])
    with pytest.raises(RolloutError, match="started during"):
        controls.drain_legacy_workers(docker, "api", {"Id": "controller"}, inventory())
    assert docker.commands[-1] == ("start", "controller")


def test_activation_rejects_replaced_physical_gpu_before_stopping_anything():
    docker = DrainDocker([])
    with pytest.raises(RolloutError, match="physical inventory"):
        controls.drain_legacy_workers(docker, "api", {"Id": "controller"}, {})
    assert docker.commands == []


@pytest.mark.parametrize("media", [False, True])
def test_worker_transition_checks_images_identity_and_storage_before_quiescing(media):
    settings = {
        **controls.launch_settings(),
        controls.WORKER: "registry.test/s2@sha256:" + "a" * 64,
        "GEONEMO_CLAY_GPU_UUID": controls.devices()["1"],
        "PRIVATE_SETTING": "retained",
    }
    config = {"services": {"vessel-controller": {"environment": settings,
              "volumes": [{"type": "volume", "source": "jobs", "target": "/jobs"}]}},
              "volumes": {"jobs": {"name": "production-jobs"}}}
    vessel = {"Id": "controller", "Config": {
        "Env": ["PRIVATE_SETTING=retained"],
        "Labels": {"com.docker.compose.service": "vessel-controller"},
    }, "Mounts": [{"Destination": "/jobs", "Name": "production-jobs", "RW": True}]}
    api = {"Id": "api", "Config": {"Labels": {"com.docker.compose.service": "services-api"}}}
    if media:
        config["services"]["vessel-controller"]["volumes"].append({
            "type": "bind", "source": "/storage", "target": "/storage", "read_only": True,
        })
        vessel["Mounts"].append({
            "Type": "bind", "Source": "/storage", "Destination": "/storage", "RW": False,
        })

    class Docker(DrainDocker):
        def run(self, *args, input=None):
            return super().run(*args)

    docker = Docker([{"vessels": 0, "clay": 0}] * 2, [""])
    controls.prepare_workers(config, docker, [vessel, api], inventory(), {})
    stop = docker.commands.index(("stop", "controller"))
    assert any(c[0] == "run" and settings[controls.WORKER] in c for c in docker.commands[:stop])
    assert not any(c[:3] == ("exec", "-i", "api") for c in docker.commands[:stop])
    for changed in ("PRIVATE_SETTING", "storage", *(["media-permissions"] if media else [])):
        bad = copy.deepcopy(config)
        if changed == "storage":
            bad["volumes"]["jobs"]["name"] = "unrelated-jobs"
        elif changed == "media-permissions":
            bad["services"]["vessel-controller"]["volumes"][-1]["read_only"] = False
        else:
            bad["services"]["vessel-controller"]["environment"][changed] = "changed"
        untouched = Docker([])
        with pytest.raises(RolloutError, match="unrelated|storage"):
            controls.prepare_workers(bad, untouched, [vessel, api], inventory(), {})
        assert untouched.commands == []


class TerminalDocker:
    def __init__(self, *, status="error", state="created", started=False):
        self.commands = []
        self.changed = False
        self.job = {"name": "geonemo-vsl-s2-" + "a" * 32 + "-1", "workspace": "default",
                    "attempt_id": "attempt", "status": status}
        self.row = {"Id": "artifact", "State": {"Status": state, "Running": state == "running",
                    "StartedAt": "2026-10-12T00:00:00Z" if started else "0001-01-01T00:00:00Z"},
                    "Config": {"Labels": {
                        "nmp.nvidia.com/managed_by": "jobs-controller",
                        "nmp.nvidia.com/jobs_controller_instance_id": "owner",
                        "nmp.nvidia.com/job_step_name": "initialized-s2",
                        "nmp.nvidia.com/job_workspace_id": "default",
                        "nmp.nvidia.com/job_id": self.job["name"],
                        "nmp.nvidia.com/job_attempt_id": "attempt",
                    }}}

    def inspect(self, identity):
        return copy.deepcopy(self.row)

    def run(self, *args):
        self.commands.append(args)
        if args[0] == "ps":
            return "artifact"
        if controls.TERMINAL_JOB_PROBE in args:
            result = json.dumps(self.job)
            if self.changed:
                self.row["State"]["Status"] = "running"
            return result
        if args[0] == "exec":
            return "owner"
        return ""


def test_terminal_never_started_artifact_is_retired_without_force_or_volume_deletion(monkeypatch):
    monkeypatch.setenv("GEONEMO_DEPLOYMENT_LOCKED", "1")
    docker = TerminalDocker()
    result = controls.retire_terminal_created_workers(docker, {"Id": "platform"})
    assert result == [{"container_id": "artifact", "job": docker.job["name"], "status": "error"}]
    assert docker.commands[-1] == ("rm", "artifact")


@pytest.mark.parametrize("change", [
    "running", "paused", "started", "active-job", "wrong-attempt", "foreign-owner",
    "foreign-workspace", "unrelated-job",
])
def test_retirement_cannot_touch_live_pending_or_foreign_work(monkeypatch, change):
    monkeypatch.setenv("GEONEMO_DEPLOYMENT_LOCKED", "1")
    docker = TerminalDocker()
    if change in {"running", "paused"}:
        docker.row["State"]["Status"] = change
    elif change == "started":
        docker.row["State"]["StartedAt"] = "2026-10-12T00:00:00Z"
    elif change == "active-job":
        docker.job["status"] = "active"
    elif change == "wrong-attempt":
        docker.job["attempt_id"] = "another-attempt"
    else:
        key, value = {
            "foreign-owner": ("jobs_controller_instance_id", "foreign"),
            "foreign-workspace": ("job_workspace_id", "foreign"),
            "unrelated-job": ("job_id", "unrelated"),
        }[change]
        docker.row["Config"]["Labels"]["nmp.nvidia.com/" + key] = value
    assert controls.retire_terminal_created_workers(docker, {"Id": "platform"}) == []
    assert not any(c[0] == "rm" for c in docker.commands)


def test_retirement_requires_lease_and_rejects_state_races(monkeypatch):
    docker = TerminalDocker()
    monkeypatch.delenv("GEONEMO_DEPLOYMENT_LOCKED", raising=False)
    with pytest.raises(RolloutError, match="lease"):
        controls.retire_terminal_created_workers(docker, {"Id": "platform"})
    assert docker.commands == []
    monkeypatch.setenv("GEONEMO_DEPLOYMENT_LOCKED", "1")
    docker.changed = True
    with pytest.raises(RolloutError, match="changed during"):
        controls.retire_terminal_created_workers(docker, {"Id": "platform"})
    assert not any(c[0] == "rm" for c in docker.commands)


def test_programs_for_the_live_container_use_names_the_previous_release_has():
    """The drain checks run inside the live API container, the previous release during a deploy.

    That release may predate the server split, so these programs import only the old
    geonemo_services names, which every release has until the alias goes (decisions P63, P71).
    """
    import ast

    sys.path.insert(0, str(ROOT / "deploy/production"))
    import clay_production

    for program in (controls.DRAIN_CHECK, clay_production.PAUSE_JOBS):
        for node in ast.walk(ast.parse(program)):
            if isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            elif isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            else:
                continue
            for name in names:
                assert name.split(".")[0] != "geonemo", name


@pytest.mark.parametrize(
    "content",
    [
        None,
        "not json",
        "{}",
        '{"6": "GPU-00000000-0000-0000-0000-000000000006"}',
        # Activation and the canary read device 1; every reviewed index must be present.
        '{"2": "GPU-00000000-0000-0000-0000-000000000002"}',
        '{"1": "GPU-short"}',
        '{"1": "GPU-00000000-0000-0000-0000-000000000001", '
        '"2": "GPU-00000000-0000-0000-0000-000000000001"}',
    ],
)
def test_devices_come_only_from_a_valid_deployment_file(monkeypatch, tmp_path, content):
    path = tmp_path / "devices.json"
    if content is not None:
        path.write_text(content)
    monkeypatch.setenv(controls.DEVICES, str(path))
    with pytest.raises(ValueError):
        controls.launch_settings()
    monkeypatch.delenv(controls.DEVICES)
    with pytest.raises(ValueError, match=controls.DEVICES):
        controls.devices()


def test_the_example_device_file_is_valid_and_not_real(monkeypatch):
    example = ROOT / "deploy/production/gpu-devices.example.json"
    monkeypatch.setenv(controls.DEVICES, str(example))
    assert set(controls.devices()) == set("12345")
    assert all(uuid.startswith("GPU-00000000-0000-") for uuid in controls.devices().values())

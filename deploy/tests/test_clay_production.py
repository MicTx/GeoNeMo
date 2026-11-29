# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Guard real GPU admission, private routing and narrow deployment transitions offline."""

from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

import pytest
import yaml

from deploy_parts import needs, require
from test_shared_retrieval_admin import shared_admin as shared_admin_fixture

shared_admin = shared_admin_fixture

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT / "deploy/production"))
spec = importlib.util.spec_from_file_location(
    "clay_production", ROOT / "deploy/production/clay_production.py"
)
clay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(clay)
UUID = "GPU-00000000-0000-0000-0000-000000000001"
# The Clay pack's production overlay, which clay_production.py deploys. The tests that read
# it skip when the pack is not here.
CLAY = "packs/clay"
CLAY_OVERLAY = ROOT / CLAY / "compose/production.yml"


def config():
    require(CLAY)
    s = yaml.safe_load(CLAY_OVERLAY.read_text())["services"]
    for role in ("clay", "local-gateway"):
        s[role]["image"] = "registry.test/" + role + "@sha256:" + "a" * 64
        s[role]["networks"] = {"backend": {}}
    s["clay"]["volumes"][0]["source"] = "/weights/clay.ckpt"
    s["clay"]["deploy"]["resources"]["reservations"]["devices"][0]["device_ids"] = [UUID]
    s["nemo-platform"]["environment"][clay.RESERVED] = json.dumps([UUID])
    for role in ("services-api", "services-mcp", "local-gateway"):
        s[role]["environment"]["GEONEMO_CLAY_GATEWAY_API_KEY"] = "private-fixture-key"
    s["services-api"]["environment"]["GEONEMO_AUTH_ENABLED"] = "1"
    for role in ("services-api", "services-mcp"):
        s[role]["environment"]["GEONEMO_MCP_DELEGATION_KEY"] = "delegation-fixture"
    for role in ("services-api", "services-mcp", "nemo-platform"):
        s[role]["image"] = "registry.test/" + role + "@sha256:" + "b" * 64
    return {"name": clay.PROJECT, "services": s}


def workload(ids, *, count=0, role="agent", project="other"):
    return {
        "Id": role,
        "State": {"Running": True, "Status": "running"},
        "Config": {
            "Labels": {"com.docker.compose.service": role, "com.docker.compose.project": project},
            "Env": [],
        },
        "HostConfig": {"DeviceRequests": [{"DeviceIDs": ids, "Count": count}]},
    }


@pytest.mark.parametrize(
    "change",
    [
        "port",
        "gpu",
        "reservation",
        "auth",
        "delegation-missing",
        "delegation-mismatch",
        "disabled",
        "image",
    ],
)
def test_bad_backend_configuration_is_rejected_before_docker(change):
    model = config()
    if change == "port":
        model["services"]["local-gateway"]["ports"] = ["4000:4000"]
    if change == "gpu":
        model["services"]["clay"]["deploy"]["resources"]["reservations"]["devices"][0][
            "device_ids"
        ] = [UUID, "another"]
    if change == "reservation":
        model["services"]["nemo-platform"]["environment"][clay.RESERVED] = "[]"
    if change == "auth":
        model["services"]["services-api"]["environment"]["GEONEMO_AUTH_ENABLED"] = "0"
    if change == "delegation-missing":
        model["services"]["services-api"]["environment"].pop("GEONEMO_MCP_DELEGATION_KEY")
    if change == "delegation-mismatch":
        model["services"]["services-mcp"]["environment"]["GEONEMO_MCP_DELEGATION_KEY"] = "other"
    if change == "disabled":
        model["services"]["services-mcp"]["environment"]["GEONEMO_CLAY_ENABLED"] = "0"
    if change == "image":
        model["services"]["clay"]["image"] = "clay:latest"
    with pytest.raises(clay.RolloutError):
        clay.configured_gpu(model)


def test_authenticated_mcp_proxy_needs_delegation_not_api_auth_flag():
    model = config()
    assert "GEONEMO_AUTH_ENABLED" not in model["services"]["services-mcp"]["environment"]
    assert clay.configured_gpu(model) == UUID


@needs(CLAY)
def test_private_overlay_preserves_existing_public_identity():
    overlay = yaml.safe_load(CLAY_OVERLAY.read_text())
    assert "GEONEMO_AUTH_ENABLED" not in overlay["services"]["services-api"]["environment"]
    for settings in overlay["services"].values():
        assert not settings.get("ports") and not settings.get("build")
        assert not any(k.startswith("GEONEMO_PUBLIC_") for k in settings.get("environment", {}))


@needs(CLAY)
def test_private_gateway_route_is_strict_and_never_retried():
    gateway_config = ROOT / "packs/clay/configs/clay-gateway-production.yaml"
    gateway = yaml.safe_load(gateway_config.read_text())
    assert len(gateway["routes"]) == 1
    route = gateway["routes"][0]
    assert route["matches"] == [
        {"path": {"exact": "/clay/v2/models/clay_s2/infer"}, "method": "POST"}
    ]
    assert route["policies"]["apiKey"]["mode"] == "strict"
    assert route["policies"]["retry"] == {"attempts": 1, "codes": []}


def test_rollback_keeps_backend_for_retained_enabled_agents():
    class Docker:
        def containers(self):
            row = workload([], role="services-api", project=clay.PROJECT)
            row["Config"]["Env"] = ["GEONEMO_CLAY_ENABLED=1"]
            return [row]

        def compose(self, *args):
            pytest.fail("must not stop admitted workloads' backend")

    with pytest.raises(clay.RolloutError, match="retire Clay-enabled"):
        clay.rollback_backends(config(), Docker(), {})


def test_platform_cutover_rejects_unrelated_config_change():
    model = config()
    model["services"]["nemo-platform"]["environment"]["UNRELATED"] = "changed"
    with pytest.raises(clay.RolloutError, match="unrelated Platform"):
        clay.platform_baseline(model, {"Config": {"Env": []}})


def test_reviewed_gpu_activation_baseline_retains_old_pool_and_worker_image():
    from production_gpu_controls import POOL, WORKER, launch_settings

    model = config()
    model["services"]["nemo-platform"]["environment"][POOL] = launch_settings()[POOL]
    model["services"]["nemo-platform"]["environment"][WORKER] = (
        "registry.test/current-worker@sha256:" + "f" * 64
    )
    old = {
        "Image": "sha256:" + "a" * 64,
        "Config": {"Env": [POOL + "="]},
        "HostConfig": {"Runtime": "nvidia"},
    }
    baseline = clay.platform_baseline(model, old, gpu_activation=True)
    assert baseline["services"]["nemo-platform"]["environment"] == {POOL: ""}
    assert baseline["services"]["nemo-platform"]["runtime"] == "nvidia"


def test_receipt_is_private_and_cannot_overwrite_existing_baseline(tmp_path):
    path = tmp_path / "receipt.json"
    clay.save_private(path, {"baseline": "private"})
    assert path.stat().st_mode & 0o777 == 0o600
    with pytest.raises(FileExistsError):
        clay.save_private(path, {})


def test_unexpected_failure_reports_location_without_secret_values():
    try:
        raise KeyError("private-provider-credential")
    except KeyError as error:
        detail = clay.safe_failure_location(error)
    assert detail.startswith("KeyError at test_clay_production.py:")
    assert "private-provider-credential" not in detail


class BackendDocker:
    def __init__(self, model, *, claim_after_stop=False, exclusion_fails=False):
        self.model = model
        self.rows = [workload([], count=-1, role="nemo-platform", project=clay.PROJECT)]
        self.rows[0]["Image"] = "sha256:" + "c" * 64
        self.rows[0]["Config"]["Env"] = []
        self.commands = []
        self.claim_after_stop = claim_after_stop
        self.exclusion_fails = exclusion_fails

    def containers(self):
        return copy.deepcopy(self.rows)

    def volume(self, image, program, **kwargs):
        self.commands.append(("volume", program))
        return "{}" if program == clay.READ_FILE else ""

    def run(self, *args):
        self.commands.append(args)
        if args[:2] == ("image", "inspect") and "--format" in args:
            return getattr(self, "desired_image", self.rows[0]["Image"])
        if args == ("ps", "-aq"):
            return " ".join(row["Id"] for row in self.rows)
        if "--query-gpu=index,uuid" in args:
            return "1, " + UUID
        if args[0] == "start":
            self.rows[0]["State"]["Running"] = True
        if args[0] == "stop":
            self.rows[0]["State"]["Running"] = False
            if self.claim_after_stop:
                row = workload([UUID])
                row["Config"]["Labels"]["nmp.nvidia.com/job_step_id"] = "pending-job"
                self.rows.append(row)
        if "gpu_policy.physical_gpu_ids" in args[-1]:
            return "[1]" if self.exclusion_fails else "[]"
        return ""

    def inspect(self, identity):
        return next(row for row in self.rows if row["Id"] == identity)

    def compose(self, model, *args):
        self.commands.append(("compose", *args))
        if "nemo-platform" in args and "up" in args:
            self.rows[0]["State"]["Running"] = True
            self.rows[0]["Config"]["Env"] = [
                k + "=" + v for k, v in model["services"]["nemo-platform"]["environment"].items()
            ]


def test_inventory_failure_identifies_existing_gpu_access_before_mutation(monkeypatch, tmp_path):
    model = config()
    docker = BackendDocker(model)
    monkeypatch.setattr(clay, "validate_serving_config", lambda *a, **k: None)
    original = docker.run

    def run(*args):
        if "--query-gpu=index,uuid" in args:
            raise clay.RolloutError("Docker exec failed (exit 255)")
        return original(*args)

    monkeypatch.setattr(docker, "run", run)
    with pytest.raises(clay.RolloutError, match="physical GPU inventory.*exit 255.*cutover"):
        clay.prepare(model, docker, tmp_path / "receipt.json", activation=True)
    assert not (tmp_path / "receipt.json").exists()
    assert not any(c[0] in {"stop", "start", "compose", "rm", "kill"} for c in docker.commands)


@pytest.mark.parametrize("failure", ["exclusion", "readiness"])
def test_failed_activation_restores_controller_without_touching_workers(
    monkeypatch, tmp_path, failure
):
    model = config()
    monkeypatch.setenv("CI_JOB_ID", "1234")
    monkeypatch.setattr(clay, "validate_serving_config", lambda *a, **k: None)

    def wait(*args):
        if failure == "readiness":
            raise clay.RolloutError("worker unavailable")

    monkeypatch.setattr(clay, "wait_backend", wait)
    docker = BackendDocker(model, exclusion_fails=failure == "exclusion")
    with pytest.raises(clay.RolloutError):
        clay.prepare(model, docker, tmp_path / "receipt.json", activation=True)
    assert docker.rows[0]["State"]["Running"]
    assert docker.rows[0]["Config"]["Env"] == []
    assert not any(command[0] in {"rm", "kill"} for command in docker.commands)
    assert not any(
        command[0] == "stop" and command[1] != "nemo-platform" for command in docker.commands
    )


@pytest.mark.parametrize("physical_index", [0, 6, 7])
def test_disallowed_physical_gpu_rejected_before_mutations(monkeypatch, tmp_path, physical_index):
    model = config()
    monkeypatch.setattr(clay, "validate_serving_config", lambda *a, **k: None)
    docker = BackendDocker(model)
    run = docker.run

    def inventory(*args):
        if "--query-gpu=index,uuid" in args:
            return f"{physical_index}, {UUID}"
        return run(*args)

    monkeypatch.setattr(docker, "run", inventory)
    with pytest.raises(clay.RolloutError, match="physical GPU 1 through 5"):
        clay.prepare(model, docker, tmp_path / "receipt.json", activation=True)
    assert not any(c[0] in {"stop", "compose"} for c in docker.commands)


def test_first_reservation_requires_activation_and_no_mutations(monkeypatch, tmp_path):
    model = config()
    monkeypatch.setattr(clay, "validate_serving_config", lambda *a, **k: None)
    docker = BackendDocker(model)
    with pytest.raises(clay.RolloutError, match="explicit reviewed activation"):
        clay.prepare(model, docker, tmp_path / "receipt.json")
    assert not any(c[0] in {"stop", "compose"} for c in docker.commands)


def test_failed_routine_backend_update_restores_previous_images(monkeypatch, tmp_path):
    model = config()
    monkeypatch.setenv("CI_JOB_ID", "1235")
    monkeypatch.setattr(clay, "validate_serving_config", lambda *a, **k: None)
    docker = BackendDocker(model)
    docker.rows[0]["Config"]["Env"] = [clay.RESERVED + "=" + json.dumps([UUID])]
    for role in ("clay", "local-gateway"):
        row = workload([], role=role, project=clay.PROJECT)
        row["Image"] = "sha256:" + "d" * 64
        docker.rows.append(row)

    def wait(*args):
        raise clay.RolloutError("new backend unavailable")

    monkeypatch.setattr(clay, "wait_backend", wait)
    with pytest.raises(clay.RolloutError):
        clay.prepare(model, docker, tmp_path / "receipt.json")
    receipt = json.loads((tmp_path / "receipt.json").read_text())
    assert set(receipt["previous_backends"]["services"]) == {"clay", "local-gateway"}
    assert not receipt["reservation_changed"]
    assert docker.commands[-1] == ("compose", "up", "-d", "--no-deps", "--wait")
    assert not any(c[0] == "stop" for c in docker.commands)


def test_legacy_platform_rollback_waits_for_gpu_job_leases():
    class Docker:
        def run(self, *args):
            return "active-job"

        def inspect(self, identity):
            row = workload(["0"])
            row["Config"]["Labels"]["nmp.nvidia.com/job_step_id"] = "existing-step"
            return row

        def compose(self, *args):
            pytest.fail("legacy controller must not lose existing GPU-job leases")

    baseline = {"services": {"nemo-platform": {"environment": {}}}}
    with pytest.raises(clay.RolloutError, match="GPU jobs drain"):
        clay.restore_platform(Docker(), baseline)


def test_reserved_device_claims_are_rejected_before_controller_mutation(monkeypatch, tmp_path):
    docker = BackendDocker(config())
    for identity in ("one", "two"):
        row = workload([UUID])
        row["Id"] = identity
        row["Config"]["Labels"]["nmp.nvidia.com/job_step_id"] = identity
        row["State"]["Status"] = "running"
        docker.rows.append(row)
    monkeypatch.setattr(clay, "validate_serving_config", lambda *a, **k: None)
    with pytest.raises(clay.RolloutError, match="cannot be safely restored"):
        clay.prepare(config(), docker, tmp_path / "receipt.json", activation=True)
    assert not any(c[0] in {"stop", "compose"} for c in docker.commands)


def test_narrow_activation_does_not_allow_unrelated_credentials():
    import live_services_rollout as rollout

    roles = {*rollout.ROLES, "postgres", "phoenix", "nemo-platform"}
    model = {"name": clay.PROJECT, "services": {}, "volumes": {}}
    rows = []
    for role in roles:
        env = {"GEONEMO_GKB_WRITER_SET_ID": "production"} if role == "services-api" else {}
        model["services"][role] = {"environment": dict(env)}
        row = workload([], role=role, project=clay.PROJECT)
        row["Config"]["Env"] = [f"{k}={v}" for k, v in env.items()]
        rows.append(row)
    for role in {"services-api", "services-mcp"}:
        model["services"][role]["environment"].update(
            GEONEMO_CLAY_ENABLED="1", GEONEMO_CLAY_GATEWAY_API_KEY="internal-key"
        )
    model["services"]["nemo-platform"]["environment"][clay.RESERVED] = json.dumps([UUID])
    rollout.validate_serving_config(model, rows, clay_activation=True)
    with pytest.raises(rollout.RolloutError, match="configuration changed"):
        rollout.validate_serving_config(model, rows)
    model["services"]["services-api"]["environment"]["GEONEMO_OIDC_CLIENT_SECRET"] = "different"
    with pytest.raises(rollout.RolloutError, match="configuration changed"):
        rollout.validate_serving_config(model, rows, clay_activation=True)


@pytest.mark.parametrize("state", ["running", "created", "paused", "exited"])
@pytest.mark.parametrize("ids,count", [([], -1), ([UUID], 0), (["1"], 0)])
def test_activation_allows_external_gpu_sharing(monkeypatch, tmp_path, state, ids, count):
    model = config()
    monkeypatch.setenv("CI_JOB_ID", "1236")
    monkeypatch.setattr(clay, "validate_serving_config", lambda *a, **k: None)
    monkeypatch.setattr(clay, "wait_backend", lambda *a: None)
    docker = BackendDocker(model)
    external = workload(ids, count=count, role="development-container")
    external["State"] = {"Status": state, "Running": state == "running"}
    docker.rows.append(external)
    clay.prepare(model, docker, tmp_path / "receipt.json", activation=True)
    assert docker.commands[-1] == (
        "compose",
        "up",
        "-d",
        "--no-deps",
        "--wait",
        "clay",
        "local-gateway",
    )
    assert external["State"]["Status"] == state
    assert not any("--query-compute-apps=gpu_uuid,pid" in c for c in docker.commands)
    assert not any(c[0] == "stop" and c[1] != "nemo-platform" for c in docker.commands)


def test_new_lease_before_replacement_restores_original_and_preserves_worker(monkeypatch, tmp_path):
    model = config()
    monkeypatch.setenv("CI_JOB_ID", "1237")
    monkeypatch.setattr(clay, "validate_serving_config", lambda *a, **k: None)
    docker = BackendDocker(model, claim_after_stop=True)
    with pytest.raises(clay.RolloutError, match="cannot be safely restored"):
        clay.prepare(model, docker, tmp_path / "receipt.json", activation=True)
    assert docker.rows[0]["State"]["Running"]
    assert docker.rows[1]["State"]["Running"]
    assert not any(c[0] == "compose" and "clay" in c for c in docker.commands)
    assert not any(c[0] == "stop" and c[1] != "nemo-platform" for c in docker.commands)


def test_shared_other_device_leases_do_not_prevent_clay_cutover(monkeypatch, tmp_path):
    model = config()
    monkeypatch.setenv("CI_JOB_ID", "1238")
    monkeypatch.setattr(clay, "validate_serving_config", lambda *a, **k: None)
    monkeypatch.setattr(clay, "wait_backend", lambda *a: None)
    docker = BackendDocker(model)
    for identity, state in (("running-owner", "running"), ("pending-owner", "created")):
        row = workload(["0"])
        row["Id"] = identity
        row["Config"]["Labels"]["nmp.nvidia.com/job_step_id"] = identity
        row["State"] = {"Status": state, "Running": state == "running"}
        docker.rows.append(row)
    run = docker.run

    def inventory(*args):
        if "--query-gpu=index,uuid" in args:
            return "0, GPU-existing\n1, " + UUID
        return run(*args)

    monkeypatch.setattr(docker, "run", inventory)
    clay.prepare(model, docker, tmp_path / "receipt.json", activation=True)
    assert docker.rows[1]["State"]["Status"] == "running"
    assert docker.rows[2]["State"]["Status"] == "created"
    assert not any(c[0] in {"rm", "kill"} for c in docker.commands)
    assert not any(c[0] == "stop" and c[1] != "nemo-platform" for c in docker.commands)


@pytest.mark.parametrize(
    "dependencies",
    [
        {"vessel-storage-init": {"condition": "service_completed_successfully"}},
        ["vessel-storage-init"],
    ],
)
def test_private_backend_subset_removes_omitted_dependencies(dependencies):
    model = config()
    model["services"]["nemo-platform"]["depends_on"] = dependencies
    backend = clay.backend_config(model, ["nemo-platform", "clay", "local-gateway"])
    assert "depends_on" not in backend["services"]["nemo-platform"]
    assert model["services"]["nemo-platform"]["depends_on"] == dependencies


def test_backend_render_failure_is_rejected_before_controller_stop(monkeypatch, tmp_path):
    model = config()
    monkeypatch.setattr(clay, "validate_serving_config", lambda *a, **k: None)
    docker = BackendDocker(model)

    def invalid(*args):
        raise clay.RolloutError("invalid fixture graph")

    monkeypatch.setattr(docker, "compose", invalid)
    with pytest.raises(clay.RolloutError, match="invalid before cutover"):
        clay.prepare(model, docker, tmp_path / "receipt.json", activation=True)
    assert not any(c[0] == "stop" for c in docker.commands)
    assert not (tmp_path / "receipt.json").exists()


def test_exact_original_controller_restarts_without_replacing_active_jobs():
    model = config()
    docker = BackendDocker(model)
    original = docker.rows[0]
    original["State"]["Running"] = False
    baseline = clay.platform_baseline(model, original)
    job = workload(["0"])
    job["Id"] = "existing-active-job"
    job["Config"]["Labels"]["nmp.nvidia.com/job_step_id"] = "existing-active-step"
    docker.rows.append(job)
    clay.restore_platform(docker, baseline, original["Id"])
    assert original["State"]["Running"] and job["State"]["Running"]
    assert docker.commands == [("start", original["Id"])]


def test_controller_replacement_failure_preserves_preparation_and_recovery_errors(
    monkeypatch, tmp_path
):
    model = config()
    monkeypatch.setenv("CI_JOB_ID", "1239")
    monkeypatch.setattr(clay, "validate_serving_config", lambda *a, **k: None)
    docker = BackendDocker(model)
    compose = docker.compose

    def failed(config, *args):
        if "up" in args:
            docker.rows[0]["Image"] = "sha256:" + "e" * 64
            raise clay.RolloutError("new controller failed")
        return compose(config, *args)

    monkeypatch.setattr(docker, "compose", failed)
    monkeypatch.setattr(
        clay,
        "restore_platform",
        lambda *a: (_ for _ in ()).throw(clay.RolloutError("recovery blocked")),
    )
    with pytest.raises(clay.RolloutError, match="new controller failed.*recovery blocked"):
        clay.prepare(model, docker, tmp_path / "receipt.json", activation=True)


def test_backend_recovery_failure_preserves_original_readiness_reason(monkeypatch, tmp_path):
    model = config()
    monkeypatch.setenv("CI_JOB_ID", "1240")
    monkeypatch.setattr(clay, "validate_serving_config", lambda *a, **k: None)
    monkeypatch.setattr(
        clay,
        "wait_backend",
        lambda *a: (_ for _ in ()).throw(clay.RolloutError("model readiness failed")),
    )
    monkeypatch.setattr(
        clay,
        "restore_platform",
        lambda *a: (_ for _ in ()).throw(clay.RolloutError("controller recovery blocked")),
    )
    with pytest.raises(
        clay.RolloutError, match="model readiness failed.*controller recovery blocked"
    ):
        clay.prepare(model, BackendDocker(model), tmp_path / "receipt.json", activation=True)


@pytest.mark.parametrize("running,health", [(False, "unhealthy"), (True, "unhealthy")])
def test_reserved_unhealthy_controller_is_replaced_before_inventory(
    monkeypatch, tmp_path, running, health
):
    model = config()
    monkeypatch.setenv("CI_JOB_ID", "1440")
    checked = []
    monkeypatch.setattr(clay, "validate_serving_config", lambda *a, **k: checked.append(k))
    monkeypatch.setattr(clay, "wait_backend", lambda *a: None)
    docker = BackendDocker(model)
    docker.rows[0]["Config"]["Env"] = [clay.RESERVED + "=" + json.dumps([UUID])]
    docker.rows[0]["State"] = {
        "Running": running,
        "Status": "restarting",
        "Health": {"Status": health},
    }
    worker = workload(["0"])
    worker["Config"]["Labels"]["nmp.nvidia.com/job_step_id"] = "preserved-owner"
    docker.rows.append(worker)
    original_run = docker.run

    def run(*args):
        if "--query-gpu=index,uuid" in args:
            assert (
                "compose",
                "up",
                "-d",
                "--no-deps",
                "--wait",
                "--force-recreate",
                "nemo-platform",
            ) in docker.commands
            docker.commands.append(args)
            return "0, GPU-existing\n1, " + UUID
        return original_run(*args)

    monkeypatch.setattr(docker, "run", run)
    clay.prepare(model, docker, tmp_path / "receipt.json", activation=True)
    assert checked == [
        {
            "clay_activation": True,
            "clay_platform_recovery": True,
            "gpu_activation": False,
        }
    ]
    assert docker.rows[1] == worker
    assert not json.loads((tmp_path / "receipt.json").read_text())["reservation_changed"]
    assert not any(c[0] == "stop" and c[1] != "nemo-platform" for c in docker.commands)
    assert not any(c[0] in {"rm", "kill"} for c in docker.commands)


def test_runtime_cutover_recovers_lost_gpu_access_without_touching_workers(monkeypatch, tmp_path):
    model = config()
    model["services"]["nemo-platform"]["runtime"] = "nvidia"
    monkeypatch.setenv("CI_JOB_ID", "1620")
    monkeypatch.setattr(clay, "validate_serving_config", lambda *a, **k: None)
    monkeypatch.setattr(clay, "wait_backend", lambda *a: None)
    docker = BackendDocker(model)
    docker.rows[0]["Config"]["Env"] = [clay.RESERVED + "=" + json.dumps([UUID])]
    docker.rows[0]["HostConfig"]["Runtime"] = "runc"
    worker = workload(["0"])
    worker["Config"]["Labels"]["nmp.nvidia.com/job_step_id"] = "active-worker"
    docker.rows.append(worker)
    original = docker.run
    recreated = ("compose", "up", "-d", "--no-deps", "--wait", "--force-recreate", "nemo-platform")

    def run(*args):
        if "--query-gpu=index,uuid" in args:
            if args[0] == "exec" and recreated not in docker.commands:
                raise clay.RolloutError("Docker exec failed (exit 255)")
            if args[0] == "run":
                assert args[args.index("--runtime") + 1] == "nvidia"
                assert ("stop", "nemo-platform") not in docker.commands
            docker.commands.append(args)
            return "0, GPU-existing\n1, " + UUID
        return original(*args)

    monkeypatch.setattr(docker, "run", run)
    receipt = tmp_path / "receipt.json"
    clay.prepare(model, docker, receipt)
    assert recreated in docker.commands
    assert docker.rows[1] == worker
    baseline = json.loads(receipt.read_text())["previous_platform"]["services"]["nemo-platform"]
    assert baseline["runtime"] == "runc"
    assert not any(
        c[0] in {"rm", "kill"} or c[0] == "stop" and c[1] != "nemo-platform"
        for c in docker.commands
    )


def test_failed_fresh_runtime_probe_does_not_stop_existing_controller(monkeypatch, tmp_path):
    model = config()
    model["services"]["nemo-platform"]["runtime"] = "nvidia"
    monkeypatch.setattr(clay, "validate_serving_config", lambda *a, **k: None)
    docker = BackendDocker(model)
    docker.rows[0]["Config"]["Env"] = [clay.RESERVED + "=" + json.dumps([UUID])]
    original = docker.run

    def run(*args):
        if "--query-gpu=index,uuid" in args:
            raise clay.RolloutError("GPU access denied")
        return original(*args)

    monkeypatch.setattr(docker, "run", run)
    with pytest.raises(clay.RolloutError, match="GPU access denied"):
        clay.prepare(model, docker, tmp_path / "receipt.json")
    assert not any(c[0] in {"stop", "compose"} for c in docker.commands)
    assert not (tmp_path / "receipt.json").exists()


@pytest.mark.parametrize("reserved,runtime", [(False, "runc"), (True, "nvidia")])
def test_inventory_failure_does_not_trigger_unreviewed_recovery(
    monkeypatch, tmp_path, reserved, runtime
):
    model = config()
    model["services"]["nemo-platform"]["runtime"] = "nvidia"
    monkeypatch.setattr(clay, "validate_serving_config", lambda *a, **k: None)
    monkeypatch.setattr(clay, "runtime_inventory", lambda *a: pytest.fail("unexpected recovery"))
    docker = BackendDocker(model)
    docker.rows[0]["HostConfig"]["Runtime"] = runtime
    if reserved:
        docker.rows[0]["Config"]["Env"] = [clay.RESERVED + "=" + json.dumps([UUID])]
    original = docker.run

    def run(*args):
        if "--query-gpu=index,uuid" in args:
            raise clay.RolloutError("Docker exec failed (exit 255)")
        return original(*args)

    monkeypatch.setattr(docker, "run", run)
    with pytest.raises(clay.GpuInventoryUnavailable):
        clay.prepare(model, docker, tmp_path / "receipt.json", activation=True)
    assert not any(c[0] == "stop" for c in docker.commands)


@pytest.mark.parametrize("role", ["nemo-platform", "clay"])
@pytest.mark.parametrize("gpu_ready", [True, False])
def test_production_health_requires_gpu_access_even_when_http_is_ready(
    monkeypatch, role, gpu_ready
):
    if role == "clay":
        require(CLAY)
    overlay = ROOT / "deploy/production/compose.yml" if role == "nemo-platform" else CLAY_OVERLAY
    source = overlay.read_text().replace("!override", "")
    service = yaml.safe_load(source)["services"][role]
    assert service["runtime"] == "nvidia"
    calls = []

    def query(command, **kwargs):
        assert command[0] == "nvidia-smi" and kwargs["check"] is True
        if not gpu_ready:
            raise subprocess.CalledProcessError(255, command)

    class Ready:
        def read(self):
            return b"ready"

    monkeypatch.setattr(subprocess, "run", query)
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: calls.append(a) or Ready())
    program = service["healthcheck"]["test"][-1]
    if gpu_ready:
        exec(program, {})
        assert len(calls) == 1
    else:
        with pytest.raises(subprocess.CalledProcessError):
            exec(program, {})
        assert calls == []


def test_recovered_controller_keeps_reservation_if_backend_readiness_fails(monkeypatch, tmp_path):
    model = config()
    monkeypatch.setenv("CI_JOB_ID", "1441")
    monkeypatch.setattr(clay, "validate_serving_config", lambda *a, **k: None)
    docker = BackendDocker(model)
    docker.rows[0]["Config"]["Env"] = [clay.RESERVED + "=" + json.dumps([UUID])]
    docker.rows[0]["State"]["Health"] = {"Status": "unhealthy"}

    def unavailable(*a):
        raise clay.RolloutError("backend unavailable")

    monkeypatch.setattr(clay, "wait_backend", unavailable)
    monkeypatch.setattr(clay, "restore_platform", lambda *a: pytest.fail("keep fixed controller"))
    with pytest.raises(clay.RolloutError, match="backend unavailable"):
        clay.prepare(model, docker, tmp_path / "receipt.json", activation=True)
    assert docker.rows[0]["State"]["Running"]
    assert clay.environment(docker.rows[0])[clay.RESERVED] == json.dumps([UUID])


@pytest.mark.parametrize("index", [0, 6, 7])
def test_recovery_checks_physical_gpu_before_starting_clay(monkeypatch, tmp_path, index):
    model = config()
    monkeypatch.setenv("CI_JOB_ID", "1442")
    monkeypatch.setattr(clay, "validate_serving_config", lambda *a, **k: None)
    docker = BackendDocker(model)
    docker.rows[0]["Config"]["Env"] = [clay.RESERVED + "=" + json.dumps([UUID])]
    docker.rows[0]["State"]["Health"] = {"Status": "unhealthy"}
    original_run = docker.run
    monkeypatch.setattr(
        docker,
        "run",
        lambda *a: str(index) + ", " + UUID if "--query-gpu=index,uuid" in a else original_run(*a),
    )
    with pytest.raises(clay.RolloutError, match="physical GPU 1 through 5"):
        clay.prepare(model, docker, tmp_path / "receipt.json", activation=True)
    assert not any(c[0] == "compose" and "up" in c and "clay" in c for c in docker.commands)


def test_rollback_pauses_owned_shared_clay_without_touching_deprecated_rows(shared_admin):
    _, lifecycle, store, jobs, _ = shared_admin
    legacy = {"id": "legacy", "status": "running", "binding": {"profile_id": "clay-s2"}}
    store.put("embedding_job", "legacy", legacy)
    exec(clay.PAUSE_JOBS, {})
    assert lifecycle.job("corpus", jobs["clay"]["id"])["state"] == "paused"
    assert lifecycle.job("corpus", jobs["remote"]["id"])["state"] == "queued"
    assert store.get("embedding_job", "legacy") == legacy


def test_healthy_platform_is_refreshed_only_for_changed_immutable_image(monkeypatch, tmp_path):
    model = config()
    monkeypatch.setenv("CI_JOB_ID", "1450")
    monkeypatch.setattr(clay, "validate_serving_config", lambda *a, **k: None)
    monkeypatch.setattr(clay, "wait_backend", lambda *a: None)
    docker = BackendDocker(model)
    docker.rows[0]["Config"]["Env"] = [clay.RESERVED + "=" + json.dumps([UUID])]
    docker.desired_image = "sha256:" + "d" * 64
    clay.prepare(model, docker, tmp_path / "receipt.json", activation=True)
    assert ("stop", "nemo-platform") in docker.commands
    assert not any(c[0] == "stop" and c[1] != "nemo-platform" for c in docker.commands)
    assert not json.loads((tmp_path / "receipt.json").read_text())["reservation_changed"]


def test_private_worker_access_is_checked_before_clay_or_candidate_api(monkeypatch, tmp_path):
    model = config()
    model["services"]["vessel-controller"] = {
        "environment": {
            "GEONEMO_VESSEL_DETECTION_S1_ENABLED": "1",
            "GEONEMO_VESSEL_S1_WORKER_IMAGE": "registry.test/s1@sha256:" + "a" * 64,
        }
    }
    monkeypatch.setenv("CI_JOB_ID", "1451")
    monkeypatch.setattr(clay, "validate_serving_config", lambda *a, **k: None)
    docker = BackendDocker(model)
    original = docker.run

    def run(*args):
        if "/opt/geonemo-platform-patches/verify_registry_access.py" in args:
            raise clay.RolloutError("registry_digest_inaccessible")
        return original(*args)

    monkeypatch.setattr(docker, "run", run)
    with pytest.raises(clay.RolloutError, match="cannot pull"):
        clay.prepare(model, docker, tmp_path / "receipt.json", activation=True)
    assert not any(c[0] == "compose" and "up" in c and "clay" in c for c in docker.commands)


def test_clay_preparation_cannot_change_the_platform_s1_worker_image(monkeypatch, tmp_path):
    """No preparation admits a new S1 worker reference on the Platform controller."""
    key = "GEONEMO_VESSEL_S1_WORKER_IMAGE"
    model = config()
    model["services"]["nemo-platform"]["environment"][key] = (
        "registry.test/vessel-worker-s1@sha256:" + "b" * 64
    )
    monkeypatch.setattr(clay, "validate_serving_config", lambda *a, **k: None)
    docker = BackendDocker(model)
    docker.rows[0]["Config"]["Env"] = [
        clay.RESERVED + "=" + json.dumps([UUID]),
        key + "=registry.test/vessel-worker-s1@sha256:" + "a" * 64,
    ]
    with pytest.raises(clay.RolloutError, match="unrelated Platform configuration"):
        clay.prepare(model, docker, tmp_path / "receipt.json", activation=True)
    assert not any(c[0] in {"stop", "compose"} for c in docker.commands)

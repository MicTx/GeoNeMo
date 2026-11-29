# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reviewed production launch configuration and first-activation guards."""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

POOL = "GEONEMO_GPU_POOL_UUIDS"
OPERATORS = "GEONEMO_GPU_OPERATOR_USER_IDS"
ALL_OPERATORS = "GEONEMO_GPU_ALL_AUTHENTICATED_OPERATORS"
WORKER = "GEONEMO_VESSEL_S2_WORKER_IMAGE"
# Who may operate the GPUs: reviewed in the repository.
MANIFEST = Path(__file__).resolve().parent / "gpu-controls.json"
# Which physical GPUs: a deployment value. The variable names a JSON file that maps each
# device index to its UUID, in the shape of gpu-devices.example.json.
DEVICES = "GEONEMO_PRODUCTION_GPU_DEVICES"

TERMINAL_JOB_PROBE = """
import json,sys,urllib.request,urllib.parse
workspace,name=sys.argv[1:]
url='http://127.0.0.1:8080/apis/jobs/v2/workspaces/'
url+=urllib.parse.quote(workspace,safe='')+'/jobs/'+urllib.parse.quote(name,safe='')
with urllib.request.urlopen(url,timeout=10) as response:
    job=json.load(response)
print(json.dumps({k:job.get(k) for k in ('name','workspace','attempt_id','status')}))
"""


def retire_terminal_created_workers(docker, platform, *, workspace="default"):
    """Host-local retirement of never-started artifacts, with authoritative proof."""
    from live_services_rollout import RolloutError

    if os.environ.get("GEONEMO_DEPLOYMENT_LOCKED") != "1":
        raise RolloutError("terminal GPU artifact retirement requires the deployment lease")
    owner = docker.run(
        "exec",
        platform["Id"],
        "python",
        "-c",
        "from nmp.core.jobs.controllers.backends.docker import "
        "_resolve_jobs_controller_instance_id; print(_resolve_jobs_controller_instance_id())",
    )
    if not owner or any(c.isspace() for c in owner):
        raise RolloutError("Platform Docker owner identity is unavailable")
    identities = docker.run(
        "ps",
        "-aq",
        "--filter",
        "label=nmp.nvidia.com/managed_by=jobs-controller",
        "--filter",
        "label=nmp.nvidia.com/job_step_name=initialized-s2",
        "--filter",
        "label=nmp.nvidia.com/jobs_controller_instance_id=" + owner,
    ).split()
    retired = []
    for identity in identities:
        container = docker.inspect(identity)
        state = container["State"]
        labels = container["Config"].get("Labels") or {}
        name = labels.get("nmp.nvidia.com/job_id", "")
        if (
            state.get("Status") != "created"
            or state.get("Running")
            or state.get("StartedAt", "").split("T")[0] != "0001-01-01"
            or labels.get("nmp.nvidia.com/managed_by") != "jobs-controller"
            or labels.get("nmp.nvidia.com/jobs_controller_instance_id") != owner
            or labels.get("nmp.nvidia.com/job_step_name") != "initialized-s2"
            or labels.get("nmp.nvidia.com/job_workspace_id") != workspace
            or not re.fullmatch(r"geonemo-vsl-s2-[0-9a-f]{32}-[1-9][0-9]{0,2}", name)
        ):
            continue
        job = json.loads(
            docker.run(
                "exec",
                platform["Id"],
                "python",
                "-c",
                TERMINAL_JOB_PROBE,
                workspace,
                name,
            )
        )
        if (
            job.get("status") not in {"completed", "failed", "error", "cancelled"}
            or job.get("name") != name
            or job.get("workspace") != workspace
            or not job.get("attempt_id")
            or job["attempt_id"] != labels.get("nmp.nvidia.com/job_attempt_id")
        ):
            continue
        fresh = docker.inspect(identity)
        if fresh["State"] != state or fresh["Config"].get("Labels") != labels:
            raise RolloutError(
                "legacy GPU artifact changed during retirement; inspect before retrying"
            )
        # Without --force, Docker refuses a racing start. Without -v, named
        # volumes and all job data remain intact. The terminal job is not edited.
        docker.run("rm", identity)
        retired.append({"container_id": identity, "job": name, "status": job["status"]})
    return retired


def devices():
    """The production GPU UUIDs for device indexes 1 to 5, from the file the deployment names."""
    path = os.environ.get(DEVICES, "")
    if not path:
        raise ValueError(DEVICES + " must name the production GPU device file")
    try:
        found = json.loads(Path(path).read_text())
    except (OSError, ValueError) as error:
        raise ValueError(DEVICES + " does not name a readable JSON file") from error
    if (
        not isinstance(found, dict)
        or set(found) != set("12345")
        or len(set(map(str, found.values()))) != len(found)
        or any(
            not isinstance(u, str)
            or not re.fullmatch(r"GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", u)
            for u in found.values()
        )
    ):
        raise ValueError("invalid production GPU device file")
    return found


def launch_settings():
    manifest = json.loads(MANIFEST.read_text())
    pool, operators = devices(), manifest["operator_user_ids"]
    access = manifest["operator_access"]
    if (
        access not in {"authenticated", "allowlist"}
        or (access == "allowlist" and not operators)
        or len(set(operators)) != len(operators)
        or any(not re.fullmatch(r"[0-9a-f]{64}", u) for u in operators)
    ):
        raise ValueError("invalid reviewed production GPU configuration")
    return {
        POOL: json.dumps(list(pool.values())),
        OPERATORS: json.dumps(operators),
        ALL_OPERATORS: "1" if access == "authenticated" else "0",
    }


def activation_changes(role, old, proposed):
    """Permit only the reviewed initial grant, never arbitrary pool/ACL changes."""
    expected = launch_settings()
    allowed = set()
    for key in (POOL, OPERATORS, ALL_OPERATORS):
        if key not in proposed:
            continue
        if proposed[key] != expected[key]:
            raise ValueError("GPU activation differs from the reviewed production configuration")
        previous_defaults = {"", "0", "false"} if key == ALL_OPERATORS else {"", "[]"}
        if old.get(key, "") not in previous_defaults | {expected[key]}:
            raise ValueError("existing GPU configuration requires a separate reviewed cutover")
        if role == "nemo-platform" and key in {OPERATORS, ALL_OPERATORS}:
            raise ValueError("Platform must not own operator permissions")
        allowed.add(key)
    clay_key = "GEONEMO_CLAY_GPU_UUID"
    if clay_key in proposed:
        reserved = devices()["1"]
        if proposed[clay_key] != reserved or old.get(clay_key, "") not in {"", reserved}:
            raise ValueError("GPU activation cannot change the reviewed Clay reservation")
        allowed.add(clay_key)
    if role == "nemo-platform" and not old.get(POOL, "").strip():
        if not re.fullmatch(r"[^\s]+@sha256:[0-9a-f]{64}", proposed.get(WORKER, "")):
            raise ValueError("GPU activation requires a digest-pinned current S2 worker")
        allowed.add(WORKER)
    return allowed


DRAIN_CHECK = (
    Path(__file__).with_name("shared_retrieval_admin.py").read_text()
    + """
import json,psycopg
from geonemo_services.config import Settings
s=Settings()
options='-c default_transaction_read_only=on -c statement_timeout=5000'
with psycopg.connect(s.resolve_tools_database_url(),connect_timeout=5,options=options) as c:
    vessels=c.execute(
        "SELECT count(*) FROM geonemo_tools.vessel_runs WHERE status='running'"
    ).fetchone()[0]
print(json.dumps({'vessels':vessels, 'clay':shared_clay_jobs(s),
                  'inference':clay_inference_busy(s)}))
"""
)


def drain_legacy_workers(docker, api_id, vessel, inventory, *, sleep=time.sleep):
    """Stop claims only at an idle boundary; let the old resident worker exit itself."""
    from live_services_rollout import RolloutError

    expected = devices()
    if any(inventory.get(u) != int(i) for i, u in expected.items()):
        raise RolloutError("reviewed production GPU UUIDs differ from physical inventory")
    for _ in range(150):
        if not any(json.loads(docker.run("exec", api_id, "python", "-c", DRAIN_CHECK)).values()):
            break
        sleep(2)
    else:
        raise RolloutError("GPU activation requires existing vessel and Clay work to finish")
    docker.run("stop", vessel["Id"])
    try:
        if any(json.loads(docker.run("exec", api_id, "python", "-c", DRAIN_CHECK)).values()):
            raise RolloutError("work started during GPU activation; existing controller restored")
        # No controller pulse means the resident S2 worker finishes and exits.
        # Never cancel a worker, edit its queue or delete its persistent storage.
        for _ in range(75):
            rows = [docker.inspect(i) for i in docker.run("ps", "-q").split()]
            legacy = [
                c
                for c in rows
                if c["Name"].startswith("/geonemo-vsl-")
                and c.get("HostConfig", {}).get("DeviceRequests")
            ]
            if not legacy:
                return
            sleep(2)
        raise RolloutError("legacy GPU workers have not drained; activation stopped safely")
    except BaseException:
        docker.run("start", vessel["Id"])
        raise


def prepare_workers(config, docker, containers, inventory, receipt):
    from live_services_rollout import (
        INITIAL_APPLICATION_ENV,
        RolloutError,
        environment,
        environment_comparison,
        service_name,
    )
    from retrieval_production import worker_requirement_changes

    vessel = next(c for c in containers if service_name(c) == "vessel-controller")
    api_name = receipt.get("names", {}).get("services-api", "services-api")
    api = next(c for c in containers if service_name(c) == api_name)
    old = environment(vessel)
    proposed = config["services"]["vessel-controller"]
    try:
        activation_changes("vessel-controller", old, proposed["environment"])
    except ValueError as exc:
        raise RolloutError(str(exc)) from None
    allowed = {
        POOL,
        OPERATORS,
        ALL_OPERATORS,
        WORKER,
        "GEONEMO_SERVICES_GIT_SHA",
        "GEONEMO_CLAY_GPU_UUID",
    }
    allowed |= worker_requirement_changes(
        "vessel-controller", old, proposed["environment"], roles={"vessel-controller"}
    )
    comparison = environment_comparison(old, proposed["environment"])
    if any(
        str(v or "") != old.get(k, "")
        and k not in allowed
        and not (k not in old and v == INITIAL_APPLICATION_ENV.get(k))
        for k, v in comparison.items()
    ):
        raise RolloutError("GPU activation cannot change unrelated vessel configuration")
    actual_mounts = {
        (
            m["Destination"],
            m.get("Type", "volume"),
            m["Source"] if m.get("Type") == "bind" else m.get("Name"),
            m["RW"],
        )
        for m in vessel["Mounts"]
    }
    desired_mounts = {
        (
            m["target"],
            m["type"],
            m["source"] if m["type"] == "bind" else config["volumes"][m["source"]]["name"],
            not m.get("read_only", False),
        )
        for m in proposed["volumes"]
    }
    if actual_mounts != desired_mounts:
        raise RolloutError("GPU activation cannot change vessel storage")
    # S1 is admitted once for the entire Platform job; resident S2 needs the
    # current per-request boundary before it can accept another queued request.
    for key in (WORKER,):
        image = proposed["environment"][key]
        if not re.fullmatch(r"[^\s]+@sha256:[0-9a-f]{64}", image):
            raise RolloutError("GPU activation requires digest-pinned vessel workers")
        docker.run(
            "run",
            "--rm",
            "--network",
            "none",
            "--read-only",
            "--entrypoint",
            "python3",
            image,
            "-c",
            "from geonemo_services.gpu_control import worker_admission; "
            "from geonemo_services.tools.vessel_detection import "
            "runtime_entrypoint as e, runtime_s2_pool as p; "
            "import inspect; assert 'worker_admission(' in inspect.getsource(e.main); "
            "assert 'worker_admission(' in inspect.getsource(p.S2WarmWorker.process_once)",
        )
    operators = json.loads(launch_settings()[OPERATORS])
    probe = """
import json,sys,psycopg
from geonemo_services.config import Settings
operators=json.load(sys.stdin)
with psycopg.connect(Settings().resolve_agents_database_url(),connect_timeout=5,
 options='-c default_transaction_read_only=on -c statement_timeout=5000') as c:
    rows=c.execute("SELECT key FROM geonemo_agents.access_records "
        "WHERE kind='user' AND key=ANY(%s)",(operators,)).fetchall()
assert {r[0] for r in rows} == set(operators), 'configured GPU operator identity is unknown'
"""
    if operators:
        docker.run("exec", "-i", api["Id"], "python", "-c", probe, input=json.dumps(operators))
    drain_legacy_workers(docker, api["Id"], vessel, inventory)


if __name__ == "__main__":
    # Each value is JSON, passed as data by the caller; never evaluated as shell.
    print(json.dumps(launch_settings()))

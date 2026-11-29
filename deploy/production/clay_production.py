#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-local Clay preparation and guarded backend cutover. Never exposes secrets."""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import os
import re
import time
import traceback
from pathlib import Path

from live_services_rollout import (
    PROJECT,
    READ_FILE,
    Docker,
    RolloutError,
    environment,
    production_host,
    service_name,
    validate_serving_config,
)

CHECKPOINT = "21432069250b9b3f9a65ffd0071c5ad56b793247285ab0604edf7f531d4798d0"
RESERVED = "GEONEMO_NEMO_GPU_RESERVED_UUIDS"
SHA_IMAGE = re.compile(r".+@sha256:[0-9a-f]{64}")
GPU_UUID = re.compile(r"GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")


class GpuInventoryUnavailable(RolloutError):
    """The existing controller cannot query its NVIDIA devices."""


def configured_gpu(config):
    services = config["services"]
    clay, gateway = services["clay"], services["local-gateway"]
    if config.get("name") != PROJECT:
        raise RolloutError("Clay activation requires the production Compose project")
    for item in (clay, gateway):
        if item.get("ports") or item.get("build") or not SHA_IMAGE.fullmatch(item["image"]):
            raise RolloutError("Clay backends require digest images and no published ports/build")
        if set(item["networks"]) != {"backend"}:
            raise RolloutError("Clay backends must use only the production backend network")
    devices = clay["deploy"]["resources"]["reservations"]["devices"]
    if len(devices) != 1 or len(devices[0]["device_ids"]) != 1:
        raise RolloutError("Clay requires exactly one physical GPU")
    uuid = devices[0]["device_ids"][0]
    if not GPU_UUID.fullmatch(uuid):
        raise RolloutError("Clay requires a physical GPU UUID")
    if json.loads(services["nemo-platform"]["environment"].get(RESERVED, "[]")) != [uuid]:
        raise RolloutError("Platform reservation must match Clay's GPU")
    api_env = services["services-api"]["environment"]
    mcp_env = services["services-mcp"]["environment"]
    if api_env.get("GEONEMO_AUTH_ENABLED") != "1":
        raise RolloutError("production Clay requires authenticated API")
    # MCP delegates audience-bound caller tokens to the API; it has no API
    # authentication flag. Require its existing shared delegation credential.
    if not api_env.get("GEONEMO_MCP_DELEGATION_KEY") or api_env.get(
        "GEONEMO_MCP_DELEGATION_KEY"
    ) != mcp_env.get("GEONEMO_MCP_DELEGATION_KEY"):
        raise RolloutError("production Clay requires matching MCP delegation credentials")
    for role in ("services-api", "services-mcp"):
        env = services[role]["environment"]
        if env.get("GEONEMO_CLAY_ENABLED") != "1":
            raise RolloutError("production Clay requires Clay-enabled API/MCP")
        if not env.get("GEONEMO_CLAY_GATEWAY_API_KEY") or env.get(
            "GEONEMO_CLAY_GATEWAY_API_KEY"
        ) != gateway["environment"].get("GEONEMO_CLAY_GATEWAY_API_KEY"):
            raise RolloutError("private Clay credentials do not match")
    return uuid


def preflight_leases(docker, config, inventory, uuid):
    # Run the exact new controller's recovery policy before quiescing the old
    # one, so pre-existing conflicts cannot surprise us during its replacement.
    source = Path(__file__).parents[2] / "deploy/images/nemo-platform/gpu_leases.py"
    spec = importlib.util.spec_from_file_location("clay_gpu_lease_preflight", source)
    policy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(policy)
    rows = [docker.inspect(identity) for identity in docker.run("ps", "-aq").split()]
    scope = config["services"]["nemo-platform"]["environment"].get(
        "GEONEMO_NEMO_DEPLOYMENTS_RESOURCE_SCOPE", ""
    )
    try:
        selected = (
            config["services"]["nemo-platform"]["environment"]
            .get("GEONEMO_GPU_POOL_UUIDS", "")
            .strip()
        )
        available = (
            {inventory[u] for u in json.loads(selected)} if selected else set(inventory.values())
        )
        policy.restore_leases(rows, sorted(available - {inventory[uuid]}), inventory, scope=scope)
    except RuntimeError as exc:
        raise RolloutError("existing GPU workload leases cannot be safely restored") from exc


def backend_config(config, roles):
    model = copy.deepcopy(config)
    model["services"] = {role: model["services"][role] for role in roles}
    for item in model["services"].values():
        dependencies = item.get("depends_on", {})
        kept = (
            {name: value for name, value in dependencies.items() if name in model["services"]}
            if isinstance(dependencies, dict)
            else [name for name in dependencies if name in model["services"]]
        )
        if kept:
            item["depends_on"] = kept
        else:
            item.pop("depends_on", None)
    return model


def platform_baseline(config, container, *, gpu_activation=False):
    old, proposed = environment(container), config["services"]["nemo-platform"]["environment"]
    changed = {
        key for key in set(old) | set(proposed) if str(proposed.get(key, "")) != old.get(key, "")
    }
    # Ignore image-provided defaults; all operator settings must stay unchanged.
    changed &= set(proposed)
    allowed = {RESERVED}
    if gpu_activation:
        from production_gpu_controls import activation_changes

        try:
            allowed |= activation_changes("nemo-platform", old, proposed)
        except ValueError as exc:
            raise RolloutError(str(exc)) from None
    if changed - allowed:
        raise RolloutError("Clay cutover cannot change unrelated Platform configuration")
    model = backend_config(config, ["nemo-platform"])
    model["services"]["nemo-platform"]["environment"] = old
    model["services"]["nemo-platform"]["image"] = container["Image"]
    model["services"]["nemo-platform"]["runtime"] = container.get("HostConfig", {}).get(
        "Runtime", "runc"
    )
    return model


def restore_platform(docker, baseline, original_id=None):
    # If Compose never replaced the controller, restore that exact instance.
    # Its unchanged image/environment prove no new allocator admitted work.
    if original_id:
        try:
            original = docker.inspect(original_id)
        except RolloutError:
            original = None
        settings = baseline["services"]["nemo-platform"]
        if (
            original
            and original["Image"] == settings["image"]
            and environment(original) == settings["environment"]
        ):
            docker.run("start", original_id)
            return
    # A legacy controller has separate pools and cannot recover GPU-job leases.
    # Retain the reservation/quiescence until those jobs drain instead of making
    # their devices available to new work during rollback.
    reserved = baseline["services"]["nemo-platform"]["environment"].get(RESERVED, "[]")
    if not json.loads(reserved):
        for identity in docker.run("ps", "-aq").split():
            row = docker.inspect(identity)
            labels = row["Config"].get("Labels") or {}
            if (
                row["State"]["Running"]
                and labels.get("nmp.nvidia.com/job_step_id")
                and row.get("HostConfig", {}).get("DeviceRequests")
            ):
                raise RolloutError(
                    "wait until active GPU jobs drain before restoring the legacy controller"
                )
    docker.compose(baseline, "up", "-d", "--no-deps", "--wait", "nemo-platform")


def recovery_failure(stage, preparation, recovery):
    detail = (
        str(preparation) if isinstance(preparation, RolloutError) else type(preparation).__name__
    )
    return RolloutError(f"Clay {stage} failed ({detail}); recovery failed ({recovery})")


def wait_backend(docker, config):
    # Triton has Python; the pinned gateway intentionally has no shell/probe tools.
    ids = docker.run(
        "ps",
        "-q",
        "--filter",
        f"label=com.docker.compose.project={PROJECT}",
        "--filter",
        "label=com.docker.compose.service=clay",
    ).split()
    if len(ids) != 1:
        raise RolloutError("expected one production Clay worker")
    program = (
        "import urllib.request as u; "
        "u.urlopen('http://127.0.0.1:8000/v2/models/clay_s2/ready',timeout=3).read(); "
        "u.urlopen('http://local-gateway:15021/healthz/ready',timeout=3).read()"
    )
    for _ in range(90):
        try:
            docker.run("exec", ids[0], "python3", "-c", program)
            return
        except RolloutError:
            time.sleep(2)
    raise RolloutError("Clay model/gateway readiness timed out")


def save_private(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as stream:
        json.dump(value, stream)
        stream.flush()
        os.fsync(stream.fileno())


def parse_inventory(rows, uuid):
    try:
        inventory = {
            u.strip(): int(i.strip()) for i, u in (row.split(",") for row in rows.splitlines())
        }
    except (ValueError, TypeError):
        raise RolloutError("physical GPU inventory returned malformed device IDs") from None
    if uuid not in inventory:
        raise RolloutError("reserved Clay GPU is absent from the physical inventory")
    if inventory[uuid] not in range(1, 6):
        raise RolloutError("production Clay must use physical GPU 1 through 5")
    return inventory


def physical_inventory(docker, platform, uuid):
    try:
        rows = docker.run(
            "exec", platform["Id"], "nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"
        )
    except RolloutError as exc:
        raise GpuInventoryUnavailable(
            f"Platform physical GPU inventory probe failed ({exc}); "
            "check NVIDIA device access inside the existing Platform container; "
            "application cutover has not started"
        ) from None
    return parse_inventory(rows, uuid)


def runtime_inventory(docker, image, uuid):
    # A read-only, network-free query proves the proposed runtime can see the
    # physical devices before stopping the controller. It mounts no service data.
    rows = docker.run(
        "run",
        "--rm",
        "--network",
        "none",
        "--read-only",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges:true",
        "--runtime",
        "nvidia",
        "--gpus",
        "all",
        "--entrypoint",
        "nvidia-smi",
        image,
        "--query-gpu=index,uuid",
        "--format=csv,noheader",
    )
    return parse_inventory(rows, uuid)


def prepare(config, docker, receipt_path, *, activation=False, gpu_activation=False):
    config = copy.deepcopy(config)
    uuid = configured_gpu(config)
    containers = docker.containers()
    platform = next(c for c in containers if service_name(c) == "nemo-platform")
    first_gpu_activation = (
        gpu_activation and not environment(platform).get("GEONEMO_GPU_POOL_UUIDS", "").strip()
    )
    vessel_activation = gpu_activation and any(
        service_name(c) == "vessel-controller"
        and not environment(c).get("GEONEMO_GPU_POOL_UUIDS", "").strip()
        for c in containers
    )
    # Preserve the existing detector admission policy, as ordinary live rollouts do.
    for worker_env in ("GEONEMO_VESSEL_S2_WORKER_IMAGE",):
        platform_env = config["services"]["nemo-platform"]["environment"]
        if worker_env in platform_env and not first_gpu_activation:
            platform_env[worker_env] = environment(platform).get(worker_env, "")
            if vessel_activation:
                config["services"]["vessel-controller"]["environment"][worker_env] = platform_env[
                    worker_env
                ]
    previous = json.loads(docker.volume(config["services"]["services-api"]["image"], READ_FILE))
    desired_image = docker.run(
        "image", "inspect", "--format", "{{.Id}}", config["services"]["nemo-platform"]["image"]
    )
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", desired_image):
        raise RolloutError("Platform image must be available before Clay preparation")
    refresh_image = desired_image != platform["Image"]
    desired_runtime = config["services"]["nemo-platform"].get("runtime", "runc")
    current_runtime = platform.get("HostConfig", {}).get("Runtime", "runc")
    refresh_runtime = desired_runtime != current_runtime
    already = json.loads(environment(platform).get(RESERVED, "[]")) == [uuid]
    recovering = already and (
        not platform["State"]["Running"]
        or platform["State"].get("Health", {}).get("Status") in {"starting", "unhealthy"}
    )
    validate_serving_config(
        config,
        containers,
        previous,
        clay_activation=activation,
        clay_platform_recovery=recovering,
        gpu_activation=gpu_activation,
    )
    if not platform["State"]["Running"] and not recovering:
        raise RolloutError("Platform must be running before Clay preflight")
    inventory = None
    if not recovering:
        try:
            inventory = physical_inventory(docker, platform, uuid)
        except GpuInventoryUnavailable:
            # Only the reviewed migration of an existing reservation from runc
            # to NVIDIA's persistent device grants may recover this condition.
            if not (already and current_runtime == "runc" and desired_runtime == "nvidia"):
                raise
            inventory = runtime_inventory(
                docker, config["services"]["nemo-platform"]["image"], uuid
            )
    if inventory is not None:
        if first_gpu_activation:
            from production_gpu_controls import retire_terminal_created_workers

            retired = retire_terminal_created_workers(docker, platform)
            if retired:
                print(json.dumps({"stage": "terminal_gpu_artifacts_retired", "artifacts": retired}))
        preflight_leases(docker, config, inventory, uuid)
    baseline = platform_baseline(config, platform, gpu_activation=gpu_activation)
    if not already and not activation:
        raise RolloutError("first Clay GPU reservation requires explicit reviewed activation")
    model = backend_config(config, ["nemo-platform", "clay", "local-gateway"])
    # Compose validates references even with --no-deps. Do this before quiescing
    # admissions, and validate the rollback graph while the controller is live.
    try:
        docker.compose(model, "config", "--quiet")
        docker.compose(baseline, "config", "--quiet")
    except RolloutError:
        raise RolloutError("private Clay backend Compose is invalid before cutover") from None
    mount = next(
        m for m in config["services"]["clay"]["volumes"] if m["target"] == "/weights/clay-v1.5.ckpt"
    )
    source = mount["source"]
    if not Path(source).is_absolute() or any(c in source for c in ",\n\r"):
        raise RolloutError("checkpoint requires an absolute host path")
    check = (
        "import hashlib; from pathlib import Path; p=Path('/checkpoint'); "
        "h=hashlib.file_digest(p.open('rb'),'sha256').hexdigest(); assert h == '" + CHECKPOINT + "'"
    )
    docker.run(
        "run",
        "--rm",
        "--network",
        "none",
        "--read-only",
        "--mount",
        f"type=bind,src={source},dst=/checkpoint,readonly",
        "--entrypoint",
        "python3",
        config["services"]["clay"]["image"],
        "-c",
        check,
    )
    for role in ("clay", "local-gateway"):
        docker.run("image", "inspect", config["services"][role]["image"])
    prior_backends = backend_config(config, [])
    for role in ("clay", "local-gateway"):
        running = [c for c in containers if service_name(c) == role]
        if len(running) > 1:
            raise RolloutError("multiple Clay backends prevent an unambiguous cutover")
        if running:
            prior_backends["services"][role] = copy.deepcopy(config["services"][role])
            prior_backends["services"][role]["image"] = running[0]["Image"]
    save_private(
        receipt_path,
        {
            "schema_version": 1,
            "gpu_uuid": uuid,
            "previous_application": previous,
            "previous_backends": prior_backends,
            "previous_platform": baseline,
            "previous_platform_container_id": platform["Id"],
            "reservation_changed": not already,
            "backend_images": {
                r: config["services"][r]["image"] for r in ("clay", "local-gateway")
            },
        },
    )
    # Preserve the private baseline in the supervisor-owned administration volume.
    program = """
import json,os,sys
body=json.load(sys.stdin)
name='clay-'+body.pop('job_id')+'.json'
fd=os.open('/routes/'+name,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
with os.fdopen(fd,'w') as stream:
    json.dump(body,stream); stream.flush(); os.fsync(stream.fileno())
"""
    job_id = os.environ.get("CI_JOB_ID", "")
    if not job_id.isdigit():
        raise RolloutError("Clay activation requires a CI job identity for its rollback receipt")
    docker.volume(
        config["services"]["services-api"]["image"],
        program,
        input=json.dumps({**json.loads(receipt_path.read_text()), "job_id": job_id}),
    )
    if vessel_activation:
        from production_gpu_controls import prepare_workers

        if inventory is None:
            raise RolloutError("restore healthy Platform GPU inventory before activating controls")
        prepare_workers(config, docker, containers, inventory, previous)
    if not already or recovering or refresh_image or refresh_runtime or first_gpu_activation:
        # Stopping only the controller quiesces admissions/reconciliation, not its workers.
        docker.run("stop", platform["Id"])
        try:
            if inventory is not None:
                preflight_leases(docker, config, inventory, uuid)
            force = ["--force-recreate"] if recovering or refresh_runtime else []
            docker.compose(model, "up", "-d", "--no-deps", "--wait", *force, "nemo-platform")
            new_platform = next(
                c for c in docker.containers() if service_name(c) == "nemo-platform"
            )
            if recovering or refresh_runtime or first_gpu_activation:
                observed = physical_inventory(docker, new_platform, uuid)
                if inventory is not None and observed != inventory:
                    raise RolloutError("physical GPU inventory changed during controller cutover")
                inventory = observed
                preflight_leases(docker, config, inventory, uuid)
            actual = docker.run(
                "exec",
                new_platform["Id"],
                "python",
                "-c",
                "import gpu_policy,json; print(json.dumps(gpu_policy.physical_gpu_ids()))",
            )
            if inventory[uuid] in json.loads(actual):
                raise RolloutError("Platform did not exclude the reserved GPU")
        except Exception as preparation:
            try:
                restore_platform(docker, baseline, platform["Id"])
                if vessel_activation:
                    vessel = next(c for c in containers if service_name(c) == "vessel-controller")
                    docker.run("start", vessel["Id"])
            except RolloutError as recovery:
                raise recovery_failure("controller cutover", preparation, recovery) from None
            raise
    # Use the actual Platform mount/identity, rather than the CI publisher's
    # broader temporary credentials. Fail before exposing a candidate API.
    vessel = config["services"].get("vessel-controller", {}).get("environment", {})
    images = [
        vessel["GEONEMO_VESSEL_" + sensor + "_WORKER_IMAGE"]
        for sensor in ("S1", "S2")
        if vessel.get("GEONEMO_VESSEL_DETECTION_" + sensor + "_ENABLED") == "1"
    ]
    if images:
        platform = next(c for c in docker.containers() if service_name(c) == "nemo-platform")
        try:
            result = json.loads(
                docker.run(
                    "exec",
                    platform["Id"],
                    "python",
                    "/opt/geonemo-platform-patches/verify_registry_access.py",
                    *images,
                )
            )
        except (RolloutError, ValueError):
            raise RolloutError("Platform cannot pull its enabled private worker images") from None
        if (
            not isinstance(result, dict)
            or result.get("status") != "ready"
            or result.get("images_checked") != len(images)
        ):
            raise RolloutError("Platform private registry verification is incomplete")
    try:
        docker.compose(model, "up", "-d", "--no-deps", "--wait", "clay", "local-gateway")
        wait_backend(docker, config)
        if vessel_activation:
            docker.compose(
                backend_config(config, ["vessel-controller"]),
                "up",
                "-d",
                "--no-deps",
                "vessel-controller",
            )
    except Exception as preparation:
        # No enabled application generation has been started yet.
        try:
            docker.compose(model, "stop", "clay", "local-gateway")
            if prior_backends["services"]:
                docker.compose(prior_backends, "up", "-d", "--no-deps", "--wait")
            if not already:
                restore_platform(docker, baseline, platform["Id"])
        except RolloutError as recovery:
            raise recovery_failure("backend startup", preparation, recovery) from None
        raise


PAUSE_JOBS = (
    Path(__file__).with_name("shared_retrieval_admin.py").read_text()
    + """
import time
from geonemo_services.config import Settings
s=Settings()
shared_clay_jobs(s,pause=True)
for _ in range(60):
    if not shared_clay_jobs(s,pause=True) and not clay_inference_busy(s):
        break
    time.sleep(2)
else:
    raise RuntimeError('Clay job leases or GPU admissions have not drained')
"""
)


def pause_jobs(config, docker):
    receipt = json.loads(docker.volume(config["services"]["services-api"]["image"], READ_FILE))
    name = receipt.get("names", {}).get("services-api", "services-api")
    api = next(c for c in docker.containers() if service_name(c) == name and c["State"]["Running"])
    docker.run("exec", api["Id"], "python", "-c", PAUSE_JOBS)


def rollback_backends(config, docker, receipt):
    # Retained Clay-enabled generations may still serve admitted agents. Never
    # remove their backend until they have drained and been retired.
    for container in docker.containers():
        labels = container["Config"].get("Labels") or {}
        role = labels.get("com.geonemo.rollout.role", service_name(container))
        if (
            role == "services-api"
            and container["State"]["Running"]
            and environment(container).get("GEONEMO_CLAY_ENABLED") == "1"
        ):
            raise RolloutError("retire Clay-enabled API generations before removing their backend")
    pause_jobs(config, docker)
    model = backend_config(config, ["clay", "local-gateway"])
    docker.compose(model, "stop", "clay", "local-gateway")
    if receipt["previous_backends"]["services"]:
        docker.compose(receipt["previous_backends"], "up", "-d", "--no-deps", "--wait")
    if receipt["reservation_changed"]:
        restore_platform(
            docker, receipt["previous_platform"], receipt.get("previous_platform_container_id")
        )


def safe_failure_location(error):
    frames = traceback.extract_tb(error.__traceback__)
    location = f" at {Path(frames[-1].filename).name}:{frames[-1].lineno}" if frames else ""
    return type(error).__name__ + location


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--activate", action="store_true")
    action.add_argument("--rollback", action="store_true")
    action.add_argument("--pause-jobs", action="store_true")
    parser.add_argument("--gpu-activation", action="store_true")
    args = parser.parse_args()
    if os.environ.get("GEONEMO_DEPLOYMENT_LOCKED") != "1":
        parser.error("requires the production deployment supervisor lock")
    try:
        config, docker = json.loads(args.config.read_text()), Docker()
        if docker.run("info", "--format", "{{.Name}}") != production_host():
            raise RolloutError("Clay administration is restricted to the production host")
        if args.rollback:
            rollback_backends(config, docker, json.loads(args.receipt.read_text()))
        elif args.pause_jobs:
            pause_jobs(config, docker)
        else:
            prepare(
                config,
                docker,
                args.receipt,
                activation=args.activate,
                gpu_activation=args.gpu_activation,
            )
    except RolloutError as exc:
        # Our guards and Docker wrapper produce credential-free diagnostics.
        raise SystemExit(f"Clay production preparation failed: {exc}") from None
    except (KeyError, ValueError, StopIteration, OSError) as exc:
        # Never include rendered config, Docker diagnostics or secret values.
        raise SystemExit(
            f"Clay production preparation failed ({safe_failure_location(exc)}); "
            "inspect private operator receipt"
        ) from None


if __name__ == "__main__":
    main()

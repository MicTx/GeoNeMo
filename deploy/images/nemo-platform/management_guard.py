# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deny Platform management from workloads using the actual socket peer."""

from __future__ import annotations

import ipaddress
import os
import re
from functools import lru_cache


@lru_cache(maxsize=1)
def management_subnets():
    import docker

    name = os.environ["GEONEMO_NEMO_MANAGEMENT_NETWORK"]
    client = docker.from_env()
    try:
        network = client.networks.get(name)
        entries = network.attrs["IPAM"]["Config"]
    finally:
        client.close()
    networks = tuple(
        ipaddress.ip_network(entry["Subnet"]) for entry in entries if entry.get("Subnet")
    )
    if not networks:
        raise RuntimeError("management network has no reviewed IPAM subnet")
    return networks


def allowed_peer(peer, networks):
    try:
        address = ipaddress.ip_address(peer)
    except ValueError:
        return False
    return address.is_loopback or any(address in network for network in networks)


def task_data_route(method, path, workspace, job, fileset):
    """Allow a worker's own results and files, never secret or control routes."""
    if any(part in {".", ".."} for part in path.split("/")):
        return False
    if not all(value and "/" not in value for value in (workspace, job, fileset)):
        return False
    files = f"/apis/files/v2/workspaces/{workspace}/filesets/{fileset}"
    jobs = f"/apis/jobs/v2/workspaces/{workspace}/jobs/{job}"
    if method in {"GET", "HEAD"}:
        return (
            path in {files, files + "/files", jobs, jobs + "/results"}
            or path.startswith(files + "/-/")
            or re.fullmatch(re.escape(jobs) + r"/results/[^/]+", path) is not None
        )
    if method == "PUT":
        return path.startswith(files + "/-/")
    if method == "POST":
        return (
            path == files + "/otlp/v1/logs"
            or re.fullmatch(re.escape(jobs) + r"/results/[^/]+", path) is not None
        )
    return False


def allowed_task_data(peer, method, path):
    """Bind worker IO to live Docker identity, not HTTP headers or body claims."""
    try:
        ipaddress.ip_address(peer)
    except ValueError:
        return False
    if not path.startswith(("/apis/files/v2/", "/apis/jobs/v2/")):
        return False
    import docker

    owner = os.environ.get("NMP_JOBS_DOCKER_OWNER_ID")
    if not owner:
        from nmp.core.jobs.controllers.backends.docker import _resolve_jobs_controller_instance_id

        owner = _resolve_jobs_controller_instance_id()
    network_name = os.environ["NEMO_JOBS_DEFAULT_DOCKER_NETWORK"]
    client = docker.from_env()
    try:
        containers = client.containers.list(
            filters={
                "network": network_name,
                "label": [
                    "nmp.nvidia.com/managed_by=jobs-controller",
                    f"nmp.nvidia.com/jobs_controller_instance_id={owner}",
                ],
            }
        )
        for container in containers[:512]:
            attrs = container.attrs
            labels = (attrs.get("Config") or {}).get("Labels") or {}
            network = (attrs.get("NetworkSettings") or {}).get("Networks", {}).get(network_name, {})
            if (
                not (attrs.get("State") or {}).get("Running")
                or labels.get("nmp.nvidia.com/managed_by") != "jobs-controller"
                or labels.get("nmp.nvidia.com/jobs_controller_instance_id") != owner
                or labels.get("nmp.nvidia.com/job_type") != "job"
                or peer not in {network.get("IPAddress"), network.get("GlobalIPv6Address")}
            ):
                continue
            environment = dict(
                value.split("=", 1)
                for value in (attrs.get("Config") or {}).get("Env", [])
                if "=" in value
            )
            return task_data_route(
                method,
                path,
                labels.get("nmp.nvidia.com/job_workspace_id", ""),
                labels.get("nmp.nvidia.com/job_id", ""),
                environment.get("NEMO_JOB_FILESET", ""),
            )
        return False
    finally:
        client.close()


def install():
    from starlette.applications import Starlette
    from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

    original = Starlette.__call__

    async def guarded(self, scope, receive, send):
        if scope["type"] in {"http", "websocket"}:
            peer = (scope.get("client") or ("", 0))[0]
            try:
                accepted = allowed_peer(peer, management_subnets())
                if scope["type"] == "http" and scope["path"].startswith("/geonemo/gpus"):
                    from gpu_control import handle

                    await handle(scope, receive, send, management=accepted)
                    return
                if not accepted and scope["type"] == "http":
                    accepted = allowed_task_data(peer, scope["method"], scope["path"])
            except Exception:
                accepted = False
            if not accepted:
                if scope["type"] == "websocket":
                    await send({"type": "websocket.close", "code": 1008})
                else:
                    await send(
                        {
                            "type": "http.response.start",
                            "status": 403,
                            "headers": [(b"content-type", b"text/plain")],
                        }
                    )
                    await send(
                        {"type": "http.response.body", "body": b"Management network required"}
                    )
                return
        await original(self, scope, receive, send)

    async def actual_peer(self, scope, receive, send):
        # Management authorization must precede any rewriting from forwarded headers.
        await self.app(scope, receive, send)

    Starlette.__call__ = guarded
    ProxyHeadersMiddleware.__call__ = actual_peer

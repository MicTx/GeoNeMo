#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise real proxy reload and retirement on an explicitly disposable CI Docker project."""

from __future__ import annotations

import http.client
import json
import os
import re
import time
from pathlib import Path

import live_services_rollout as live
import rollout_reconciler as reaper

NGINX = "nginx@sha256:0985e772fb9f729e6fa0980da05fca5d9c468e870eed43071545afa9d2e27d94"
SERVER = r"""
import http.server, threading
release = threading.Event()
class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        if self.path == '/stream':
            self.send_header('Content-Type','text/event-stream')
            self.end_headers()
            self.wfile.write(b'data: started\n\n'); self.wfile.flush()
            if not release.wait(60): raise RuntimeError('stream was not released')
            self.wfile.write(b'data: finished\n\n'); self.wfile.flush()
        else:
            if self.path == '/release': release.set()
            body = GENERATION.encode()
            self.send_header('Content-Length',str(len(body))); self.end_headers()
            self.wfile.write(body)
    def log_message(self,*_): pass
for port in (8000,8200,3100):
    threading.Thread(target=http.server.ThreadingHTTPServer(('0.0.0.0',port),Handler).serve_forever,
                     daemon=True).start()
threading.Event().wait()
"""


def fixture_labels(project):
    if not re.fullmatch(r"geonemo-services-ci-[0-9]+-rollout", project):
        raise RuntimeError("only a disposable CI project is allowed")
    return {
        "com.docker.compose.project": project,
        "com.geonemo.ci.stack": project.removesuffix("-rollout"),
    }


def validate_smoke_image(engine, image, cache_reference):
    key = re.fullmatch(
        r".+/ci-cache-(?:review|protected)/services:content-([0-9a-f]{64})", cache_reference
    )
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", image) or not key:
        raise RuntimeError("only an immutable disposable CI cache image is allowed")
    detail = engine.request("GET", "/images/" + image + "/json")
    labels = detail.get("Config", {}).get("Labels") or {}
    repository = cache_reference.rsplit(":", 1)[0]
    if (
        detail.get("Id") != image
        or labels.get("com.geonemo.ci.schema") != "1"
        or labels.get("com.geonemo.ci.input") != key[1]
        or not any(
            re.fullmatch(re.escape(repository) + r"@sha256:[0-9a-f]{64}", ref)
            for ref in detail.get("RepoDigests") or []
        )
    ):
        raise RuntimeError("smoke image does not match its published CI input reference")


def main():
    project = os.environ["GEONEMO_ROLLOUT_SMOKE_PROJECT"]
    labels = fixture_labels(project)
    network = project.removesuffix("-rollout") + "-backend"
    image = os.environ["GEONEMO_SERVICES_IMAGE"]
    live.PROJECT = project
    engine = reaper.Engine()
    validate_smoke_image(engine, image, os.environ["GEONEMO_ROLLOUT_SMOKE_CACHE_REF"])
    rows = []
    router_name = project + "-router"
    old_name, new_name = project + "-old", project + "-new"
    root = Path("/routes")
    reaper.ROOT = root
    statvfs = reaper.os.statvfs
    reaper.os.statvfs = lambda _: statvfs(root)

    def create(name, service, settings):
        row = engine.request(
            "POST",
            "/containers/create?name=" + name,
            {
                "Labels": {
                    **labels,
                    "com.docker.compose.service": service,
                    **settings.pop("Labels", {}),
                },
                "HostConfig": {
                    "NetworkMode": network,
                    "ReadonlyRootfs": True,
                    "Init": True,
                    "CapDrop": ["ALL"],
                    "SecurityOpt": ["no-new-privileges:true"],
                    "LogConfig": {
                        "Type": "json-file",
                        "Config": {"max-size": "1m", "max-file": "1"},
                    },
                    **settings.pop("HostConfig", {}),
                },
                **settings,
            },
        )
        rows.append(row["Id"])
        engine.request("POST", "/containers/" + row["Id"] + "/start")
        return row["Id"]

    def names(target):
        return {role: target for role in ("services-api", "services-mcp", "console")}

    def get():
        connection = http.client.HTTPConnection(router_name, 8000, timeout=3)
        try:
            connection.request("GET", "/")
            result = connection.getresponse()
            assert result.status == 200
            return result.read().decode()
        finally:
            connection.close()

    def eventually(check, seconds=30):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            try:
                if check():
                    return
            except (OSError, http.client.HTTPException, AssertionError):
                pass
            time.sleep(0.1)
        raise AssertionError("disposable rollout did not converge")

    try:
        for name, generation in ((old_name, "old"), (new_name, "new")):
            create(
                name,
                name,
                {
                    "Image": image,
                    "Labels": {
                        live.LABEL: ("b" if generation == "old" else "a") * 40,
                        live.LABEL + ".role": "services-api",
                    },
                    "Entrypoint": [
                        "python",
                        "-c",
                        "GENERATION=" + repr(generation) + "\n" + SERVER,
                    ],
                },
            )
        reaper.atomic(root / "nginx.conf", live.nginx_config(names(old_name)), mode=0o644)
        router = create(
            router_name,
            live.ROUTER,
            {
                "Image": NGINX,
                "User": "10001:10001",
                "Entrypoint": ["nginx", "-c", "/routes/nginx.conf", "-g", "daemon off;"],
                "HostConfig": {
                    "Binds": [project + "-routes:/routes:ro"],
                    "Tmpfs": {"/tmp": "rw,noexec,nosuid,size=32m"},
                },
            },
        )
        eventually(lambda: get() == "old")
        stream = http.client.HTTPConnection(router_name, 8000, timeout=30)
        stream.request("GET", "/stream")
        response = stream.getresponse()
        assert response.readline() == b"data: started\n"
        assert response.readline() == b"\n"
        reaper.atomic(root / "nginx.conf", live.nginx_config(names(new_name)), mode=0o644)
        engine.run("exec", router, "nginx", "-t", "-c", "/routes/nginx.conf")
        engine.run("exec", router, "nginx", "-c", "/routes/nginx.conf", "-s", "reload")
        eventually(lambda: get() == "new")
        # An unsuccessful candidate is safe to terminate after proxy drain.
        failed = create(
            project + "-failed",
            project + "-failed",
            {
                "Image": image,
                "Entrypoint": ["python", "-c", "import time; time.sleep(300)"],
                "Labels": {live.LABEL: "d" * 40, live.LABEL + ".role": "services-api"},
            },
        )
        receipt = {
            "phase": "accepted",
            "status": "serving",
            "main_sha": "a" * 40,
            "names": names(new_name),
            "previous_names": names(old_name),
        }
        reaper.atomic(root / "active.json", json.dumps(receipt))
        first = reaper.reconcile(engine, root=root)
        assert first["retirement"] == "pending_connections"
        assert engine.inspect(failed)["State"]["Running"]
        released = http.client.HTTPConnection(old_name, 8000, timeout=3)
        released.request("GET", "/release")
        assert released.getresponse().read() == b"old"
        released.close()
        assert response.readline() == b"data: finished\n"
        assert response.readline() == b"\n"
        response.read()
        stream.close()
        eventually(lambda: "worker process is shutting down" not in engine.processes(router))
        reaper.reconcile(engine, root=root)
        eventually(lambda: not engine.inspect(failed)["State"]["Running"])
        assert failed in reaper.reconcile(engine, root=root)["retired"]
        assert any(
            item["commit"] == "d" * 40
            for item in json.loads((root / "retired-images.json").read_text())
        )
        # Keep the rollback generation; retire it only after a newer acceptance
        # changes the protected target, and remove exited apps on a later pass.
        assert any(
            c["Id"] in rows and live.service_name(c) == old_name for c in engine.containers()
        )
        receipt["previous_names"] = receipt["names"]
        reaper.atomic(root / "active.json", json.dumps(receipt))
        reaper.reconcile(engine, root=root)
        eventually(
            lambda: all(
                not c["State"]["Running"]
                for c in engine.containers()
                if live.service_name(c) == old_name
            )
        )
        reaper.reconcile(engine, root=root)
        assert not any(live.service_name(c) == old_name for c in engine.containers())
        print(
            json.dumps(
                {
                    "status": "passed",
                    "stream_preserved": True,
                    "failed_candidate_removed": True,
                    "rollback_protected": True,
                }
            )
        )
    finally:
        remaining = {c["Id"] for c in engine.containers()}
        for identifier in reversed(rows):
            if identifier not in remaining:
                continue
            detail = engine.inspect(identifier)
            assert detail["Config"]["Labels"]["com.docker.compose.project"] == project
            # Force removal is limited to this disposable smoke project's fixtures.
            engine.request("DELETE", "/containers/" + identifier + "?force=true&v=false")


if __name__ == "__main__":
    main()

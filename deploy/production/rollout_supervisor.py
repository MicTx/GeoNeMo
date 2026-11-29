#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Serialize protected deployment and host-local retirement for the entire acceptance window."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import signal
import stat
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

from live_services_rollout import (
    PROJECT,
    ROUTES_VOLUME,
    Docker,
    RolloutError,
    production_host,
    service_name,
)

OPERATOR_WORKER = Path("/tmp/geonemo-retrieval-maintenance/worker.py")

LOCK_PROGRAM = """
import fcntl, json, os, sys, select, time
from pathlib import Path
root = Path('/routes'); root.mkdir(exist_ok=True)
with (root / 'rollout.lock').open('a') as lock:
    deadline = time.monotonic() + 300
    while True:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except BlockingIOError:
            if time.monotonic() >= deadline:
                print(json.dumps({'status':'lease_busy'}), flush=True)
                raise SystemExit(1)
            time.sleep(0.2)
    space = os.statvfs('/docker-storage')
    free = space.f_bavail * space.f_frsize
    total = space.f_blocks * space.f_frsize
    if free < max(5 * 1024**3, total // 10) or space.f_favail < max(10000, space.f_files // 100):
        print(json.dumps({'status':'insufficient_docker_headroom'}), flush=True)
        raise SystemExit(1)
    result = {'status':'locked','free_bytes':free,'free_inodes':space.f_favail}
    print(json.dumps(result), flush=True)
    # A killed CI client must release the lease even if Docker keeps stdin open.
    while select.select([sys.stdin], [], [], 90)[0]:
        if not sys.stdin.readline():
            break
"""


def protected_main():
    if not (
        os.environ.get("CI_COMMIT_BRANCH") == os.environ.get("CI_DEFAULT_BRANCH") == "main"
        and os.environ.get("CI_COMMIT_REF_PROTECTED") == "true"
    ):
        raise RolloutError("deployment requires protected main CI")


def supervise(child, *, operator=False):
    protected_main()
    os.environ["DOCKER_HOST"] = "unix:///var/run/docker.sock"
    for key in ("DOCKER_CONTEXT", "DOCKER_TLS_VERIFY", "DOCKER_CERT_PATH"):
        os.environ.pop(key, None)
    docker = Docker()
    if docker.run("info", "--format", "{{.Name}}") != production_host():
        raise RolloutError("deployment is restricted to the production host")
    root = docker.run("info", "--format", "{{.DockerRootDir}}")
    if not Path(root).is_absolute() or root == "/" or any(c in root for c in ",\n\r"):
        raise RolloutError("invalid daemon storage root")
    containers = docker.containers()
    api = next(
        (
            c
            for c in containers
            if service_name(c) == "services-api"
            or c["Config"]["Labels"].get("com.geonemo.rollout.role") == "services-api"
        ),
        None,
    )
    if api is None:
        if operator:
            raise RolloutError("retrieval maintenance requires an existing API and real host lease")
        if any(
            service_name(c) in {"services-live", "services-live-reconciler"} for c in containers
        ):
            raise RolloutError("existing live stack has no API; refusing cold deployment")
        # There is no existing application/reconciler to race on first installation.
        os.environ["GEONEMO_DEPLOYMENT_LOCKED"] = "1"
        return subprocess.call(child)
    docker.run(
        "volume", "create", "--label", f"com.docker.compose.project={PROJECT}", ROUTES_VOLUME
    )
    metadata = json.loads(docker.run("volume", "inspect", ROUTES_VOLUME))[0]
    if (metadata.get("Labels") or {}).get("com.docker.compose.project") != PROJECT:
        raise RolloutError("rollout volume belongs to another owner")
    command = [
        "docker",
        "run",
        "--rm",
        "-i",
        "--network",
        "none",
        "--read-only",
        "--user",
        "0:0",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges:true",
        "--log-driver",
        "json-file",
        "--log-opt",
        "max-size=1m",
        "--log-opt",
        "max-file=1",
        "--label",
        "com.geonemo.rollout.administration=deployment-lock",
        "-v",
        f"{ROUTES_VOLUME}:/routes",
        "--mount",
        f"type=bind,src={root},dst=/docker-storage,readonly",
        "--entrypoint",
        "python",
        api["Image"],
        "-u",
        "-c",
        LOCK_PROGRAM,
    ]

    def interrupted(signum, _frame):
        raise SystemExit(128 + signum)

    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, interrupted)
    with subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True
    ) as lease:
        try:
            response = json.loads(lease.stdout.readline())
            if response.get("status") == "lease_busy":
                raise RolloutError("another administration operation retained the rollout lease")
            if response.get("status") != "locked":
                raise RolloutError(
                    "Docker storage needs at least 5 GiB/10% free and 10000/1% free inodes"
                )
            os.environ["GEONEMO_DEPLOYMENT_LOCKED"] = "1"
            with subprocess.Popen(child, start_new_session=True) as deployment:
                try:
                    while deployment.poll() is None:
                        if lease.poll() is not None:
                            raise RolloutError("deployment lost its administration lease")
                        lease.stdin.write("heartbeat\n")
                        lease.stdin.flush()
                        try:
                            deployment.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            pass
                    if lease.poll() is not None:
                        raise RolloutError("deployment lost its administration lease")
                    return deployment.returncode
                finally:
                    if deployment.poll() is None:
                        os.killpg(deployment.pid, signal.SIGTERM)
                        try:
                            deployment.wait(timeout=15)
                        except subprocess.TimeoutExpired:
                            # Only task-owned CI CLI processes, never application containers.
                            os.killpg(deployment.pid, signal.SIGKILL)
                            deployment.wait()
        finally:
            lease.stdin.close()
            lease.wait(timeout=15)


def make_file_variable_private(path, limit):
    """Tighten only the two explicitly supplied, current-owned CI file variables."""
    before = path.lstat()
    if (
        not path.is_absolute()
        or not stat.S_ISREG(before.st_mode)
        or before.st_uid != os.getuid()
        or before.st_nlink != 1
        or not 0 < before.st_size <= limit
    ):
        raise RolloutError("file variables must be owned bounded single-link regular files")

    def identity(value):
        return (
            value.st_dev,
            value.st_ino,
            value.st_uid,
            value.st_gid,
            value.st_nlink,
            value.st_size,
            value.st_mtime_ns,
        )

    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        opened = os.fstat(descriptor)
        if (
            identity(opened) != identity(before)
            or opened.st_mode != before.st_mode
            or opened.st_ctime_ns != before.st_ctime_ns
        ):
            raise RolloutError("file variable changed before privacy tightening")
        os.fchmod(descriptor, 0o600)
        after, current = os.fstat(descriptor), path.lstat()
        if (
            identity(after) != identity(before)
            or stat.S_IMODE(after.st_mode) != 0o600
            or identity(current) != identity(after)
            or current.st_mode != after.st_mode
            or current.st_ctime_ns != after.st_ctime_ns
        ):
            raise RolloutError("file variable changed during privacy tightening")
    finally:
        os.close(descriptor)


def private_bytes(path, limit):
    before = path.lstat()
    if (
        not path.is_absolute()
        or not stat.S_ISREG(before.st_mode)
        or before.st_uid != os.getuid()
        or before.st_mode & 0o077
        or not 0 < before.st_size <= limit
    ):
        raise RolloutError("operator files must be private owned bounded regular files")

    def key(value):
        return (
            value.st_dev,
            value.st_ino,
            value.st_mode,
            value.st_uid,
            value.st_gid,
            value.st_size,
            value.st_mtime_ns,
            value.st_ctime_ns,
        )

    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as stream:
        if key(os.fstat(stream.fileno())) != key(before):
            raise RolloutError("operator file changed")
        body = stream.read(limit + 1)
        if key(os.fstat(stream.fileno())) != key(before) or key(path.lstat()) != key(before):
            raise RolloutError("operator file changed")
    return body


def selected_child(argv, stack):
    if not any(arg.startswith("--operator-") for arg in argv):
        return ["sh", "deploy/production/deploy-production.sh", *argv], False
    parser = argparse.ArgumentParser()
    parser.add_argument("--operator-manifest", type=Path, required=True)
    parser.add_argument("--operator-manifest-sha256", required=True)
    parser.add_argument("--operator-worker-source", type=Path)
    args = parser.parse_args(argv)
    if (
        os.environ.get("CI_PROJECT_ID") != "629224"
        or os.environ.get("GEONEMO_RETRIEVAL_MAINTENANCE_APPROVED") != "1"
    ):
        raise RolloutError(
            "retrieval maintenance requires this project's protected operator approval"
        )
    if args.operator_worker_source is not None:
        make_file_variable_private(args.operator_manifest, 64 * 1024)
    raw = private_bytes(args.operator_manifest, 64 * 1024)
    if hashlib.sha256(raw).hexdigest() != args.operator_manifest_sha256:
        raise RolloutError("operator manifest checksum differs")
    value = json.loads(raw)
    if (
        set(value) != {"format", "operation", "source_commit", "worker", "worker_sha256", "argv"}
        or value["format"] != "geonemo-host-operator/v1"
        or value["operation"] != "retrieval-maintenance"
        or not re.fullmatch("[0-9a-f]{40}", value["source_commit"])
        or value["source_commit"] != os.environ.get("CI_COMMIT_SHA")
        or not re.fullmatch("[0-9a-f]{64}", value["worker_sha256"])
        or not isinstance(value["argv"], list)
        or len(value["argv"]) > 64
        or any(not isinstance(a, str) or len(a) > 4096 or "\0" in a for a in value["argv"])
    ):
        raise RolloutError("invalid reviewed retrieval maintenance manifest")
    worker = Path(value["worker"])
    if args.operator_worker_source is not None:
        if worker != OPERATOR_WORKER:
            raise RolloutError("file-variable worker requires the reviewed fixed job path")
        make_file_variable_private(args.operator_worker_source, 10000)
        body = private_bytes(args.operator_worker_source, 10000)
        if hashlib.sha256(body).hexdigest() != value["worker_sha256"]:
            raise RolloutError("file-variable worker checksum differs")
        # Fresh job-local directory only; never adopt a host path or rewrite the manifest.
        worker.parent.mkdir(mode=0o700)
        with worker.open("xb") as target:
            target.write(body)
        worker.chmod(0o400)
    body = private_bytes(worker, 1024 * 1024)
    if worker.suffix != ".py" or hashlib.sha256(body).hexdigest() != value["worker_sha256"]:
        raise RolloutError("operator worker checksum differs")
    # Execute the exact validated bytes, even if the original operator file changes.
    directory = Path(stack.enter_context(TemporaryDirectory(prefix="geonemo-operator-")))
    snapshot = directory / "worker.py"
    snapshot.write_bytes(body)
    snapshot.chmod(0o400)
    return [sys.executable, "-I", "-u", str(snapshot), *value["argv"]], True


def main():
    protected_main()
    with ExitStack() as stack:
        child, operator = selected_child(sys.argv[1:], stack)
        return supervise(child, operator=operator)


if __name__ == "__main__":
    raise SystemExit(main())

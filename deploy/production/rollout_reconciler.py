#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private host administration: reconcile drained containers and narrowly owned images."""

from __future__ import annotations

import argparse
import fcntl
import http.client
import json
import os
import re
import signal
import threading
import time
import uuid
from pathlib import Path
from urllib.parse import quote

import live_services_rollout as live
from image_retention import Docker as InventoryDocker
from image_retention import RetentionError, UnixConnection, exclusive_lock, read_json
from post_deploy_images import clean

ADMIN = "services-live-reconciler"
ROOT = Path("/routes")


class Engine(InventoryDocker):
    """Bounded Unix-socket client; destructive operations require exact project ownership."""

    def request(self, method, path, body=None, *, raw=False):
        connection = UnixConnection(self.path)
        try:
            connection.request(
                method,
                path,
                body=None if body is None else json.dumps(body),
                headers={} if body is None else {"Content-Type": "application/json"},
            )
            response = connection.getresponse()
            value = response.read(16 * 1024**2 + 1)
            if response.status not in (200, 201, 204) or len(value) > 16 * 1024**2:
                raise RetentionError(f"Docker {method} failed ({response.status})")
            if raw:
                return value
            return json.loads(value) if value else None
        except (OSError, http.client.HTTPException, ValueError) as exc:
            raise RetentionError("incomplete local Docker response") from exc
        finally:
            connection.close()

    def inspect(self, identifier):
        return self.request("GET", "/containers/" + quote(identifier, safe="") + "/json")

    def containers(self):
        filters = quote(json.dumps({"label": [f"com.docker.compose.project={live.PROJECT}"]}))
        rows = self.request("GET", "/containers/json?all=1&filters=" + filters)
        return [self.inspect(row["Id"]) for row in rows]

    def owned(self, identifier):
        row = self.inspect(identifier)
        if row["Config"]["Labels"].get("com.docker.compose.project") != live.PROJECT:
            raise RetentionError("container belongs to another project")
        return row

    def processes(self, identifier):
        self.owned(identifier)
        value = self.request(
            "GET", "/containers/" + quote(identifier, safe="") + "/top?ps_args=-eo%20pid,args"
        )
        return "\n".join(" ".join(row) for row in value["Processes"])

    def run(self, *args, input=None):
        if args[0] == "update" and args[1].startswith("--restart="):
            row = self.owned(args[2])
            policy = args[1].removeprefix("--restart=")
            if not re.fullmatch(r"no|always|unless-stopped|on-failure(?::[0-9]+)?", policy):
                raise RetentionError("invalid restart policy")
            role = row["Config"]["Labels"].get(live.LABEL + ".role", live.service_name(row))
            if policy != "no" and role not in live.BACKGROUND:
                raise RetentionError("restart restoration requires a background owner")
            name, _, count = policy.partition(":")
            self.request(
                "POST",
                "/containers/" + quote(args[2], safe="") + "/update",
                {"RestartPolicy": {"Name": name, "MaximumRetryCount": int(count or 0)}},
            )
        elif args[0] == "start":
            row = self.owned(args[1])
            role = row["Config"]["Labels"].get(live.LABEL + ".role", live.service_name(row))
            if role not in live.BACKGROUND:
                raise RetentionError("restart restoration requires a background owner")
            self.request("POST", "/containers/" + quote(args[1], safe="") + "/start")
        elif args[0] == "kill" and args[1] == "--signal" and args[2] in {"TERM", "INT", "USR1"}:
            self.owned(args[3])
            self.request(
                "POST", "/containers/" + quote(args[3], safe="") + "/kill?signal=" + args[2]
            )
        elif args[0] == "rm":
            if self.owned(args[1])["State"]["Running"]:
                raise RetentionError("refusing to remove a running container")
            self.request(
                "DELETE", "/containers/" + quote(args[1], safe="") + "?force=false&v=false"
            )
        elif args[0] == "exec" and args[2:] in (
            ("nginx", "-t", "-c", "/routes/nginx.conf"),
            ("nginx", "-c", "/routes/nginx.conf", "-s", "reload"),
        ):
            self.exec_json(args[1], list(args[2:]), json_result=False)
        else:
            raise RetentionError("unsupported reconciliation operation")
        return ""

    def volume(self, image, program, *, input=None):
        if program == live.READ_FILE:
            return (ROOT / "active.json").read_text() if (ROOT / "active.json").exists() else "{}"
        if program != live.WRITE_FILE:
            raise RetentionError("unsupported route operation")
        for name, content in json.loads(input).items():
            if name not in {"active.json", "nginx.conf"}:
                raise RetentionError("invalid route file")
            atomic(ROOT / name, content, mode=0o644 if name == "nginx.conf" else 0o600)
        return ""

    def exec_json(self, identifier, command, *, json_result=True):
        self.owned(identifier)
        created = self.request(
            "POST",
            "/containers/" + quote(identifier, safe="") + "/exec",
            {"Cmd": command, "AttachStdout": True, "AttachStderr": True},
        )
        raw = self.request(
            "POST", "/exec/" + created["Id"] + "/start", {"Detach": False, "Tty": False}, raw=True
        )
        status = self.request("GET", "/exec/" + created["Id"] + "/json")
        if status["Running"] or status["ExitCode"] != 0:
            raise RetentionError("private administration exec failed")
        stdout = b""
        while raw:
            if len(raw) < 8:
                raise RetentionError("incomplete exec response")
            length = int.from_bytes(raw[4:8], "big")
            if len(raw) < 8 + length:
                raise RetentionError("incomplete exec response")
            if raw[0] == 1:
                stdout += raw[8 : 8 + length]
            raw = raw[8 + length :]
        return json.loads(stdout) if json_result else None

    def bootstrap(self, api, controller):
        # Only this short-lived, private helper can both fence legacy claims and
        # signal the old process. No SQL lock or credential enters a tool/API.
        dsn = live.environment(api).get("GEONEMO_AGENTS_DATABASE_URL")
        if not dsn:
            raise RetentionError("legacy bootstrap requires the private runtime DSN")
        network = next(n for n in api["NetworkSettings"]["Networks"] if n.endswith("-backend"))
        name = "geonemo-bootstrap-" + uuid.uuid4().hex
        created = self.request(
            "POST",
            "/containers/create?name=" + name,
            {
                "Image": api["Image"],
                "Entrypoint": ["python", "/app/scripts/rollout_reconciler.py"],
                "Cmd": ["--bootstrap", controller["Id"]],
                "User": "0:0",
                "Env": [
                    "GEONEMO_AGENTS_DATABASE_URL=" + dsn,
                    live.PRODUCTION_HOST_ENV + "=" + live.production_host(),
                ],
                "Labels": {
                    "com.geonemo.rollout.administration": "bootstrap",
                    "com.docker.compose.project": live.PROJECT,
                },
                "HostConfig": {
                    "NetworkMode": network,
                    "ReadonlyRootfs": True,
                    "CapDrop": ["ALL"],
                    "SecurityOpt": ["no-new-privileges:true"],
                    "LogConfig": {
                        "Type": "json-file",
                        "Config": {"max-size": "1m", "max-file": "1"},
                    },
                    "Binds": [self.path + ":/var/run/docker.sock:ro"],
                },
            },
        )
        identifier = created["Id"]
        try:
            self.request("POST", "/containers/" + identifier + "/start")
            status = self.request(
                "POST", "/containers/" + identifier + "/wait?condition=not-running"
            )
            if status["StatusCode"] != 0:
                raise RetentionError("legacy bootstrap deferred")
            raw = self.request("GET", "/containers/" + identifier + "/logs?stdout=1", raw=True)
            # Non-TTY container logs use Docker's 8-byte multiplex headers.
            content = b""
            while raw:
                length = int.from_bytes(raw[4:8], "big")
                content += raw[8 : 8 + length]
                raw = raw[8 + length :]
            return json.loads(content)
        finally:
            if not self.inspect(identifier)["State"]["Running"]:
                self.request("DELETE", "/containers/" + identifier + "?force=false&v=false")


def atomic(path, content, *, mode=0o600):
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex)
    try:
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
        with os.fdopen(fd, "w") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        temporary.unlink(missing_ok=True)


def bootstrap(identifier, engine=None):
    import psycopg

    engine = engine or Engine()
    controller = engine.owned(identifier)
    if (
        live.service_name(controller) != "agent-controller"
        or controller["Config"]["Labels"].get(live.LABEL + ".handoff") == "1"
    ):
        raise RetentionError("bootstrap requires the unmodified canonical controller")
    with psycopg.connect(os.environ["GEONEMO_AGENTS_DATABASE_URL"]) as connection:
        connection.execute("SET LOCAL lock_timeout='100ms'")
        try:
            connection.execute(
                "LOCK TABLE geonemo_agents.deployments, geonemo_agents.runs IN EXCLUSIVE MODE"
            )
        except psycopg.errors.LockNotAvailable:
            return {"status": "busy"}
        active = connection.execute(
            "SELECT EXISTS(SELECT 1 FROM geonemo_agents.runs WHERE status='running') "
            "OR EXISTS(SELECT 1 FROM geonemo_agents.deployments WHERE status='deploying')"
        ).fetchone()[0]
        if active:
            return {"status": "busy"}
        engine.run("update", "--restart=no", identifier)
        if engine.owned(identifier)["State"]["Running"]:
            # Python handles SIGINT even when the legacy process is namespace PID 1.
            # The claim fence proved there is no invocation/provisioning to interrupt.
            engine.run("kill", "--signal", "INT", identifier)
        deadline = time.monotonic() + 3
        while engine.owned(identifier)["State"]["Running"]:
            if time.monotonic() >= deadline:
                return {"status": "pending_exit"}
            time.sleep(0.05)
        cutoff = connection.execute("SELECT extract(epoch FROM clock_timestamp())").fetchone()[0]
        return {"status": "handed_off", "cutoff": float(cutoff)}


LEGACY_BINDINGS = """
import json, psycopg
from geonemo_services.config import get_settings
with psycopg.connect(get_settings().resolve_agents_database_url()) as conn:
    row = conn.execute(
        "SELECT count(*) FROM geonemo_agents.deployments "
        "WHERE created_at <= to_timestamp(%s) AND status NOT IN ('stopped','expired')",
        (CUTOFF,)).fetchone()
print(json.dumps({'bindings':row[0]}))
"""


def reconcile(engine, *, root=ROOT, history=Path("/history/releases.json")):
    state_path = root / "active.json"
    if not state_path.exists():
        return {"status": "waiting_for_live_rollout"}
    receipt = read_json(state_path)
    if not receipt.get("names"):
        return {"status": "waiting_for_live_rollout"}
    if receipt.get("phase") != "accepted":
        # The supervisor's lease is gone: preparation/acceptance was interrupted.
        # Restore known routes, retaining the compatible controller and all turns.
        receipt = live.rollback(receipt, "", engine)
        receipt["phase"] = "accepted"
    containers = engine.containers()
    api = next(c for c in containers if live.service_name(c) == receipt["names"]["services-api"])
    legacy = next((c for c in containers if live.service_name(c) == "agent-controller"), None)
    if (
        legacy
        and legacy["State"]["Running"]
        and legacy["Config"]["Labels"].get(live.LABEL + ".handoff") != "1"
    ):
        try:
            result = engine.bootstrap(api, legacy)
        except RetentionError:
            result = {"status": "deferred"}
        receipt["legacy_handoff"] = result["status"]
        if result["status"] == "handed_off":
            receipt["legacy_cutover_at"] = result["cutoff"]
    elif legacy and not legacy["State"]["Running"] and not receipt.get("legacy_cutover_at"):
        # Conservatively include everything created before the old process exit.
        receipt["legacy_cutover_at"] = time.time()
    if receipt.get("legacy_cutover_at"):
        program = LEGACY_BINDINGS.replace("CUTOFF", repr(receipt["legacy_cutover_at"]))
        try:
            bindings = engine.exec_json(api["Id"], ["python", "-c", program])
            receipt["legacy_bindings"] = bindings["bindings"]
        except RetentionError:
            receipt.pop("legacy_bindings", None)
            receipt["legacy_handoff"] = "bindings_check_deferred"
    ledger_path = root / "retired-images.json"
    ledger = read_json(ledger_path) if ledger_path.exists() else []
    # Persist ownership evidence before deletion: a crash after removal must not
    # leave failed-generation images unknown to the next reconciliation cycle.
    for c in containers:
        labels = c["Config"]["Labels"]
        role = labels.get(live.LABEL + ".role")
        if labels.get(live.LABEL) and role in {"services-api", "console"}:
            item = {
                "commit": labels[live.LABEL],
                "images": {"services" if role == "services-api" else "console": c["Image"]},
            }
            if item not in ledger:
                ledger.append(item)
    atomic(ledger_path, json.dumps(ledger[-4096:]))
    receipt = live.retire(receipt, engine)
    atomic(state_path, json.dumps(receipt))
    if history.exists() and receipt.get("phase") == "accepted":
        document = read_json(history)
        if document.get("releases") and document["releases"][-1]["commit"] == receipt.get(
            "main_sha"
        ):
            own = next(c for c in engine.containers() if live.service_name(c) == ADMIN)
            evidence = {
                "schema_version": 1,
                "status": "recorded",
                "host": document["host"],
                "daemon_id": document["daemon_id"],
                "registry": document["registry"],
                "release": document["releases"][-1],
            }
            report = {"removed": [], "status": "skipped"}
            try:
                with exclusive_lock(history.parent / "retention.lock"):
                    clean(
                        history,
                        evidence,
                        engine,
                        own["Id"],
                        evidence["release"]["job_id"],
                        report,
                        periodic=True,
                        retired_releases=ledger,
                    )
            except RetentionError:
                report["status"] = "deferred"
            receipt["image_cleanup"] = report
    space = os.statvfs("/docker-storage")
    receipt["storage_headroom"] = {
        "free_bytes": space.f_bavail * space.f_frsize,
        "free_inodes": space.f_favail,
        "low": (
            space.f_bavail * space.f_frsize
            < max(5 * 1024**3, space.f_blocks * space.f_frsize // 10)
            or space.f_favail < max(10000, space.f_files // 100)
        ),
    }
    atomic(root / "cleanup.json", json.dumps(receipt))
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap")
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    engine = Engine()
    try:
        host = live.production_host()
    except live.RolloutError as error:
        raise RetentionError(str(error)) from error
    if engine.request("GET", "/info")["Name"] != host:
        raise RetentionError("reconciliation is restricted to the production host")
    if args.bootstrap:
        try:
            print(json.dumps(bootstrap(args.bootstrap, engine)))
        except (psycopg_error_types(), RetentionError):
            print(json.dumps({"status": "deferred"}))
        return
    shutdown = threading.Event()
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, lambda *_: shutdown.set())
    ROOT.mkdir(exist_ok=True)
    while not shutdown.is_set():
        try:
            with (ROOT / "rollout.lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    report = {"status": "deployment_in_progress"}
                else:
                    report = reconcile(
                        engine,
                        history=Path(
                            os.environ.get("GEONEMO_IMAGE_HISTORY_FILE", "/history/releases.json")
                        ),
                    )
            # Report only status/counts. Receipts contain no environment or credentials.
            print(
                json.dumps(
                    {"status": report.get("status"), "retirement": report.get("retirement")}
                ),
                flush=True,
            )
        except (OSError, ValueError, KeyError, StopIteration, RetentionError, live.RolloutError):
            print(json.dumps({"status": "reconciliation_deferred"}), flush=True)
        if args.once:
            break
        shutdown.wait(60)


def psycopg_error_types():
    import psycopg

    return psycopg.Error


if __name__ == "__main__":
    main()

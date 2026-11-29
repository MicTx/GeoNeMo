# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline failure-path tests for private host-local rollout administration."""

from __future__ import annotations

import copy
import importlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from test_live_services_rollout import OLD, SHA, Docker, config, container

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "deploy/production"))
try:
    live = importlib.import_module("live_services_rollout")
    reaper = importlib.import_module("rollout_reconciler")
    supervisor = importlib.import_module("rollout_supervisor")
finally:
    sys.path.pop(0)


class Engine(Docker):
    def bootstrap(self, api, controller):
        self.commands.append(("bootstrap", controller["Id"]))
        return {"status": "busy"}

    def exec_json(self, identifier, command):
        return {"bindings": 0}

    def run(self, *args, input=None):
        result = super().run(*args, input=input)
        if args[0] == "rm":
            self.rows = [c for c in self.rows if c["Id"] != args[1]]
        elif args[0] == "kill":
            next(c for c in self.rows if c["Id"] == args[-1])["State"]["Running"] = False
        return result


def fixture(tmp_path, monkeypatch, *, accepted=True):
    base = config()
    engine = Engine(base)
    model, names = live.generation_config(base, SHA)
    engine.rows.extend(container(n, s) for n, s in model["services"].items())
    engine.rows.append(container(live.ROUTER, {}))
    receipt = {
        "status": "serving",
        "phase": "accepted" if accepted else "awaiting_acceptance",
        "main_sha": SHA,
        "names": names,
        "previous_main_sha": OLD,
        "previous_names": {role: role for role in live.ROLES},
    }
    (tmp_path / "active.json").write_text(json.dumps(receipt))
    monkeypatch.setattr(reaper, "ROOT", tmp_path)
    monkeypatch.setattr(
        reaper.os,
        "statvfs",
        lambda _: SimpleNamespace(
            f_bavail=10**8, f_frsize=4096, f_blocks=10**9, f_favail=10**6, f_files=10**7
        ),
    )
    # The CLI fake keeps files in memory; use the real daemon's atomic route writes.
    engine.volume = lambda image, program, input=None: reaper.Engine.volume(
        engine, image, program, input=input
    )
    return engine, receipt


def test_reconciler_cli_uses_its_installed_namespace_ledger(tmp_path, monkeypatch):
    class Identity:
        def request(self, *_args):
            return {"Name": os.environ["GEONEMO_PRODUCTION_HOST"]}

    histories = []
    monkeypatch.setattr(reaper, "Engine", Identity)
    monkeypatch.setattr(reaper, "ROOT", tmp_path)
    monkeypatch.setattr(reaper.signal, "signal", lambda *_args: None)
    monkeypatch.setattr(sys, "argv", ["reconciler", "--once"])
    monkeypatch.setenv("GEONEMO_IMAGE_HISTORY_FILE", "/history/geonemo-629224-releases.json")

    def reconcile(_engine, *, history):
        histories.append(history)
        return {"status": "serving"}

    monkeypatch.setattr(reaper, "reconcile", reconcile)
    reaper.main()
    assert histories == [Path("/history/geonemo-629224-releases.json")]


def test_failed_candidates_retire_after_connections_drain_and_ledger_precedes_deletion(
    tmp_path, monkeypatch
):
    engine, receipt = fixture(tmp_path, monkeypatch)
    model, _ = live.generation_config(config(), "d" * 40)
    failed = [container(n, s) for n, s in model["services"].items()]
    engine.rows.extend(failed)
    engine.failure = "draining"
    first = reaper.reconcile(engine, root=tmp_path)
    assert first["retirement"] == "pending_connections"
    assert not any(c[0] == "rm" for c in engine.commands)
    ledger = json.loads((tmp_path / "retired-images.json").read_text())
    assert any(r["commit"] == "d" * 40 for r in ledger)
    engine.failure = None
    reaper.reconcile(engine, root=tmp_path)
    # Graceful signal first, removal only after processes exit on a later pass.
    assert all(any(c["Id"] == f["Id"] for c in engine.rows) for f in failed)
    last = reaper.reconcile(engine, root=tmp_path)
    assert {f["Id"] for f in failed} <= set(last["retired"])
    assert set(receipt["names"].values()) <= {c["Id"] for c in engine.rows}
    assert {"services-api", "services-mcp", "console"} <= {c["Id"] for c in engine.rows}
    assert not any("--force" in command or "-f" in command for command in engine.commands)


def test_abandoned_acceptance_restores_routes_preserving_new_execution_owner(tmp_path, monkeypatch):
    engine, receipt = fixture(tmp_path, monkeypatch, accepted=False)
    result = reaper.reconcile(engine, root=tmp_path)
    assert result["phase"] == "accepted"
    assert result["main_sha"] == OLD
    assert result["names"]["services-api"] == "services-api"
    assert result["names"]["agent-controller"] == receipt["names"]["agent-controller"]
    assert "http://services-api:8000" in (tmp_path / "nginx.conf").read_text()
    assert not any(
        c[0] == "kill" and c[-1] == result["names"]["agent-controller"] for c in engine.commands
    )


def test_failed_legacy_binding_check_defers_only_legacy_endpoints(tmp_path, monkeypatch):
    engine, receipt = fixture(tmp_path, monkeypatch)
    receipt["legacy_cutover_at"] = 123
    (tmp_path / "active.json").write_text(json.dumps(receipt))

    def failed(*_):
        raise reaper.RetentionError("private exec failed")

    engine.exec_json = failed
    old = container(
        "old-exited", {"labels": {live.LABEL: "d" * 40, live.LABEL + ".role": "console"}}
    )
    old["State"]["Running"] = False
    engine.rows.append(old)
    result = reaper.reconcile(engine, root=tmp_path)
    assert "legacy_bindings" not in result
    assert old["Id"] in result["retired"]
    assert {"services-api", "services-mcp", "console"} <= {c["Id"] for c in engine.rows}


def test_legacy_endpoints_retire_only_when_bindings_clear_and_not_rollback_target(
    tmp_path, monkeypatch
):
    engine, receipt = fixture(tmp_path, monkeypatch)
    receipt["legacy_cutover_at"] = 123
    receipt["previous_names"] = copy.deepcopy(receipt["names"])
    next(c for c in engine.rows if c["Id"] == "agent-controller")["State"]["Running"] = False
    (tmp_path / "active.json").write_text(json.dumps(receipt))
    first = reaper.reconcile(engine, root=tmp_path)
    assert first["legacy_bindings"] == 0
    assert {"services-api", "services-mcp", "console"} <= set(first["pending_retirement"])
    second = reaper.reconcile(engine, root=tmp_path)
    assert {"services-api", "services-mcp", "console", "agent-controller"} <= (
        set(first["retired"]) | set(second["retired"])
    )


@pytest.mark.parametrize(
    "operation",
    [
        ("rm", "foreign"),
        ("kill", "--signal", "TERM", "foreign"),
        ("update", "--restart=no", "foreign"),
    ],
)
def test_engine_never_mutates_foreign_containers(monkeypatch, operation):
    engine = reaper.Engine()
    monkeypatch.setattr(
        engine,
        "inspect",
        lambda _: {
            "Config": {"Labels": {"com.docker.compose.project": "another-project"}},
            "State": {"Running": False},
        },
    )
    monkeypatch.setattr(engine, "request", lambda *_: pytest.fail("mutation reached Docker"))
    with pytest.raises(reaper.RetentionError, match="another project"):
        engine.run(*operation)


def test_engine_refuses_running_container_removal(monkeypatch):
    engine = reaper.Engine()
    monkeypatch.setattr(engine, "owned", lambda _: {"State": {"Running": True}})
    with pytest.raises(reaper.RetentionError, match="running"):
        engine.run("rm", "active")


def test_storage_headroom_alarm_does_not_kill_live_work(tmp_path, monkeypatch):
    engine, receipt = fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(
        reaper.os,
        "statvfs",
        lambda _: SimpleNamespace(
            f_bavail=1, f_frsize=4096, f_blocks=10**9, f_favail=1, f_files=10**7
        ),
    )
    result = reaper.reconcile(engine, root=tmp_path)
    assert result["storage_headroom"]["low"]
    assert set(receipt["names"].values()) <= {c["Id"] for c in engine.rows}


def test_supervisor_rejects_broken_live_stack_instead_of_cold_deploy(monkeypatch):
    monkeypatch.setenv("CI_COMMIT_BRANCH", "main")
    monkeypatch.setenv("CI_DEFAULT_BRANCH", "main")
    monkeypatch.setenv("CI_COMMIT_REF_PROTECTED", "true")

    class Broken:
        def run(self, *args):
            return (
                os.environ["GEONEMO_PRODUCTION_HOST"]
                if args[-1] == "{{.Name}}"
                else "/var/lib/docker"
            )

        def containers(self):
            return [container("services-live", {})]

    monkeypatch.setattr(supervisor, "Docker", Broken)
    with pytest.raises(live.RolloutError, match="refusing cold"):
        supervisor.main()


def test_deployment_lease_serializes_cleanup_and_expires_without_heartbeat(tmp_path):
    import fcntl
    import subprocess

    program = supervisor.LOCK_PROGRAM.replace("Path('/routes')", f"Path({str(tmp_path)!r})")
    program = program.replace("os.statvfs('/docker-storage')", f"os.statvfs({str(tmp_path)!r})")
    # Task-owned filesystems can be nearly full; headroom refusal is tested separately.
    program = program.replace(
        "if free < max(5 * 1024**3, total // 10) "
        "or space.f_favail < max(10000, space.f_files // 100):",
        "if False:",
    )
    program = program.replace("[], [], 90)", "[], [], 0.2)")
    with subprocess.Popen(
        [sys.executable, "-u", "-c", program],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as lease:
        assert json.loads(lease.stdout.readline())["status"] == "locked"
        with (tmp_path / "rollout.lock").open("a") as lock:
            with pytest.raises(BlockingIOError):
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            lease.wait(timeout=5)
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_deployment_lease_rejects_low_headroom_before_child_work(tmp_path):
    import subprocess

    program = supervisor.LOCK_PROGRAM.replace("Path('/routes')", f"Path({str(tmp_path)!r})")
    program = program.replace(
        "space = os.statvfs('/docker-storage')",
        "from types import SimpleNamespace\n    space = SimpleNamespace("
        "f_bavail=1, f_frsize=4096, f_blocks=10**9, f_favail=1, f_files=10**7)",
    )
    result = subprocess.run([sys.executable, "-u", "-c", program], capture_output=True, text=True)
    assert result.returncode == 1
    assert json.loads(result.stdout)["status"] == "insufficient_docker_headroom"

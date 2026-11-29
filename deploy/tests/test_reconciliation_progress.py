# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib.abc
import importlib.util
import inspect
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

SPEC = importlib.util.spec_from_file_location(
    "geonemo_reconciliation_progress",
    Path(__file__).parents[2] / "deploy/images/nemo-platform/reconciliation_progress.py",
)
assert SPEC and SPEC.loader
progress = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(progress)


def runtime(lookup):
    class Backend:
        def check_step_is_terminal(self, job, step_name, workspace):
            return lookup(job, step_name, workspace)

    class Reconciler:
        def __init__(self, operation):
            self.operation = operation
            self.beats = []

        def emit_heartbeat(self):
            self.beats.append(threading.current_thread().name)

        def step(self):
            return self.operation()

    progress.install(Reconciler, Backend)
    return Reconciler, Backend


def test_long_cleanup_queue_keeps_real_progress_with_existing_six_second_limit():
    now = last = 0.0
    unhealthy = []

    def lookup(*_):
        nonlocal now
        now += 0.33
        unhealthy.append(now - last > 6)
        return True

    Reconciler, Backend = runtime(lookup)
    backend = Backend()
    reconciler = Reconciler(
        lambda: [backend.check_step_is_terminal("job", "step", "workspace") for _ in range(32)]
    )

    def beat():
        nonlocal last
        last = now

    reconciler.emit_heartbeat = beat
    assert all(reconciler.step())
    assert now > 10
    assert not any(unhealthy)


def test_single_blocked_lookup_still_exceeds_unchanged_health_deadline():
    health = []

    def blocked(*_):
        # Observe the heartbeat while an individual operation has not returned.
        health.append(len(reconciler.beats) == 0)
        raise TimeoutError("blocked beyond six seconds")

    Reconciler, Backend = runtime(blocked)
    backend = Backend()
    reconciler = Reconciler(lambda: backend.check_step_is_terminal("job", "step", "workspace"))
    with pytest.raises(TimeoutError):
        reconciler.step()
    assert health == [True]
    assert not reconciler.beats


@pytest.mark.parametrize("terminal", [True, False])
def test_completed_lookup_preserves_result_and_only_beats_in_reconciliation(terminal):
    seen = []

    def lookup(*args):
        seen.append(args)
        return terminal

    Reconciler, Backend = runtime(lookup)
    backend = Backend()
    reconciler = Reconciler(lambda: backend.check_step_is_terminal("j", "s", "w"))
    assert backend.check_step_is_terminal("outside", "s", "w") is terminal
    assert not reconciler.beats
    assert reconciler.step() is terminal
    assert len(reconciler.beats) == 1
    assert backend.check_step_is_terminal("after", "s", "w") is terminal
    assert len(reconciler.beats) == 1
    assert seen == [("outside", "s", "w"), ("j", "s", "w"), ("after", "s", "w")]


def test_exception_resets_context_before_later_unrelated_lookup():
    def lookup(job, *_):
        if job == "bad":
            raise ValueError("lookup failed")
        return True

    Reconciler, Backend = runtime(lookup)
    backend = Backend()
    reconciler = Reconciler(lambda: backend.check_step_is_terminal("bad", "s", "w"))
    with pytest.raises(ValueError):
        reconciler.step()
    assert backend.check_step_is_terminal("good", "s", "w")
    assert not reconciler.beats


def test_concurrent_reconcilers_do_not_report_progress_for_each_other():
    barrier = threading.Barrier(2)

    def lookup(*_):
        barrier.wait(timeout=5)
        return True

    Reconciler, Backend = runtime(lookup)
    backend = Backend()
    instances = [
        Reconciler(lambda: backend.check_step_is_terminal("j", "s", "w")) for _ in range(2)
    ]
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert all(pool.map(lambda r: r.step(), instances))
    assert all(len(r.beats) == 1 for r in instances)
    assert instances[0].beats != instances[1].beats


def test_nested_reconciliation_restores_outer_progress_callback():
    Reconciler, Backend = runtime(lambda *_: True)
    backend = Backend()
    inner = Reconciler(lambda: backend.check_step_is_terminal("inner", "s", "w"))

    def outer_step():
        inner.step()
        return backend.check_step_is_terminal("outer", "s", "w")

    outer = Reconciler(outer_step)
    assert outer.step()
    assert len(inner.beats) == len(outer.beats) == 1


def test_installation_is_idempotent_and_changed_contract_fails_before_mutation():
    Reconciler, Backend = runtime(lambda *_: True)
    before = Reconciler.step, Backend.check_step_is_terminal
    progress.install(Reconciler, Backend)
    assert before == (Reconciler.step, Backend.check_step_is_terminal)

    class ChangedReconciler:
        def step(self, changed):
            pass

        def emit_heartbeat(self):
            pass

    original = ChangedReconciler.step
    with pytest.raises(RuntimeError, match="contract changed"):
        progress.install(ChangedReconciler, Backend)
    assert ChangedReconciler.step is original


def test_startup_defers_reconciler_patch_until_framework_loads_its_configuration():
    source = (
        Path(__file__).parents[2] / "deploy/images/nemo-platform/sitecustomize.py"
    ).read_text()
    # Execute the real import hook without requiring private framework packages.
    hook = source[source.index("_JOBS_BACKEND_MODULE = ") :]
    hook = hook[: hook.index("start_resource_snapshotter()")]
    fake_sys = SimpleNamespace(modules={}, meta_path=[])
    namespace = {
        "Any": object,
        "sys": fake_sys,
        "inspect": inspect,
        "importlib": importlib,
        "install_backend": progress.install_backend,
        "install_reconciler": progress.install_reconciler,
        "install_reconciliation_progress": lambda: pytest.fail("eager framework import"),
    }
    exec(compile(hook, "sitecustomize-hook", "exec"), namespace)
    assert len(fake_sys.meta_path) == 1
    assert not fake_sys.modules
    configuration_ready = False

    class Reconciler:
        def step(self):
            assert configuration_ready
            return "configured"

        def emit_heartbeat(self):
            pass

    class FrameworkLoader:
        def exec_module(self, module):
            assert configuration_ready
            assert not getattr(Reconciler.step, "_geonemo_cleanup_progress", False)
            module.JobReconciler = Reconciler

    configuration_ready = True
    module = ModuleType("nmp.core.jobs.controllers.reconciler")
    namespace["_JobsPatchLoader"](FrameworkLoader()).exec_module(module)
    assert getattr(Reconciler.step, "_geonemo_cleanup_progress", False)
    assert Reconciler().step() == "configured"

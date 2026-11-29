# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from concurrent.futures import ThreadPoolExecutor

import pytest

from geonemo.tools.gpu_admission import GpuAdmissionStore, GpuPolicyConflict, GpuUnavailable


@pytest.fixture
def store(tmp_path):
    result = GpuAdmissionStore(tmp_path / "gpu.sqlite3")
    result.initialize(["GPU-one", "GPU-two"])
    return result


def test_restart_preserves_disabled_and_outside_pool_cannot_enable(store):
    store.set_enabled("GPU-one", False, 1, "operator")
    store.initialize(["GPU-one", "GPU-two"])
    assert not store.policy()["devices"][0]["enabled"]
    with pytest.raises(GpuUnavailable):
        store.set_enabled("GPU-other", True, 2, "operator")
    with pytest.raises(GpuPolicyConflict):
        store.set_enabled("GPU-two", False, 1, "operator")


def test_disable_drains_active_and_blocks_new_requests(store):
    store.admit("GPU-one", "running", {"kind": "tool"})
    store.set_enabled("GPU-one", False, 1, "operator")
    assert store.admit("GPU-one", "running", {"kind": "tool"})
    with pytest.raises(GpuUnavailable):
        store.admit("GPU-one", "new", {"kind": "tool"})
    store.finish("running")
    assert store.active() == []
    assert store.history()[0]["outcome"] == "completed"
    with pytest.raises(GpuPolicyConflict):
        store.admit("GPU-one", "running", {"kind": "tool"})


def test_multiple_process_connections_serialize_disable_and_admit(store):
    def submit(index):
        try:
            GpuAdmissionStore(store.path).admit("GPU-one", str(index), {})
            return True
        except GpuUnavailable:
            return False

    with ThreadPoolExecutor(max_workers=8) as executor:
        first = list(executor.map(submit, range(20)))
        store.set_enabled("GPU-one", False, 1, "operator")
        after = list(executor.map(submit, range(20, 40)))
    assert all(first)
    assert not any(after)
    assert len(store.active()) == 20


def test_pool_reconfiguration_retains_toggle_choices(store):
    store.set_enabled("GPU-one", False, 1, "operator")
    store.initialize(["GPU-one", "GPU-three"])
    devices = {row["uuid"]: row for row in store.policy()["devices"]}
    assert devices["GPU-three"]["enabled"]
    assert not devices["GPU-two"]["selected"]
    assert not devices["GPU-one"]["enabled"]


def test_history_age_limit_never_expires_active_uncertain_work(store, monkeypatch):
    import time

    store.admit("GPU-one", "finished", {})
    store.finish("finished")
    store.admit("GPU-two", "uncertain", {})
    future = time.time() + 8 * 86400
    monkeypatch.setattr("geonemo.tools.gpu_admission.time.time", lambda: future)
    assert [row["id"] for row in store.history()] == ["uncertain"]
    assert [row["id"] for row in store.active()] == ["uncertain"]

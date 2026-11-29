# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path

import pytest

POLICY = Path(__file__).parents[2] / "deploy" / "images" / "nemo-platform" / "gpu_policy.py"


def _policy():
    spec = importlib.util.spec_from_file_location("geonemo_test_gpu_policy", POLICY)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_same_workload_reuses_its_gpu_during_drift_recovery() -> None:
    policy = _policy()
    assignments = {0: None, 1: None}

    assert policy.allocate_gpu(assignments, "default/observer", 1) == [0]
    assert policy.allocate_gpu(assignments, "default/observer", 1) == [0]
    assert assignments == {0: "default/observer", 1: None}


def test_distinct_workloads_receive_distinct_single_gpu_assignments() -> None:
    policy = _policy()
    assignments = {0: None, 1: None}

    assert policy.allocate_gpu(assignments, "default/observer", 1) == [0]
    assert policy.allocate_gpu(assignments, "default/reporter", 1) == [1]
    with pytest.raises(RuntimeError, match="available 0 out of 2 total"):
        policy.allocate_gpu(assignments, "default/fusion", 1)


def test_recovery_fails_closed_if_a_workload_changes_gpu_count() -> None:
    policy = _policy()
    assignments = {0: "default/observer", 1: None}

    with pytest.raises(RuntimeError, match="already owns 1 GPU"):
        policy.allocate_gpu(assignments, "default/observer", 2)


@pytest.mark.parametrize(
    "inventory,expected",
    [("0, GPU-zero\n", [0]), ("0, GPU-zero\n2, GPU-two\n7, GPU-seven\n", [0, 2, 7])],
)
def test_gpu_discovery_preserves_unrestricted_driver_ids(monkeypatch, inventory, expected):
    policy = _policy()
    monkeypatch.delenv("GEONEMO_NEMO_GPU_DEVICE_MAP", raising=False)
    monkeypatch.setattr(
        policy.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, inventory)
    )
    assert policy.physical_gpu_ids() == expected


def test_restricted_gpu_dispatch_uses_verified_uuid_mapping(monkeypatch):
    policy = _policy()
    monkeypatch.setenv("GEONEMO_NEMO_GPU_DEVICE_MAP", '{"GPU-reserved":4}')
    monkeypatch.setattr(
        policy.subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(a, 0, "0, GPU-reserved\n"),
    )
    ids = policy.physical_gpu_ids()
    assert ids == [4]
    assert policy.allocate_gpu(dict.fromkeys(ids), "staging", 1) == [4]
    monkeypatch.setenv("GEONEMO_NEMO_GPU_DEVICE_MAP", '{"GPU-another":4}')
    with pytest.raises(RuntimeError, match="UUID differs"):
        policy.physical_gpu_ids()


@pytest.mark.parametrize(
    "inventory", ["0, GPU-one\n0, GPU-two\n", "not-an-index, GPU-one\n", "-1, GPU-one\n"]
)
def test_gpu_discovery_rejects_invalid_host_inventory(monkeypatch, inventory):
    policy = _policy()
    monkeypatch.delenv("GEONEMO_NEMO_GPU_DEVICE_MAP", raising=False)
    monkeypatch.setattr(
        policy.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, inventory)
    )
    with pytest.raises(RuntimeError, match="physical device ID"):
        policy.physical_gpu_ids()


def test_reserved_uuid_is_removed_from_both_platform_inventories(monkeypatch):
    policy = _policy()
    monkeypatch.setenv("GEONEMO_NEMO_GPU_RESERVED_UUIDS", '["GPU-clay"]')
    monkeypatch.delenv("GEONEMO_NEMO_GPU_DEVICE_MAP", raising=False)
    monkeypatch.setattr(
        policy.subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(a, 0, "0, GPU-agent\n7, GPU-clay\n"),
    )
    assert policy.physical_gpu_ids() == [0]
    assert policy.allocate_gpu(dict.fromkeys(policy.physical_gpu_ids()), "agent", 1) == [0]


@pytest.mark.parametrize("reserved", ['["GPU-missing"]', '["GPU-clay","GPU-clay"]', "{}"])
def test_reservation_rejects_invalid_or_missing_gpu(monkeypatch, reserved):
    policy = _policy()
    monkeypatch.setenv("GEONEMO_NEMO_GPU_RESERVED_UUIDS", reserved)
    monkeypatch.delenv("GEONEMO_NEMO_GPU_DEVICE_MAP", raising=False)
    monkeypatch.setattr(
        policy.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, "7, GPU-clay\n")
    )
    with pytest.raises(RuntimeError, match="reserved GPU"):
        policy.physical_gpu_ids()


def test_reservation_cannot_fail_open_when_nvml_is_unavailable(monkeypatch):
    policy = _policy()
    monkeypatch.setenv("GEONEMO_NEMO_GPU_RESERVED_UUIDS", '["GPU-clay"]')

    def broken(*args, **kwargs):
        raise OSError("driver unavailable")

    monkeypatch.setattr(policy.subprocess, "run", broken)
    with pytest.raises(RuntimeError, match="inventory is unavailable"):
        policy.physical_gpu_ids()


def test_recovered_shared_owners_reuse_only_their_existing_device():
    policy = _policy()
    assignments = {0: 'geonemo-shared-gpu:["one","two"]', 2: None}
    assert policy.allocate_gpu(assignments, "one", 1) == [0]
    assert policy.allocate_gpu(assignments, "two", 1) == [0]
    assert policy.allocate_gpu(assignments, "new", 1) == [2]
    assert assignments[0] == 'geonemo-shared-gpu:["one","two"]'

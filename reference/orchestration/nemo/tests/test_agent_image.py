# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from copy import deepcopy

import pytest

from ci.verify_agent_image import MAX_IMAGE_BYTES, MAX_ROLE_BYTES, verify_image

REFERENCE = "registry.example/runtime@sha256:" + "a" * 64


def images() -> tuple[dict, dict]:
    base = {"RootFS": {"Layers": ["shared-1", "shared-2"]}, "Size": 400 * 1024 * 1024}
    role = {
        "RootFS": {"Layers": ["shared-1", "shared-2", "role-source"]},
        "Size": base["Size"] + 1024 * 1024,
        "Config": {"Labels": {"com.geonemo.agent.runtime-image": REFERENCE}},
    }
    return base, role


def test_report_counts_shared_base_once_and_small_role_increment() -> None:
    base, role = images()
    report = verify_image(base, role, REFERENCE)
    assert report["shared_layer_count"] == 2
    assert report["role_bytes"] == 1024 * 1024
    assert report["runtime_bytes"] == base["Size"]


@pytest.mark.parametrize("change", ["layers", "digest", "role_budget", "total_budget"])
def test_gate_rejects_unshared_or_oversized_images(change: str) -> None:
    base, original = images()
    role = deepcopy(original)
    if change == "layers":
        role["RootFS"]["Layers"][0] = "rebuilt-dependencies"
    elif change == "digest":
        role["Config"]["Labels"]["com.geonemo.agent.runtime-image"] = "runtime:latest"
    elif change == "role_budget":
        role["Size"] = base["Size"] + MAX_ROLE_BYTES + 1
    else:
        role["Size"] = MAX_IMAGE_BYTES + 1
    with pytest.raises(ValueError):
        verify_image(base, role, REFERENCE)

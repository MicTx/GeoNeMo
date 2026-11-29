# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The production host, GPU devices and release registry the deployment expects, as fixtures.

A production deployment takes them from CI/CD variables. These values are not real.
"""

import json

import pytest

PRODUCTION_HOST = "production.example.test"
RELEASE_REGISTRY = "registry.example.test/geonemo/release"
GPU_DEVICES = {str(i): f"GPU-00000000-0000-0000-0000-00000000000{i}" for i in range(1, 6)}


@pytest.fixture(autouse=True)
def production_site(monkeypatch, tmp_path_factory):
    devices = tmp_path_factory.mktemp("site") / "gpu-devices.json"
    devices.write_text(json.dumps(GPU_DEVICES))
    monkeypatch.setenv("GEONEMO_PRODUCTION_HOST", PRODUCTION_HOST)
    monkeypatch.setenv("GEONEMO_RELEASE_REGISTRY", RELEASE_REGISTRY)
    monkeypatch.setenv("GEONEMO_PRODUCTION_GPU_DEVICES", str(devices))
    return PRODUCTION_HOST

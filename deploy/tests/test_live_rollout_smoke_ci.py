# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify live-rollout smoke accepts only published immutable CI images."""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
KEY = "a" * 64
IMAGE = "sha256:" + "b" * 64
REF = "registry.test/project/ci-cache-review/services:content-" + KEY


@pytest.fixture
def smoke(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "deploy/production"))
    spec = importlib.util.spec_from_file_location(
        "rollout_smoke_ci", ROOT / "deploy/production/smoke-live-rollout.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Docker:
    def __init__(self):
        self.detail = {
            "Id": IMAGE,
            "Config": {"Labels": {"com.geonemo.ci.schema": "1", "com.geonemo.ci.input": KEY}},
            "RepoDigests": [REF.rsplit(":", 1)[0] + "@sha256:" + "c" * 64],
        }
        self.calls = []

    def request(self, method, path):
        self.calls.append((method, path))
        assert (method, path) == ("GET", "/images/" + IMAGE + "/json")
        return copy.deepcopy(self.detail)


def test_rollout_accepts_exact_published_immutable_ci_image(smoke):
    smoke.validate_smoke_image(Docker(), IMAGE, REF)


@pytest.mark.parametrize("reference", ["services:latest", "geonemo-services-ci-10:smoke", REF])
def test_rollout_refuses_mutable_or_non_id_image(smoke, reference):
    docker = Docker()
    with pytest.raises(RuntimeError):
        smoke.validate_smoke_image(docker, reference, REF)
    assert not docker.calls


@pytest.mark.parametrize("mismatch", ["input", "schema", "id", "repository", "unpublished"])
def test_rollout_refuses_wrong_or_unpublished_provenance(smoke, mismatch):
    docker = Docker()
    if mismatch in {"input", "schema"}:
        docker.detail["Config"]["Labels"]["com.geonemo.ci." + mismatch] = "different"
    elif mismatch == "id":
        docker.detail["Id"] = "sha256:" + "d" * 64
    elif mismatch == "repository":
        docker.detail["RepoDigests"] = ["registry.test/project/services@sha256:" + "c" * 64]
    else:
        docker.detail["RepoDigests"] = []
    with pytest.raises(RuntimeError):
        smoke.validate_smoke_image(docker, IMAGE, REF)


def test_rollout_fixtures_belong_to_exact_parent_job(smoke):
    labels = smoke.fixture_labels("geonemo-services-ci-10-rollout")
    assert labels == {
        "com.docker.compose.project": "geonemo-services-ci-10-rollout",
        "com.geonemo.ci.stack": "geonemo-services-ci-10",
    }
    with pytest.raises(RuntimeError):
        smoke.fixture_labels("geonemo-production-rollout")

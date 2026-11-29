# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import docker
import pytest

ROOT = Path(__file__).parents[2]
spec = importlib.util.spec_from_file_location(
    "registry_probe", ROOT / "deploy/images/nemo-platform/verify_registry_access.py"
)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)
IMAGE = "registry.test/group/services/worker@sha256:" + "a" * 64


def test_exact_digest_uses_read_only_registry_inspection():
    seen = []

    def inspect(image):
        seen.append(image)
        return {"Descriptor": {"digest": "sha256:" + "a" * 64}}

    probe.check_image(IMAGE, SimpleNamespace(api=SimpleNamespace(inspect_distribution=inspect)))
    assert seen == [IMAGE]


@pytest.mark.parametrize("digest", [None, "sha256:" + "b" * 64])
def test_registry_must_verify_the_configured_digest(digest):
    client = SimpleNamespace(api=SimpleNamespace(inspect_distribution=lambda _: {
        "Descriptor": {"digest": digest},
    }))
    with pytest.raises(probe.RegistryAccessError, match="registry_digest_unverified"):
        probe.check_image(IMAGE, client)


def test_missing_pull_grant_is_not_hidden_by_cached_image_or_exception_text():
    def inaccessible(_):
        raise docker.errors.APIError("private-key provider payload")

    client = SimpleNamespace(api=SimpleNamespace(inspect_distribution=inaccessible))
    with pytest.raises(probe.RegistryAccessError) as error:
        probe.check_image(IMAGE, client)
    assert str(error.value) == "registry_digest_inaccessible"


def test_mutable_tag_fails_before_contacting_docker():
    with pytest.raises(probe.RegistryAccessError, match="not_pinned"):
        probe.check_image("registry.test/group/worker:main", None)


@pytest.mark.parametrize("failed", [False, True])
def test_cli_closes_non_context_manager_sdk_and_emits_only_safe_result(monkeypatch, capsys, failed):
    closed = []

    def inspect(_):
        if failed:
            raise docker.errors.APIError("private-key provider payload")
        return {"Descriptor": {"digest": "sha256:" + "a" * 64}}

    client = SimpleNamespace(api=SimpleNamespace(inspect_distribution=inspect),
                             close=lambda: closed.append(True))
    monkeypatch.setattr(probe.docker, "from_env", lambda: client)
    monkeypatch.setattr("sys.argv", ["registry-probe", IMAGE])
    if failed:
        with pytest.raises(SystemExit) as error:
            probe.main()
        assert error.value.code == 1
    else:
        probe.main()
    result = capsys.readouterr().out
    assert "private-key" not in result
    assert json.loads(result)["status"] == ("failed" if failed else "ready")
    assert closed == [True]

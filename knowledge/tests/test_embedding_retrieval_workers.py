# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Extension admission/protocol tests; Docker execution is never enabled by these fixtures."""

import base64
import json
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import pytest

from geonemo.knowledge.embedding_retrieval.contracts import RetrievalError, canonical
from geonemo.knowledge.embedding_retrieval.reference import TextChunks
from geonemo.knowledge.embedding_retrieval.workers import (
    DockerSandbox,
    EnabledTools,
    HostedEncoder,
    HostedPreparer,
    ToolDescriptor,
)
from test_embedding_retrieval_core import setup as core_setup

setup = core_setup
IMAGE = "registry.example/extension@sha256:" + "a" * 64


def descriptor(**kwargs):
    return ToolDescriptor("extension", IMAGE, "/usr/local/bin/extension", **kwargs)


def test_extension_requires_immutable_package_and_bounded_resources():
    with pytest.raises(ValueError, match="immutable"):
        ToolDescriptor("tool", "registry.example/tool:latest", "/entrypoint")
    with pytest.raises(ValueError, match="resource"):
        descriptor(timeout_seconds=0)
    with pytest.raises(ValueError, match="identity"):
        DockerSandbox(expected_daemon_id="", host="tcp://remote:2375")


def test_disabled_extension_never_launches():
    def unexpected(*args):
        pytest.fail("disabled tool executed")

    tools = EnabledTools([descriptor()], launch=unexpected, admit=lambda d: nullcontext())
    tools.enabled.clear()
    with pytest.raises(RetrievalError, match="not enabled"):
        tools.invoke("extension", {"operation": "prepare"})


def test_extension_disable_during_admission_is_rechecked():
    def unexpected(*args):
        pytest.fail("disabled tool executed")

    def revoke(desc):
        tools.enabled.clear()
        return nullcontext()

    tools = EnabledTools([descriptor()], launch=unexpected, admit=revoke)
    with pytest.raises(RetrievalError, match="disabled before"):
        tools.invoke("extension", {"operation": "prepare"})


def test_protocol_limits_are_applied_before_launch_and_after_response():
    calls = []

    def oversized(desc, payload):
        calls.append(1)
        return b"x" * 33

    tools = EnabledTools(
        [descriptor(max_input_bytes=128, max_output_bytes=32)],
        launch=oversized,
        admit=lambda d: nullcontext(),
    )
    with pytest.raises(RetrievalError, match="input exceeds"):
        tools.invoke("extension", {"value": "x" * 128})
    assert calls == []
    with pytest.raises(RetrievalError, match="output exceeds"):
        tools.invoke("extension", {"operation": "prepare"})
    assert calls == [1]


def test_host_mismatch_prevents_container_creation(monkeypatch):
    calls = []

    def command(args, **kwargs):
        calls.append(args)
        return SimpleNamespace(stdout="different-daemon\n")

    monkeypatch.setattr("subprocess.run", command)
    sandbox = DockerSandbox(expected_daemon_id="admitted-daemon")
    with pytest.raises(RetrievalError, match="admitted host"):
        sandbox(descriptor(), b"{}")
    assert len(calls) == 1
    assert "info" in calls[0]
    assert "run" not in calls[0]


def test_hosted_preparation_preserves_service_controlled_provenance(setup):
    source, original = setup[1], setup[2]
    recipe = replace(original, package_digest=IMAGE)

    def launch(desc, payload):
        request = json.loads(payload)
        assert request["source"]["source_id"] == source.source_id
        assert request["recipe"]["package_digest"] == IMAGE
        return canonical(
            {
                "protocol": "geonemo-extension-v1",
                "representations": [
                    {
                        "locator": {"start": 0, "end": 7},
                        "content_base64": base64.b64encode(b"coastal").decode(),
                    }
                ],
            }
        ).encode()

    tools = EnabledTools([descriptor()], launch=launch, admit=lambda d: nullcontext())
    prepared = list(HostedPreparer(tools, "extension").prepare(source, b"coastal", recipe))
    assert prepared[0].representation.source == source
    assert prepared[0].representation.recipe_id == recipe.id
    assert prepared[0].value == b"coastal"
    assert json.loads(prepared[0].execution_json)["image"] == IMAGE
    with pytest.raises(ValueError, match="pinned"):
        list(HostedPreparer(tools, "extension").prepare(source, b"coastal", original))


def test_hosted_encoder_checks_space_and_actual_vectors(setup):
    source, recipe, space = setup[1:4]
    inputs = list(TextChunks().prepare(source, b"coastal observations", recipe))
    returned_space = [space.id]

    def launch(desc, payload):
        request = json.loads(payload)
        assert request["role"] == "document"
        return canonical(
            {
                "protocol": "geonemo-extension-v1",
                "space_id": returned_space[0],
                "vectors": [[1.0] * space.dimension],
            }
        ).encode()

    tools = EnabledTools([descriptor()], launch=launch, admit=lambda d: nullcontext())
    encoder = HostedEncoder(tools, "extension")
    assert len(encoder.encode(inputs, space, role="document")[0]) == space.dimension
    returned_space[0] = "same-dimension-different-model"
    with pytest.raises(ValueError, match="different space"):
        encoder.encode(inputs, space, role="document")
    tools.descriptors["extension"] = replace(descriptor(), image=IMAGE.replace("a" * 64, "b" * 64))
    with pytest.raises(RetrievalError, match="package changed"):
        encoder.encode(inputs, space, role="document")

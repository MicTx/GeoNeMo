# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from types import SimpleNamespace

import pytest

from geonemo_agents.package_compat import patch_templates


def test_locked_templates_keep_non_root_without_recursive_mutation() -> None:
    original = """\
LABEL com.nemo.agent.contract-version="{{ contract_version | dockerfile_escape }}"
COPY ./ /workspace
RUN userdel -rf ubuntu && chown -R agent:agent /workspace
ENTRYPOINT ["sh", "-c", "exec python -m nemo_agents_plugin.fabric.server --port 8000"]
"""
    module = SimpleNamespace(
        NAT_DOCKERFILE_TEMPLATE=original,
        FABRIC_DOCKERFILE_TEMPLATE=original,
    )

    patch_templates(module)
    patch_templates(module)

    for rendered in (
        module.NAT_DOCKERFILE_TEMPLATE,
        module.FABRIC_DOCKERFILE_TEMPLATE,
    ):
        assert "COPY --chown=1000:1000 ./ /workspace" in rendered
        assert "userdel -f ubuntu" in rendered
        assert "chown agent:agent /workspace" in rendered
        assert "userdel -rf" not in rendered
        assert "chown -R" not in rendered
        assert 'com.geonemo.agent.scope-contract="geonemo-agent-scope/v3"' in rendered
        assert "exec geonemo-runtime python -m nemo_agents_plugin.fabric.server" in rendered


def test_runtime_projection_preserves_native_server_and_rejects_changed_template() -> None:
    template = """FROM ubuntu
RUN uv pip install --no-sources platform .
LABEL org.opencontainers.image.title="{{ agent_name | dockerfile_escape }}"
LABEL com.nemo.agent.contract-version="{{ contract_version | dockerfile_escape }}"
RUN chown -R agent:agent /workspace
USER agent
ENTRYPOINT ["sh", "-c", "exec python -m nemo_agents_plugin.fabric.server --port 8000"]
"""
    reference = "registry.example/runtime@sha256:" + "a" * 64
    module = SimpleNamespace(FABRIC_DOCKERFILE_TEMPLATE=template)
    patch_templates(module, runtime_image=reference)
    rendered = module.FABRIC_DOCKERFILE_TEMPLATE
    assert rendered.startswith(f"FROM {reference}\n")
    assert "--network=none" in rendered
    assert "--no-deps --no-build-isolation" in rendered
    assert "nemo-relay --version" not in rendered
    assert "[nemo-agents-plugin]" not in rendered
    assert "exec geonemo-runtime python -m nemo_agents_plugin.fabric.server" in rendered
    assert "USER agent" in rendered
    with pytest.raises(ValueError, match="template changed"):
        patch_templates(
            SimpleNamespace(FABRIC_DOCKERFILE_TEMPLATE="new template"), runtime_image=reference
        )


@pytest.mark.parametrize(
    "image", ["registry/runtime:latest", "bad\nRUN whoami", "repo@sha256:xyz"]
)
def test_runtime_projection_requires_safe_immutable_reference(image: str) -> None:
    with pytest.raises(ValueError, match="repository@sha256"):
        patch_templates(SimpleNamespace(), runtime_image=image)


def test_ci_content_label_contains_only_valid_input_hash(monkeypatch) -> None:
    key = "a" * 64
    monkeypatch.setenv("GEONEMO_CI_INPUT_SHA256", key)
    module = SimpleNamespace(NAT_DOCKERFILE_TEMPLATE="FROM base\n")
    patch_templates(module)
    assert f'com.geonemo.ci.input="{key}"' in module.NAT_DOCKERFILE_TEMPLATE
    assert 'com.geonemo.ci.schema="1"' in module.NAT_DOCKERFILE_TEMPLATE
    assert "CI_JOB_ID" not in module.NAT_DOCKERFILE_TEMPLATE


def test_ci_content_label_rejects_dockerfile_injection(monkeypatch) -> None:
    monkeypatch.setenv("GEONEMO_CI_INPUT_SHA256", 'bad"\nRUN whoami')
    with pytest.raises(ValueError, match="full SHA256"):
        patch_templates(SimpleNamespace(NAT_DOCKERFILE_TEMPLATE="FROM base\n"))

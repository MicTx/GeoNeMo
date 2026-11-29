# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Narrow fixes for the locked NeMo Platform 0.5 agent image template."""

import os
import re
from typing import Any

_RUNTIME_IMAGE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]*@sha256:[0-9a-f]{64}")

_TEMPLATE_NAMES = ("NAT_DOCKERFILE_TEMPLATE", "FABRIC_DOCKERFILE_TEMPLATE")
_PATCHES = (
    ("COPY ./ /workspace", "COPY --chown=1000:1000 ./ /workspace"),
    ("userdel -rf", "userdel -f"),
    ("chown -R agent:agent /workspace", "chown agent:agent /workspace"),
    (
        'com.nemo.agent.contract-version="{{ contract_version | dockerfile_escape }}"',
        'com.nemo.agent.contract-version="{{ contract_version | dockerfile_escape }}" '
        '\\\n      com.geonemo.agent.scope-contract="geonemo-agent-scope/v3"',
    ),
    (
        "exec python -m nemo_agents_plugin.fabric.server",
        "exec geonemo-runtime python -m nemo_agents_plugin.fabric.server",
    ),
)


def patch_templates(template_module: Any, *, runtime_image: str | None = None) -> None:
    """Apply reviewed ownership, provenance, and startup guards to locked templates.

    Platform 0.5 copies the complete virtual environment into ``/workspace``
    and then recursively deletes a base-image home and chowns that entire tree.
    On shared builders the final layer can take many minutes. Numeric COPY
    ownership gives the future non-root user ownership of source files before
    that user exists; the already world-readable virtualenv needs no recursive
    ownership mutation.
    """

    if getattr(template_module, "_geonemo_nonrecursive_user_setup", False):
        return
    runtime_image = runtime_image or os.environ.get("GEONEMO_AGENT_RUNTIME_IMAGE", "")
    if runtime_image and _RUNTIME_IMAGE.fullmatch(runtime_image) is None:
        raise ValueError("GEONEMO_AGENT_RUNTIME_IMAGE must be a repository@sha256 digest")
    for name in _TEMPLATE_NAMES:
        template = getattr(template_module, name, None)
        if not isinstance(template, str):
            continue
        for original, replacement in _PATCHES:
            template = template.replace(original, replacement)
        if name == "FABRIC_DOCKERFILE_TEMPLATE" and runtime_image:
            _, separator, labels = template.partition("LABEL org.opencontainers.image.title=")
            if not separator or "uv pip install --no-sources" not in template:
                raise ValueError(
                    "locked Platform Fabric template changed; review runtime projection"
                )
            # All third-party dependencies and the bridge are already in the shared
            # base. Only this immutable role bundle is installed here, offline.
            template = (
                f"FROM {runtime_image}\n"
                "USER 0:0\nWORKDIR /workspace\n"
                "COPY --chown=1000:1000 ./ /workspace\n"
                "RUN --network=none uv pip install --python /workspace/.venv/bin/python "
                "--no-deps --no-build-isolation .\n"
                f'LABEL com.geonemo.agent.runtime-image="{runtime_image}"\n'
                + separator
                + labels
            )
        # CI content identity is stable across retries and contains no job ID.
        ci_input = os.environ.get("GEONEMO_CI_INPUT_SHA256", "")
        if ci_input:
            if re.fullmatch(r"[0-9a-f]{64}", ci_input) is None:
                raise ValueError("GEONEMO_CI_INPUT_SHA256 must be a full SHA256")
            template += f'\nLABEL com.geonemo.ci.schema="1" com.geonemo.ci.input="{ci_input}"\n'
        setattr(template_module, name, template)
    template_module._geonemo_nonrecursive_user_setup = True


def install() -> None:
    """Patch only when the locked NeMo agent packaging module is installed."""

    try:
        from nemo_agents_plugin.container import template
    except ImportError:
        return
    patch_templates(template)

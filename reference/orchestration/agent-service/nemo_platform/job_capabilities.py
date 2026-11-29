# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reviewed capabilities of the exact private NeMo Platform Jobs image.

The GPU job backend configuration for agent and tool jobs alike (formerly agents/capabilities.py).
Each job family's GPU count is a ``<family>_gpu_count`` key, and the part that runs the
family says which count it needs (decision P134).

The agent service's own copy of tools' ``platform_jobs.py`` (decision P154), so the
part does not import tools (rule R1). ``tests/test_platform_parity.py`` checks that both
read the reviewed document the same way.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

_BASE_KEYS = frozenset(
    {
        "platform_version",
        "docker_jobs_supported",
        "agent_invocation_supported",
        "agent_invocation_reason",
        "default_task_image",
    }
)
_GPU_COUNT = re.compile(r"^([a-z][a-z0-9]*)_gpu_count$")


@dataclass(frozen=True)
class PlatformJobCapabilities:
    platform_version: str
    docker_jobs_supported: bool
    agent_invocation_supported: bool
    agent_invocation_reason: str | None
    default_task_image: str
    # GPUs per job, by job family, from the document's "<family>_gpu_count" keys.
    gpu_counts: Mapping[str, int] = field(default_factory=dict)

    def gpu_count(self, family: str) -> int | None:
        return self.gpu_counts.get(family)

    @classmethod
    def from_file(
        cls, path: Path, *, gpu_counts: Mapping[str, int] | None = None
    ) -> PlatformJobCapabilities:
        """Load and check the document; ``gpu_counts`` are the counts the caller needs."""
        payload = json.loads(path.read_text(encoding="utf-8"))
        counts = {}
        if isinstance(payload, dict):
            for key, value in payload.items():
                match = _GPU_COUNT.fullmatch(key)
                if match and isinstance(value, int) and not isinstance(value, bool):
                    counts[match.group(1)] = value
        required = dict(gpu_counts or {})
        if (
            not isinstance(payload, dict)
            or set(payload) - {f"{family}_gpu_count" for family in counts} != _BASE_KEYS
            or not set(required) <= set(counts)
        ):
            raise ValueError("Platform Jobs capability document has an invalid shape")
        capabilities = cls(**{key: payload[key] for key in _BASE_KEYS}, gpu_counts=counts)
        if capabilities.platform_version != "0.5.0":
            raise ValueError("Platform Jobs capability version does not match the locked runtime")
        if not capabilities.docker_jobs_supported:
            raise ValueError(
                "locked Platform image does not support its required Docker Jobs plane"
            )
        if capabilities.agent_invocation_supported and capabilities.agent_invocation_reason:
            raise ValueError("supported agent invocation must not carry an unavailable reason")
        if not capabilities.agent_invocation_supported and not capabilities.agent_invocation_reason:
            raise ValueError("unavailable agent invocation must carry a bounded reason")
        for family, count in sorted(required.items()):
            if counts[family] != count:
                raise ValueError(
                    f"Platform Jobs give {family} jobs {counts[family]} GPUs, which need {count}"
                )
        if "@sha256:" not in capabilities.default_task_image:
            raise ValueError("Platform Jobs default task image is not digest-pinned")
        return capabilities


__all__ = ["PlatformJobCapabilities"]

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The reference orchestration's settings: agent hosting and its controller."""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar

from pydantic import BaseModel, Field, SecretStr, field_validator


class AgentSettings(BaseModel):
    """Agent hosting and its controller.

    Core composes these fields into its Settings (``PartRegistry.add_settings``), so
    they read the same ``GEONEMO_`` environment variables and configuration file keys.
    """

    # (configuration file section, key) -> field name
    YAML_KEYS: ClassVar[dict[tuple[str, str], str]] = {
        ("agents", "event_wakes_enabled"): "agent_event_wakes_enabled",
        ("agents", "operation_wait_seconds"): "agent_operation_wait_seconds",
        ("agents", "enabled"): "agents_enabled",
        ("collection_workflows", "enabled"): "collection_workflows_enabled",
        ("agents", "allowed_image_prefixes"): "agent_allowed_image_prefixes",
        ("agents", "candidate_ttl_seconds"): "agent_candidate_ttl_seconds",
        ("agents", "controller_poll_seconds"): "agent_controller_poll_seconds",
        ("agents", "max_concurrent_runs"): "agent_max_concurrent_runs",
        ("agents", "use_case_roots"): "agent_use_case_roots",
    }

    agents_enabled: bool = Field(
        default=False, description="Whether the agent service runs and admits agent runs."
    )
    agent_protected_ci_token: SecretStr | None = Field(
        default=None,
        description="Token protected CI pipelines present to publish agent candidates. Secret.",
    )
    agent_default_branch: str = Field(
        default="main",
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,159}$",
        description="Branch that protected CI publications must come from.",
    )
    agent_platform_version: str = Field(
        default="0.5.0",
        pattern=r"^0\.5\.0$",
        description=(
            "NeMo Platform version the service requires; the service refuses to start against"
            " another."
        ),
    )
    agent_platform_revision: str = Field(
        default="a8b4f52ec31a993c8f4bdc0f0ce2f562a798da72",
        pattern=r"^[0-9a-f]{40}$",
        description="Source revision (40-hex commit) of NeMo Platform the service requires.",
    )
    agent_allowed_image_prefixes: list[str] = Field(
        default_factory=lambda: ["registry.invalid/geonemo/agents"],
        description=(
            "OCI repository prefixes that agent images must come from; no tags, digests or "
            "schemes. JSON list."
        ),
    )
    agent_candidate_ttl_seconds: int = Field(
        default=28_800,
        ge=60,
        le=86_400,
        description="Seconds an unpromoted agent candidate is kept (60-86400).",
    )
    # Use-case folders of the reference orchestration whose tools the agent service admits,
    # each with a tool-requirements.yaml (tool_requirements.py). Without one, the service
    # admits only the toolkit's tools.
    agent_use_case_roots: list[Path] = Field(
        default_factory=list,
        description=(
            "Use-case folders, each with a tool-requirements.yaml, whose tools the agent "
            "service admits. Empty admits only the toolkit's tools."
        ),
    )
    agent_max_concurrent_runs: int = Field(
        default=4, ge=1, le=64, description="Most agent runs the controller drives at once (1-64)."
    )
    agent_controller_poll_seconds: float = Field(
        default=1.0,
        ge=0.1,
        le=60,
        description="Seconds between controller polling passes (0.1-60).",
    )
    agent_platform_timeout_seconds: float = Field(
        default=600.0,
        ge=1,
        le=3_600,
        description="Seconds to wait for a NeMo Platform call (1-3600).",
    )
    agent_platform_job_capabilities_file: Path = Field(
        default=Path("/app/configs/nemo-platform-job-capabilities.json"),
        description="JSON file listing the job capabilities the NeMo Platform offers.",
    )
    agent_event_wakes_enabled: bool = Field(
        default=False, description="Whether toolkit events wake waiting agent tasks."
    )
    # A read-only service credential (``access issue-service-token``) for the toolkit's
    # event feeds at ``services_api_endpoint``. Without it, a controller that shares the
    # access store issues itself a short-lived one (decision P93).
    event_feed_token: SecretStr | None = Field(
        default=None,
        description=(
            "Read-only service credential for the toolkit's event feeds. Secret; unset, a "
            "controller sharing the access store issues itself one."
        ),
    )
    agent_operation_wait_seconds: int = Field(
        default=3600,
        ge=60,
        le=86_400,
        description=(
            "Longest wait in seconds for a long-running operation before the task is released"
            " (60-86400)."
        ),
    )
    # Has no effect. The retired collection sweeps it enabled are removed (#91); production
    # and canary Compose still set GEONEMO_COLLECTION_WORKFLOWS_ENABLED, and the live rollout
    # refuses a changed setting without a reviewed cutover, so the variable stays accepted.
    # GEONEMO_COLLECTION_WORKFLOW_SCAN_SECONDS and _MAX_ACTIVE are ignored like any other
    # variable no field reads (decision P113).
    collection_workflows_enabled: bool = Field(
        default=False,
        description="Has no effect; accepted so existing deployments that set it still start.",
    )

    @field_validator("agent_allowed_image_prefixes")
    @classmethod
    def validate_agent_image_prefixes(cls, values: list[str]) -> list[str]:
        cleaned = [value.rstrip("/") for value in values if value.strip()]
        if not cleaned or any("@" in value or "://" in value for value in cleaned):
            raise ValueError("agent image prefixes must be non-empty OCI repository prefixes")
        return cleaned

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The reference application's monitoring settings: telemetry and agent monitoring."""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar
from urllib.parse import urlsplit

from pydantic import BaseModel, Field, SecretStr, field_validator


class MonitoringSettings(BaseModel):
    """Telemetry retention and the agent monitor.

    Core composes these fields into its Settings (``PartRegistry.add_settings``), so
    they read the same ``GEONEMO_`` environment variables and configuration file keys.
    """

    # (configuration file section, key) -> field name
    YAML_KEYS: ClassVar[dict[tuple[str, str], str]] = {
        ("telemetry", "error_max_records"): "telemetry_error_max_records",
        ("telemetry", "error_retention_days"): "telemetry_error_retention_days",
        ("telemetry", "event_max_records"): "telemetry_event_max_records",
        ("telemetry", "event_retention_days"): "telemetry_event_retention_days",
        ("telemetry", "retention_interval_seconds"): "telemetry_retention_interval_seconds",
    }

    nemo_deployments_resource_scope: str = Field(
        default="geonemo-services",
        min_length=1,
        description="Resource scope in NeMo Platform whose deployments the agent monitor reads.",
    )
    agent_monitoring_retention_days: int = Field(
        default=7, ge=1, le=31, description="Days to keep agent monitoring samples (1-31)."
    )
    agent_monitor_interval_seconds: float = Field(
        default=15.0,
        ge=5,
        le=60,
        description="Seconds between agent monitor sampling passes (5-60).",
    )
    agent_resource_snapshot_file: Path = Field(
        default=Path("/var/lib/geonemo/agent-monitor/workloads.json"),
        description="File the agent monitor writes the workload resource snapshot to.",
    )
    agent_dcgm_endpoint: str = Field(
        default="http://dcgm-exporter:9400",
        description="URL of the DCGM exporter that GPU metrics are read from.",
    )
    telemetry_error_max_records: int = Field(
        default=10_000, ge=1, description="Most error records kept before the oldest are deleted."
    )
    telemetry_error_retention_days: int = Field(
        default=30, ge=1, description="Days to keep error records."
    )
    telemetry_event_max_records: int = Field(
        default=50_000, ge=1, description="Most event records kept before the oldest are deleted."
    )
    telemetry_event_retention_days: int = Field(
        default=30, ge=1, description="Days to keep event records."
    )
    telemetry_retention_interval_seconds: float = Field(
        default=3600.0,
        ge=60,
        description="Seconds between telemetry retention passes (at least 60).",
    )
    # A read-only service credential (``access issue-service-token``) for reading the agent
    # service's API when it runs in another process. Without it, monitoring issues itself a
    # short-lived one from the shared access store (decision P118).
    agent_service_read_token: SecretStr | None = Field(
        default=None,
        description=(
            "Read-only service credential for the agent service's API when it runs in another"
            " process. Secret; unset, monitoring issues itself a short-lived one."
        ),
    )

    @field_validator("agent_dcgm_endpoint")
    @classmethod
    def validate_agent_dcgm_endpoint(cls, value: str) -> str:
        parsed = urlsplit(value)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("DCGM endpoint must be a credential-free HTTP(S) URL")
        return value.rstrip("/")

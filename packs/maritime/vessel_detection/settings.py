# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The maritime pack's vessel-detection settings."""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar
from urllib.parse import urlsplit

from pydantic import BaseModel, Field, SecretStr, field_validator, model_validator


class VesselDetectionSettings(BaseModel):
    """Vessel detection, its workers and its visual reports.

    Core composes these fields into its Settings (``PartRegistry.add_settings``), so
    they read the same ``GEONEMO_`` environment variables and configuration file keys.
    """

    # (configuration file section, key) -> field name
    YAML_KEYS: ClassVar[dict[tuple[str, str], str]] = {
        ("vessel_reports", "retained_max_bytes"): "vessel_report_retained_max_bytes",
        ("vessel_reports", "retained_min_free_bytes"): "vessel_report_retained_min_free_bytes",
        ("vessel_reports", "max_artifact_bytes"): "vessel_report_max_artifact_bytes",
        ("vessel_reports", "max_total_bytes"): "vessel_report_max_total_bytes",
        ("vessel_reports", "max_source_bytes"): "vessel_report_max_source_bytes",
        ("vessel_reports", "max_source_pixels"): "vessel_report_max_source_pixels",
        ("vessel_reports", "max_candidates"): "vessel_report_max_candidates",
        ("vessel_reports", "timeout_seconds"): "vessel_report_timeout_seconds",
        ("vessel_reports", "retention_days"): "vessel_report_retention_days",
    }

    vessel_detection_enabled: bool = Field(
        default=False,
        description="Whether the vessel-detection part serves runs and its controller starts.",
    )
    vessel_detection_s1_enabled: bool = Field(
        default=False,
        description=(
            "Whether Sentinel-1 detection is on. Needs the licence and azimuth-noise gates "
            "unless development mode is on."
        ),
    )
    vessel_detection_s2_enabled: bool = Field(
        default=False, description="Whether Sentinel-2 detection is on."
    )
    vessel_s1_license_approved: bool = Field(
        default=False,
        description="Release gate: confirms the Sentinel-1 licence review is approved.",
    )
    vessel_s1_azimuth_noise_accepted: bool = Field(
        default=False,
        description=(
            "Release gate: accepts the azimuth-noise preprocessing limitation of Sentinel-1 "
            "detection."
        ),
    )
    vessel_detection_development_mode: bool = Field(
        default=False,
        description=(
            "Runs detection in development mode, which skips the Sentinel-1 release gates. "
            "Not for production."
        ),
    )
    vessel_controller_poll_seconds: float = Field(
        default=1.0,
        ge=0.1,
        le=60,
        description="Seconds between controller polling passes (0.1-60).",
    )
    vessel_controller_lease_seconds: int = Field(
        default=300,
        ge=30,
        le=3600,
        description="Seconds a controller holds a run before another may take it over (30-3600).",
    )
    vessel_controller_max_attempts: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Most attempts the controller makes on a run before it fails (1-10).",
    )
    vessel_s2_warm_worker_enabled: bool = Field(
        default=True, description="Whether a Sentinel-2 worker is kept warm between runs."
    )
    vessel_platform_endpoint: str = Field(
        default="http://nemo-platform-management:8080",
        description="URL of the NeMo Platform management service that runs the detection jobs.",
    )
    vessel_platform_api_key: SecretStr | None = Field(
        default=None,
        description="API key for the NeMo Platform management service. Secret; unset sends none.",
    )
    vessel_platform_workspace: str = Field(
        default="default",
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$",
        description="NeMo Platform workspace the detection jobs run in.",
    )
    vessel_platform_job_capabilities_file: Path = Field(
        default=Path("/app/configs/nemo-platform-job-capabilities.json"),
        description="JSON file listing the job capabilities the NeMo Platform offers.",
    )
    vessel_job_staging_root: Path = Field(
        default=Path("/var/lib/geonemo-vessel-jobs"),
        description="Directory where each run's inputs and outputs are staged for its worker.",
    )
    vessel_s1_worker_image: str | None = Field(
        default=None,
        description="Image of the Sentinel-1 detection worker. Unset, no Sentinel-1 runs start.",
    )
    vessel_s2_worker_image: str | None = Field(
        default=None,
        description="Image of the Sentinel-2 detection worker. Unset, no Sentinel-2 runs start.",
    )
    vessel_worker_timeout_seconds: int = Field(
        default=3600,
        ge=60,
        le=14_400,
        description="Seconds a detection worker job may run before it is stopped (60-14400).",
    )
    vessel_report_renderer_path: Path = Field(
        default=Path(
            "/app/skills/geonemo-sentinel-2-vessel-detection/scripts/render_vessel_report.py"
        ),
        description="Script that renders Sentinel-2 visual reports.",
    )
    vessel_s1_report_renderer_path: Path = Field(
        default=Path(
            "/app/skills/geonemo-sentinel-1-vessel-detection/scripts/render_vessel_report.py"
        ),
        description="Script that renders Sentinel-1 visual reports.",
    )
    vessel_s1_report_max_source_pixels: int = Field(
        default=600_000_000,
        ge=1,
        le=600_000_000,
        description="Largest Sentinel-1 source image a report renders, in pixels.",
    )
    # Preserve the native 10 m grid even when an RGB PNG compresses poorly.
    vessel_report_max_artifact_bytes: int = Field(
        default=384 * 1024 * 1024,
        ge=1024,
        le=512 * 1024 * 1024,
        description="Largest single report file, in bytes.",
    )
    vessel_report_max_total_bytes: int = Field(
        default=512 * 1024 * 1024,
        ge=1024,
        le=1024 * 1024 * 1024,
        description="Largest total size of one report's files, in bytes.",
    )
    vessel_report_max_source_bytes: int = Field(
        default=1536 * 1024 * 1024,
        ge=1024,
        le=2 * 1024**3,
        description="Largest source image file a report reads, in bytes (at most 2 GiB).",
    )
    vessel_report_max_source_pixels: int = Field(
        default=200_000_000,
        ge=1,
        le=200_000_000,
        description="Largest Sentinel-2 source image a report renders, in pixels.",
    )
    vessel_report_max_candidates: int = Field(
        default=50_000,
        ge=0,
        le=50_000,
        description="Most candidate detections a report includes; a run with more fails to render.",
    )
    vessel_report_timeout_seconds: int = Field(
        default=300, ge=10, le=1800, description="Seconds a report render may take (10-1800)."
    )
    vessel_report_retention_days: int = Field(
        default=7, ge=1, le=90, description="Days rendered reports are kept (1-90)."
    )
    vessel_report_retained_max_bytes: int = Field(
        default=50 * 1024**3,
        ge=1024,
        description="Total size in bytes retained report files may take before no more are kept.",
    )
    vessel_report_retained_min_free_bytes: int = Field(
        default=1024**3,
        ge=0,
        description="Free disk space in bytes that must remain when a report file is retained.",
    )

    @model_validator(mode="after")
    def validate_s1_release_gates(self) -> VesselDetectionSettings:
        if (
            self.vessel_detection_s1_enabled
            and not self.vessel_detection_development_mode
            and not (self.vessel_s1_license_approved and self.vessel_s1_azimuth_noise_accepted)
        ):
            raise ValueError(
                "S1 vessel detection requires license approval and explicit acceptance "
                "of the azimuth-noise preprocessing limitation"
            )
        return self

    @field_validator("vessel_platform_endpoint")
    @classmethod
    def validate_vessel_platform_endpoint(cls, value: str) -> str:
        parsed = urlsplit(value)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("vessel Platform endpoint must be a credential-free HTTP(S) URL")
        return value.rstrip("/")

    def vessel_sensor_enabled(self, sensor: str) -> bool:
        if not self.vessel_detection_enabled:
            return False
        return (
            self.vessel_detection_s1_enabled
            if sensor == "sentinel-1"
            else self.vessel_detection_s2_enabled
        )

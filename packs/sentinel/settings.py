# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private provider settings and destination-boundary enforcement."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated
from urllib.parse import urlsplit

from pydantic import AliasChoices, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class SentinelSettings(BaseSettings):
    """Settings used only by the host-local Sentinel command group."""

    model_config = SettingsConfigDict(
        env_prefix="GEONEMO_SENTINEL_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    roots: Annotated[list[Path], NoDecode] = Field(
        default_factory=list,
        description=(
            "Directories the Sentinel commands may write downloads beneath, separated by the "
            "OS path separator or commas."
        ),
    )
    s3_access_key: SecretStr | None = Field(
        default=None, description="Access key for the Copernicus Data Space S3 store. Secret."
    )
    s3_secret_key: SecretStr | None = Field(
        default=None, description="Secret key for the Copernicus Data Space S3 store. Secret."
    )
    s3_session_token: SecretStr | None = Field(
        default=None,
        description="Session token for the S3 store, when the credentials are temporary. Secret.",
    )
    stac_url: str = Field(
        default="https://stac.dataspace.copernicus.eu/v1",
        description="URL of the STAC API that Sentinel scenes are searched in.",
    )
    s3_endpoint_url: str = Field(
        default="https://eodata.dataspace.copernicus.eu",
        description="Endpoint URL of the S3 store that Sentinel products are downloaded from.",
    )
    s3_bucket: str = Field(default="eodata", description="Bucket of the Sentinel S3 store.")
    s3_region: str = Field(
        default="default", description="Region name sent to the Sentinel S3 store."
    )
    concurrency: int = Field(default=2, ge=1, le=4, description="Downloads run in parallel (1-4).")
    page_size: int = Field(
        default=500, ge=1, le=1_000, description="Records requested per STAC search page (1-1000)."
    )
    transient_retries: int = Field(
        default=5, ge=0, le=10, description="Times a failed STAC or S3 request is retried (0-10)."
    )
    watermark_overlap_hours: int = Field(
        default=72,
        ge=0,
        le=24 * 30,
        description=(
            "Hours an incremental sync re-reads before its last watermark, to catch late "
            "records (0-720)."
        ),
    )
    minimum_headroom_bytes: int = Field(
        default=5 * 1024**3,
        ge=0,
        description=(
            "Free disk space in bytes that must remain after a download; a download that "
            "would leave less is refused."
        ),
    )
    media_root: Path = Field(
        default=Path("/storage"),
        description=(
            "Directory of the media store that downloads must be inside; it must exist and "
            "not be a symbolic link."
        ),
    )
    services_api_endpoint: str = Field(
        default="http://127.0.0.1:8000",
        validation_alias=AliasChoices(
            "GEONEMO_SERVICES_API_ENDPOINT",
            "GEONEMO_SENTINEL_SERVICES_API_ENDPOINT",
            "services_api_endpoint",
        ),
        description=(
            "URL of the Services API that the Sentinel commands register records with. Also "
            "read from GEONEMO_SERVICES_API_ENDPOINT."
        ),
    )

    @field_validator("roots", mode="before")
    @classmethod
    def parse_roots(cls, value: object) -> object:
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                return []
            separator = os.pathsep if os.pathsep in stripped else ","
            return [part.strip() for part in stripped.split(separator) if part.strip()]
        return value

    @field_validator("stac_url", "s3_endpoint_url")
    @classmethod
    def normalize_url(cls, value: str) -> str:
        return value.rstrip("/")

    @field_validator("services_api_endpoint")
    @classmethod
    def validate_services_api_endpoint(cls, value: str) -> str:
        parsed = urlsplit(value)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("services API endpoint must be a credential-free HTTP(S) origin")
        return value.rstrip("/")

    def require_provider_credentials(self) -> tuple[str, str, str | None]:
        if self.s3_access_key is None or self.s3_secret_key is None:
            raise ValueError(
                "GEONEMO_SENTINEL_S3_ACCESS_KEY and GEONEMO_SENTINEL_S3_SECRET_KEY are required"
            )
        return (
            self.s3_access_key.get_secret_value(),
            self.s3_secret_key.get_secret_value(),
            self.s3_session_token.get_secret_value() if self.s3_session_token else None,
        )

    def resolve_destination(self, destination: Path, *, create: bool = False) -> Path:
        """Return a safe dedicated destination strictly below an allowlisted root."""
        if not self.roots:
            raise ValueError("GEONEMO_SENTINEL_ROOTS must contain at least one root")
        requested = destination.expanduser().absolute()
        for part in (requested, *requested.parents):
            if part.exists() and part.is_symlink():
                raise ValueError(f"Sentinel destination cannot contain symlinks: {part}")

        resolved = requested.resolve(strict=False)
        allowed = False
        for configured_root in self.roots:
            root = configured_root.expanduser().absolute()
            if root.exists() and root.is_symlink():
                continue
            root = root.resolve(strict=False)
            try:
                relative = resolved.relative_to(root)
            except ValueError:
                continue
            if relative.parts:
                allowed = True
                break
        if not allowed:
            raise ValueError("Sentinel destination must be beneath an allowlisted root")
        if resolved.exists() and not resolved.is_dir():
            raise ValueError("Sentinel destination must be a directory")
        if create:
            resolved.mkdir(parents=True, exist_ok=True)
        return resolved

    def resolve_media_root(
        self,
        destination: Path,
        *,
        media_root: Path | None = None,
    ) -> Path:
        """Resolve a real, non-symlink media root containing the destination."""

        requested_root = (media_root or self.media_root).expanduser().absolute()
        if not requested_root.exists() or not requested_root.is_dir():
            raise ValueError("Sentinel media root must be an existing directory")
        if requested_root.is_symlink():
            raise ValueError("Sentinel media root cannot be a symbolic link")
        resolved_root = requested_root.resolve(strict=True)

        requested_destination = destination.expanduser().absolute()
        for part in (requested_destination, *requested_destination.parents):
            if part == requested_root.parent:
                break
            if part.exists() and part.is_symlink():
                raise ValueError(f"Sentinel destination cannot contain symlinks: {part}")
        resolved_destination = requested_destination.resolve(strict=True)
        try:
            resolved_destination.relative_to(resolved_root)
        except ValueError as exc:
            raise ValueError("Sentinel destination must be within the media root") from exc
        return resolved_root

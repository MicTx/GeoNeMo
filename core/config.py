# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Focused configuration for the standalone GeoNeMo service plane.

Only backend processes consume database, filesystem, and provider
credentials.  The discovery document deliberately exposes only the public
service endpoints defined near the bottom of :class:`Settings`.
"""

from __future__ import annotations

import os
from functools import lru_cache, partial
from pathlib import Path
from typing import Any, ClassVar, Literal
from urllib.parse import urlsplit

import yaml
from pydantic import (
    BaseModel,
    Field,
    SecretStr,
    field_validator,
    model_validator,
)
from pydantic_settings import (
    BaseSettings,
    DotEnvSettingsSource,
    EnvSettingsSource,
    InitSettingsSource,
    PydanticBaseSettingsSource,
    SecretsSettingsSource,
    SettingsConfigDict,
)

from .parts import PartRegistry, environment_parts


def _yaml_settings(settings_cls: type[BaseModel]) -> dict[str, Any]:
    """Flatten the mounted non-secret configuration into Settings field names.

    Core and each pack's settings class name their keys in ``YAML_KEYS``.
    """
    raw_path = os.environ.get("GEONEMO_SERVICES_CONFIG")
    if not raw_path:
        return {}
    path = Path(raw_path)
    if not path.is_file():
        return {}
    document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(document, dict):
        raise ValueError("GEONEMO_SERVICES_CONFIG must contain a YAML mapping")
    mappings: dict[tuple[str, str], str] = {}
    for base in reversed(settings_cls.__mro__):
        mappings.update(base.__dict__.get("YAML_KEYS", {}))
    values: dict[str, Any] = {}
    for (section, key), field_name in mappings.items():
        section_value = document.get(section)
        if isinstance(section_value, dict) and key in section_value:
            values[field_name] = section_value[key]
    return values


class GkbConfig(BaseModel):
    enabled: bool = Field(
        default=True, description="Whether the GKB (canonical knowledge artifacts) is enabled."
    )


class AppConfig(BaseModel):
    """Runtime choices retained separately from secret-bearing settings."""

    gkb: GkbConfig = Field(default_factory=GkbConfig, description="GKB runtime choices.")


class CoreSettings(BaseSettings):
    """Core's environment configuration, consumed only by backend processes.

    ``Settings`` adds the fields that knowledge, tools and the loaded parts register
    (``PartRegistry.add_settings``) to these (decision P131).
    """

    model_config = SettingsConfigDict(
        env_prefix="GEONEMO_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # (configuration file section, key) -> field name
    YAML_KEYS: ClassVar[dict[tuple[str, str], str]] = {
        ("api", "trusted_network"): "trusted_network",
        ("status", "poll_interval_seconds"): "status_poll_interval_seconds",
        ("status", "stale_after_seconds"): "status_stale_after_seconds",
        ("status", "observation_retention_days"): "status_observation_retention_days",
        ("status", "incident_retention_days"): "status_incident_retention_days",
    }

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: InitSettingsSource,
        env_settings: EnvSettingsSource,
        dotenv_settings: DotEnvSettingsSource,
        file_secret_settings: SecretsSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource | Any, ...]:
        # Explicit constructor values and environment variables override the
        # mounted non-secret YAML. Secrets never belong in that YAML file.
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            partial(_yaml_settings, settings_cls),
            file_secret_settings,
        )

    host: str = Field(default="127.0.0.1", description="Address the API and MCP servers bind to.")
    port: int = Field(
        default=8000, ge=1, le=65535, description="TCP port the API server listens on (1-65535)."
    )
    # Which API service this process serves (phase 7, #94): every route ("all"), or only the
    # toolkit's, the agent service's or monitoring's (parts.API_SERVICES).
    api_role: Literal["all", "toolkit", "agent-service", "monitoring"] = Field(
        default="all",
        description=(
            "Which routes this process serves: all of them, or only the toolkit's, the agent "
            "service's or monitoring's."
        ),
    )
    # Where the toolkit API forwards another service's paths when that service runs as its
    # own process, such as {"agent-service": "http://agent-service-api:8000"} (JSON).
    api_service_endpoints: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "Base URLs of API services running as their own processes, by service name "
            "(agent-service or monitoring); the toolkit API forwards that service's paths "
            "there. JSON object."
        ),
    )

    @field_validator("api_service_endpoints")
    @classmethod
    def validate_api_service_endpoints(cls, value: dict[str, str]) -> dict[str, str]:
        for service, url in value.items():
            parsed = urlsplit(url)
            if service not in {"agent-service", "monitoring"} or (
                parsed.scheme not in {"http", "https"}
                or not parsed.hostname
                or parsed.username is not None
                or parsed.password is not None
                or parsed.query
                or parsed.fragment
            ):
                raise ValueError(
                    "API service endpoints name agent-service or monitoring and a "
                    "credential-free HTTP(S) URL"
                )
        return {service: url.rstrip("/") for service, url in value.items()}

    environment: str = Field(
        default="development",
        description=(
            "Free-text deployment name, such as development or production, for logs and labels."
        ),
    )
    environment_identity: Literal[
        "production", "production-backed-development", "isolated-development"
    ] = Field(
        default="isolated-development",
        description=(
            "Deployment class reported in discovery and checked against agent traces; "
            "anything other than isolated-development requires authentication."
        ),
    )
    server_identity: str = Field(
        default="geonemo-services-local",
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$",
        description=(
            "Identifier this server reports in discovery, so clients can confirm which "
            "deployment they reached; letters, digits, dot, underscore and hyphen, up to 128 "
            "characters."
        ),
    )
    log_level: str = Field(
        default="INFO",
        description="Log level of the server process, such as DEBUG, INFO or WARNING.",
    )
    services_config: Path | None = Field(
        default=None,
        description=(
            "Path of the mounted non-secret configuration file. The file itself is located "
            "through GEONEMO_SERVICES_CONFIG at startup."
        ),
    )
    cors_origins: list[str] = Field(
        default_factory=lambda: [
            "http://localhost:3000",
            "http://localhost:3001",
        ],
        description=(
            "Origins allowed to call the API from a browser; a trailing slash is dropped and "
            "the wildcard is rejected. JSON list."
        ),
    )

    state_root: Path = Field(
        default=Path("/var/lib/geonemo/state"),
        description=(
            "Directory for the server's local state, such as idempotency records and "
            "generated artifacts."
        ),
    )
    max_request_body_bytes: int = Field(
        default=8 * 1024 * 1024,
        ge=1024,
        le=64 * 1024 * 1024,
        description="Largest request body the API accepts, in bytes (1 KiB to 64 MiB).",
    )
    telemetry_database_url: SecretStr = Field(
        default=SecretStr("postgresql://geonemo_telemetry_runtime@postgres:5432/geonemo_telemetry"),
        description="Connection URL of the telemetry database, used at runtime. Secret.",
    )
    telemetry_migration_database_url: SecretStr = Field(
        default=SecretStr(
            "postgresql://geonemo_telemetry_migrator@postgres:5432/geonemo_telemetry"
        ),
        description=(
            "Connection URL of the telemetry database for schema migrations, a login with "
            "schema rights. Secret."
        ),
    )
    agents_database_url: SecretStr = Field(
        default=SecretStr("postgresql://geonemo_agents_runtime@postgres:5432/geonemo_agents"),
        description="Connection URL of the agents database, used at runtime. Secret.",
    )
    agents_migration_database_url: SecretStr = Field(
        default=SecretStr("postgresql://geonemo_agents_migrator@postgres:5432/geonemo_agents"),
        description=(
            "Connection URL of the agents database for schema migrations, a login with schema"
            " rights. Secret."
        ),
    )
    # The access records (credentials, sessions and users' connections) through a login
    # that can use only them (decision P217). Unset, they are read with the agents URL.
    access_database_url: SecretStr | None = Field(
        default=None,
        description=(
            "Connection URL of the access records (credentials, sessions, user connections) "
            "through a login limited to them. Unset, the agents database URL is used. Secret."
        ),
    )
    services_api_endpoint: str = Field(
        default="http://services-api:8000",
        description=(
            "Internal URL of the GeoNeMo server API, used for health probes and by processes that "
            "call it."
        ),
    )
    mcp_endpoint: str = Field(
        default="http://services-mcp:8200",
        description=(
            "Internal URL of the MCP server, probed for readiness and read for the tool catalog."
        ),
    )
    phoenix_endpoint: str = Field(
        default="http://phoenix:6006",
        description=(
            "Internal URL of the Phoenix tracing UI and API, probed for health and read by "
            "agent monitoring."
        ),
    )
    otlp_endpoint: str = Field(
        default="http://phoenix:4317",
        description="OTLP gRPC endpoint the server exports traces to.",
    )
    public_phoenix_endpoint: str = Field(
        default="http://localhost:6006", description="Phoenix URL that discovery gives to clients."
    )
    public_otlp_endpoint: str = Field(
        default="http://localhost:4317", description="OTLP URL that discovery gives to clients."
    )
    public_console_endpoint: str = Field(
        default="http://localhost:3100",
        description=(
            "Public URL of the console; the origin accepted for sign-in redirects and state-"
            "changing browser requests. An https URL marks session cookies secure."
        ),
    )
    public_mcp_endpoint: str = Field(
        default="http://localhost:8200/mcp",
        description=(
            "Public URL of the MCP server, as clients reach it; reported in discovery and "
            "used as the MCP resource identifier."
        ),
    )
    trusted_network: bool = Field(
        default=True,
        description=(
            "Whether the deployment assumes a trusted network. Reported in discovery; it does"
            " not add tenant isolation."
        ),
    )
    auth_enabled: bool = Field(
        default=True,
        description=(
            "Whether API requests must be authenticated. Required to be true unless the "
            "environment identity is isolated-development."
        ),
    )
    mcp_delegation_key: SecretStr | None = Field(
        default=None,
        description=(
            "Key that lets the MCP server act for a user when it calls the API. Secret; unset"
            " disables delegation."
        ),
    )
    public_services_endpoint: str = Field(
        default="http://localhost:8000",
        description=(
            "Public URL of the GeoNeMo server API, as clients reach it; used as the OAuth resource "
            "identifier and in discovery."
        ),
    )
    oidc_issuer: str | None = Field(
        default=None,
        description=(
            "Issuer URL of the OpenID Connect provider used for sign-in. Unset disables OIDC "
            "sign-in."
        ),
    )
    oidc_client_id: str | None = Field(
        default=None, description="Client ID registered with the OpenID Connect provider."
    )
    oidc_client_secret: SecretStr | None = Field(
        default=None,
        description="Client secret registered with the OpenID Connect provider. Secret.",
    )
    oidc_callback_url: str = Field(
        default="http://localhost:3100/api/services/v1/auth/callback",
        description=(
            "URL the OpenID Connect provider redirects back to after sign-in; must match the "
            "registered redirect."
        ),
    )

    @model_validator(mode="after")
    def require_production_auth(self):
        if self.environment_identity != "isolated-development" and not self.auth_enabled:
            raise ValueError("authentication is mandatory outside isolated development")
        return self

    gpu_operator_user_ids: list[str] = Field(
        default_factory=list, description="User IDs allowed to operate GPU time sharing. JSON list."
    )
    gpu_all_authenticated_operators: bool = Field(
        default=False, description="Whether every authenticated user may operate GPU time sharing."
    )

    agent_platform_endpoint: str = Field(
        default="http://nemo-platform-management:8080",
        description="URL of the NeMo Platform management service that hosts agents and GPU jobs.",
    )
    agent_platform_api_key: SecretStr | None = Field(
        default=None,
        description="API key for the NeMo Platform management service. Secret; unset sends none.",
    )
    agent_platform_workspace: str = Field(
        default="default",
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$",
        description="NeMo Platform workspace that the server's agents and secrets live in.",
    )
    agent_monitoring_stale_after_seconds: float = Field(
        default=45.0,
        ge=15,
        le=300,
        description=(
            "Age in seconds after which an agent's monitoring data is reported as stale (15-300)."
        ),
    )
    agent_phoenix_project: str = Field(
        default="default",
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$",
        description="Phoenix project that holds the agents' traces.",
    )

    status_poll_interval_seconds: float = Field(
        default=60.0,
        ge=1,
        description="Seconds between the status monitor's health checks (at least 1).",
    )
    status_stale_after_seconds: float = Field(
        default=180.0,
        ge=1,
        description="Seconds after which a status observation counts as stale (at least 1).",
    )
    status_observation_retention_days: int = Field(
        default=30,
        ge=1,
        description="Days to keep status observations before deleting them (at least 1).",
    )
    status_incident_retention_days: int = Field(
        default=365,
        ge=1,
        description="Days to keep status incident records before deleting them (at least 1).",
    )

    @field_validator("cors_origins")
    @classmethod
    def validate_cors_origins(cls, value: list[str]) -> list[str]:
        cleaned = [origin.rstrip("/") for origin in value if origin.strip()]
        if "*" in cleaned:
            raise ValueError("trusted-network mode requires an explicit CORS allowlist")
        return cleaned

    @field_validator(
        "services_api_endpoint",
        "mcp_endpoint",
        "public_services_endpoint",
        "oidc_callback_url",
        "public_phoenix_endpoint",
        "public_otlp_endpoint",
        "public_console_endpoint",
        "public_mcp_endpoint",
    )
    @classmethod
    def validate_public_endpoint(cls, value: str) -> str:
        parsed = urlsplit(value)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("public endpoints must be credential-free absolute HTTP(S) URLs")
        return value.rstrip("/")

    @field_validator("agent_platform_endpoint")
    @classmethod
    def validate_agent_platform_endpoint(cls, value: str) -> str:
        parsed = urlsplit(value)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("agent Platform endpoint must be a credential-free HTTP(S) URL")
        return value.rstrip("/")

    def resolve_telemetry_database_url(self) -> str:
        return self.telemetry_database_url.get_secret_value()

    def resolve_telemetry_migration_database_url(self) -> str:
        return self.telemetry_migration_database_url.get_secret_value()

    def resolve_agents_database_url(self) -> str:
        return self.agents_database_url.get_secret_value()

    def resolve_agents_migration_database_url(self) -> str:
        return self.agents_migration_database_url.get_secret_value()

    def resolve_access_database_url(self) -> str:
        """The access records' URL: the access login's, or the agents runtime's (P217)."""
        value = self.access_database_url.get_secret_value() if self.access_database_url else ""
        return value or self.resolve_agents_database_url()


def compose_settings(parts: PartRegistry) -> type[CoreSettings]:
    """Core's settings plus the settings classes that ``parts`` add: knowledge's and tools'
    first, then the optional parts' (decision P131)."""
    extensions = tuple(factory() for factory in parts.settings)
    if not extensions:
        return CoreSettings
    return type(
        "Settings",
        (CoreSettings, *extensions),
        {"__module__": __name__, "__qualname__": "Settings"},
    )


# The deployment's settings: the toolkit's, plus those of the parts in its parts list.
# Part modules must not import this module while they register.
Settings = compose_settings(environment_parts())


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


@lru_cache(maxsize=1)
def get_config() -> AppConfig:
    return config_from_settings(get_settings())


def config_from_settings(settings: Settings) -> AppConfig:
    return AppConfig(gkb=GkbConfig(enabled=settings.gkb_enabled))

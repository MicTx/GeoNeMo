# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Version and capability discovery contracts."""

from __future__ import annotations

from datetime import datetime

import httpx
from pydantic import Field, field_validator

from ._models import WireModel, path_identifier, utc_datetime


class ServiceCapability(WireModel):
    """One capability the service advertises, with its version, availability and routes."""

    name: str
    version: str = "v1"
    available: bool = True
    description: str | None = None
    routes: tuple[str, ...] = ()

    @field_validator("name")
    @classmethod
    def _valid_name(cls, value: str) -> str:
        return path_identifier(value, field_name="capability name")


class ServiceEndpoints(WireModel):
    """Public, non-secret connection points advertised by the service plane."""

    api: str = "/v1"
    mcp: str | None = None
    phoenix: str | None = None
    otlp: str | None = None

    @field_validator("api")
    @classmethod
    def _public_api(cls, value: str) -> str:
        if value.startswith("/") and not value.startswith("//"):
            if "?" in value or "#" in value:
                raise ValueError("api endpoint must not contain a query or fragment")
            return value.rstrip("/") or "/"
        return _public_http_endpoint(value, field_name="api")

    @field_validator("mcp", "phoenix", "otlp")
    @classmethod
    def _public_endpoints(cls, value: str | None, info) -> str | None:
        if value is None:
            return None
        return _public_http_endpoint(value, field_name=info.field_name)


class DiscoveryDocument(WireModel):
    """What ``GET /v1/discovery`` returns: server version, trusted-network flag, public endpoints
    and
    capabilities.
    """

    service: str = "geonemo-services"
    api_version: str = "v1"
    server_version: str
    trusted_network: bool
    endpoints: ServiceEndpoints
    generated_at: datetime | None = None
    capabilities: tuple[ServiceCapability, ...] = Field(default_factory=tuple)

    @field_validator("generated_at")
    @classmethod
    def _utc_generated_at(cls, value: datetime | None) -> datetime | None:
        return utc_datetime(value, field_name="generated_at")


class ConsoleServiceEndpoints(ServiceEndpoints):
    """Discovery endpoints used by the fixed-target services console."""

    console: str | None = None

    @field_validator("console")
    @classmethod
    def _public_console(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _public_http_endpoint(value, field_name="console")


class ConsoleDiscoveryDocument(DiscoveryDocument):
    """Additive console discovery contract that leaves v1 discovery compatible."""

    server_identity: str = "geonemo-services"
    environment: str = "isolated-development"
    environment_label: str = "Isolated development"
    endpoints: ConsoleServiceEndpoints


def _public_http_endpoint(value: str, *, field_name: str) -> str:
    try:
        url = httpx.URL(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a public HTTP(S) endpoint") from exc
    if url.scheme not in {"http", "https"} or not url.host:
        raise ValueError(f"{field_name} must be a public HTTP(S) endpoint")
    if url.username or url.password or url.query or url.fragment:
        raise ValueError(f"{field_name} endpoint must not contain credentials or query data")
    return str(url).rstrip("/")


__all__ = [
    "ConsoleDiscoveryDocument",
    "ConsoleServiceEndpoints",
    "DiscoveryDocument",
    "ServiceCapability",
    "ServiceEndpoints",
]

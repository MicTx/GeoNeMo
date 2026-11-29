# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public gateway metadata and private user connection operations."""

from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator

from geonemo.client.inference_gateways import Gateway

router = APIRouter(tags=["inference-connections"])


class GatewayMetadata(BaseModel):
    id: str
    name: str
    revision: str
    protocol: str
    capabilities: dict[str, bool | None]
    model_discovery: bool
    custom: bool = False
    base_url: str | None = None


class GatewayList(BaseModel):
    items: list[GatewayMetadata]


class ConnectionMetadata(BaseModel):
    id: str
    name: str
    gateway_id: str
    revision: int
    disabled: bool
    requires_reconnection: bool
    verified_at: float | None = None
    custom_gateway: bool = False
    gateway_name: str | None = None
    gateway_url: str | None = None


class ConnectionList(BaseModel):
    items: list[ConnectionMetadata]


class ModelMetadata(BaseModel):
    id: str


class ModelCapabilities(ModelMetadata):
    capabilities: dict[str, bool | None] = Field(default_factory=dict)


class ModelList(BaseModel):
    items: list[ModelMetadata]


class ModelCatalog(BaseModel):
    items: list[ModelCapabilities]


class ConnectionDeployment(BaseModel):
    id: str
    status: str
    connection_revision: int | None


class ConnectionDeployments(BaseModel):
    items: list[ConnectionDeployment]


class PrivateGatewayCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=128)
    base_url: str = Field(min_length=1, max_length=2048)
    protocol: Literal["openai-compatible"] = "openai-compatible"
    authentication: Literal["bearer"] = "bearer"
    models_path: str | None = "/models"

    @model_validator(mode="after")
    def validate_destination(self):
        Gateway.model_validate({"id": "private", **self.model_dump()})
        return self


class ConnectionCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=128)
    gateway_id: str | None = Field(default=None, min_length=1, max_length=64)
    custom_gateway: PrivateGatewayCreate | None = None
    api_key: SecretStr

    @model_validator(mode="after")
    def choose_destination(self):
        if (self.gateway_id is None) == (self.custom_gateway is None):
            raise ValueError("choose exactly one registered or private gateway")
        return self


class ConnectionRotate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    api_key: SecretStr


def service(request):
    result = getattr(request.app.state.runtime, "inference", None)
    if result is None:
        raise HTTPException(503, "inference connection service unavailable")
    return result


def credential(body):
    value = body.api_key.get_secret_value()
    if not value or len(value) > 16384 or any(c in value for c in "\r\n"):
        raise HTTPException(422, "invalid credential format")
    return value


@router.get("/v1/inference-gateways", response_model=GatewayList, summary="List inference gateways")
def gateways(request: Request):
    """Lists the inference gateways this deployment supports, with their public metadata."""
    return {"items": service(request).gateway_metadata(request.state.principal)}


@router.get(
    "/v1/inference-connections", response_model=ConnectionList, summary="List inference connections"
)
def connections(request: Request):
    """Lists the caller's inference connections. Credentials are never returned."""
    s, p = service(request), request.state.principal
    return {
        "items": [s.public(r) for r in s.store.list("connection") if r["owner_id"] == p.user_id]
    }


@router.post(
    "/v1/inference-connections",
    status_code=201,
    response_model=ConnectionMetadata,
    summary="Create inference connection",
)
def create_connection(body: ConnectionCreate, request: Request):
    """Creates a connection to a gateway, or to a custom gateway, with an API key the caller
    supplies. The key is stored server-side and never returned. Requires `connections:manage`;
    returns 422 for a malformed credential.
    """
    return service(request).create(
        request.state.principal,
        body.gateway_id,
        body.name,
        credential(body),
        custom_gateway=body.custom_gateway.model_dump() if body.custom_gateway else None,
    )


@router.post(
    "/v1/inference-connections/{connection_id}/rotate",
    response_model=ConnectionMetadata,
    summary="Rotate inference credential",
)
def rotate_connection(connection_id: str, body: ConnectionRotate, request: Request):
    """Replaces a connection's API key and returns its metadata. Requires `connections:manage`."""
    return service(request).rotate(request.state.principal, connection_id, credential(body))


@router.post(
    "/v1/inference-connections/{connection_id}/disable",
    response_model=ConnectionMetadata,
    summary="Disable inference connection",
)
def disable_connection(connection_id: str, request: Request):
    """Disables a connection so new launches cannot use it. Requires `connections:manage`."""
    s, p = service(request), request.state.principal
    p.require("connections:manage")
    with s.store.transaction():
        row = s.connection(p, connection_id)
        row["disabled"] = True
        s.store.put("connection", connection_id, row)
        return s.public(row)


@router.get(
    "/v1/inference-connections/{connection_id}/models",
    response_model=ModelList,
    summary="List connection models",
)
def models(connection_id: str, request: Request, refresh: bool = False):
    """Lists the model IDs a connection offers. `refresh=true` bypasses the cached list."""
    return {
        "items": [
            {"id": model}
            for model in service(request).models(
                request.state.principal, connection_id, refresh=refresh
            )
        ]
    }


@router.get(
    "/v1/inference-connections/{connection_id}/model-catalog",
    response_model=ModelCatalog,
    summary="Get connection model catalog",
)
def model_catalog(connection_id: str, request: Request, refresh: bool = False):
    """Lists the connection's models with capability metadata. `refresh=true` bypasses the cached
    list.
    """
    return {
        "items": service(request).model_metadata(
            request.state.principal, connection_id, refresh=refresh
        )
    }


@router.post(
    "/v1/inference-connections/{connection_id}/verify",
    response_model=ConnectionMetadata,
    summary="Verify inference connection",
)
def verify(connection_id: str, request: Request):
    """Checks a connection by refreshing its model list with the stored key, and returns its
    metadata. Requires `connections:manage`.
    """
    s, p = service(request), request.state.principal
    p.require("connections:manage")
    s.models(p, connection_id, refresh=True)
    return s.public(s.connection(p, connection_id))


@router.get(
    "/v1/inference-connections/{connection_id}/deployments",
    response_model=ConnectionDeployments,
    summary="List connection deployments",
)
def deployments(connection_id: str, request: Request):
    """Lists the caller's deployments that use a connection, with their status and the connection
    revision each bound.
    """
    s, p = service(request), request.state.principal
    s.connection(p, connection_id)
    store = request.app.state.runtime.agent_store
    rows, _ = store.list_all_deployments(limit=10000, offset=0)
    return {
        "items": [
            {
                "id": r.id,
                "status": r.status.value,
                "connection_revision": r.inference_binding.get("connection_revision"),
            }
            for r in rows
            if r.owner_id == p.user_id and r.inference_binding.get("connection_id") == connection_id
        ]
    }

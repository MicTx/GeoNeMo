# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Non-secret service and capability discovery."""

from __future__ import annotations

from datetime import UTC, datetime

from fastapi import APIRouter

from geonemo.client.discovery import (
    ConsoleDiscoveryDocument,
    ConsoleServiceEndpoints,
    DiscoveryDocument,
    ServiceCapability,
    ServiceEndpoints,
)

from ..parts import runtime_parts
from ..version import API_VERSION, __version__
from .deps import RuntimeDep

router = APIRouter(prefix="/v1", tags=["discovery"])


# The toolkit's capabilities, in order. Parts add theirs between them
# (``PartRegistry.add_capability``).
_ORDER = {
    "gkb": 10,
    "gkb_projection": 20,
    "catalog": 30,
    "media": 40,
    "console": 50,
    "embedding": 60,
    "retrieval": 70,
    "status": 90,
    "mcp": 200,
}


def _capabilities(runtime: RuntimeDep) -> tuple[ServiceCapability, ...]:
    settings = runtime.settings
    toolkit = (
        ServiceCapability(
            name="gkb",
            available=settings.gkb_enabled,
            routes=("/v1/gkb/artifacts", "/v1/gkb/query"),
        ),
        ServiceCapability(
            name="gkb_projection",
            available=settings.gkb_enabled and runtime.artifact_catalog is not None,
        ),
        ServiceCapability(
            name="catalog",
            available=runtime.spatial_catalog is not None,
            routes=(
                "/v1/catalog/search",
                "/v1/catalog/ingest",
                "/v1/catalog/ingest-directory",
            ),
        ),
        ServiceCapability(
            name="media",
            available=settings.media_gateway_enabled,
            routes=(
                "/v1/media/records/{collection}/{record_id}/inspect",
                "/v1/media/records/{collection}/{record_id}/preview",
                "/v1/media/records/{collection}/{record_id}/tiles/{z}/{x}/{y}",
                "/v1/media/records/{collection}/{record_id}/pixel",
                "/v1/media/records/{collection}/{record_id}/histogram",
                "/v1/media/records/{collection}/{record_id}/download",
                "/v1/media/records/{collection}/{record_id}/product-manifest",
                "/v1/media/records/{collection}/{record_id}/georeferenced-window",
            ),
            description="Bounded media derived only from authoritative catalog records.",
        ),
        ServiceCapability(
            name="console",
            available=True,
            routes=(settings.public_console_endpoint,),
        ),
        ServiceCapability(
            name="embedding",
            available=getattr(runtime, "embedding_service", None) is not None,
            routes=(
                "/v1/embedding-models",
                "/v1/embedding-default",
                "/v1/embedding-setups",
            ),
            description="Configured embeddings using the caller's private provider connection.",
        ),
        ServiceCapability(
            name="retrieval",
            available=getattr(runtime, "retrieval_service", None) is not None,
            routes=("/v1/retrieval/contracts", "/v1/retrieval/corpora", "/v1/retrieval/search"),
            description="Shared source-bound embedding artifacts, jobs and similarity retrieval.",
        ),
        ServiceCapability(
            name="status",
            available=runtime.status_store is not None,
            routes=("/v1/health/ready", "/v1/status"),
        ),
        ServiceCapability(
            name="mcp",
            available=True,
            routes=(settings.public_mcp_endpoint,),
            description="Unified reviewed Agent Skills and Services-owned tools.",
        ),
    )
    ordered = [(_ORDER[capability.name], capability) for capability in toolkit]
    for order, factory in runtime_parts(runtime).capabilities:
        ordered.append((order, factory(runtime)))
    # An orchestration in another process reports its own (decision P216).
    port = getattr(runtime, "orchestration", None)
    if getattr(port, "remote", False):
        named = {capability.name for _, capability in ordered}
        ordered.extend(
            (item.order, item.capability)
            for item in port.capabilities()
            if item.capability.name not in named
        )
    return tuple(capability for _, capability in sorted(ordered, key=lambda item: item[0]))


@router.get(
    "/discovery",
    operation_id="getDiscovery",
    response_model=DiscoveryDocument,
    summary="Get server discovery",
)
def discovery(runtime: RuntimeDep) -> DiscoveryDocument:
    """Returns the server and API versions, the trusted-network setting, the service endpoints and
    the capabilities this deployment enables. Use it to find out which optional parts are mounted.
    """
    settings = runtime.settings
    return DiscoveryDocument(
        server_version=__version__,
        api_version=API_VERSION,
        trusted_network=settings.trusted_network,
        generated_at=datetime.now(UTC),
        endpoints=ServiceEndpoints(
            api="/v1",
            mcp=settings.public_mcp_endpoint,
            phoenix=settings.public_phoenix_endpoint,
            otlp=settings.public_otlp_endpoint,
        ),
        capabilities=_capabilities(runtime),
    )


@router.get(
    "/console/discovery",
    operation_id="getConsoleDiscovery",
    response_model=ConsoleDiscoveryDocument,
    summary="Get console discovery",
)
def console_discovery(runtime: RuntimeDep) -> ConsoleDiscoveryDocument:
    """Returns the discovery document the console reads: server identity, environment name and
    label, API version, endpoints and capabilities.
    """
    settings = runtime.settings
    labels = {
        "production": "Production",
        "production-backed-development": "Production-backed development",
        "isolated-development": "Isolated development",
    }
    return ConsoleDiscoveryDocument(
        server_version=__version__,
        server_identity=settings.server_identity,
        environment=settings.environment_identity,
        environment_label=labels[settings.environment_identity],
        api_version=API_VERSION,
        trusted_network=settings.trusted_network,
        generated_at=datetime.now(UTC),
        endpoints=ConsoleServiceEndpoints(
            api="/v1",
            mcp=settings.public_mcp_endpoint,
            phoenix=settings.public_phoenix_endpoint,
            otlp=settings.public_otlp_endpoint,
            console=settings.public_console_endpoint,
        ),
        capabilities=_capabilities(runtime),
    )

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FastAPI application factory for GeoNeMo Services."""

from __future__ import annotations

import re
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from geonemo.client import validate_project_id

from ..config import Settings, get_settings
from ..heartbeats import start_component_heartbeat
from ..parts import API_SERVICES, load_parts
from ..runtime import ServiceRuntime
from ..tracing import configure_tracing
from ..version import __version__
from .authorization import PUBLIC, authorize_request
from .body_limit import RequestBodyLimitMiddleware
from .discovery import router as discovery_router
from .mcp_catalog import router as mcp_catalog_router

_CORRELATION_ID = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")


def project_metadata_header(
    value: Annotated[
        str,
        Header(
            alias="X-GeoNemo-Project-ID",
            description=(
                "Organizational project metadata only; not an authorization or tenant boundary."
            ),
        ),
    ] = "default",
) -> str:
    try:
        return validate_project_id(value)
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail="X-GeoNemo-Project-ID must be a safe project identifier",
        ) from exc


def create_app(
    *,
    settings: Settings | None = None,
    runtime: ServiceRuntime | None = None,
    role: str | None = None,
    forward_transport=None,
) -> FastAPI:
    """The API app for ``role``: every route (``all``), or one API service's (phase 7).

    The toolkit role serves core's routes and the packs'. The agent service and monitoring
    roles serve their part's routes, with liveness and readiness. Every role authenticates
    requests the same way, against the shared access records.
    """
    resolved_settings = settings or (runtime.settings if runtime else get_settings())
    role = role or getattr(resolved_settings, "api_role", "all")
    if role not in ("all", *API_SERVICES):
        raise ValueError(f"unknown API role: {role}")
    toolkit = role in ("all", "toolkit")
    parts = getattr(runtime, "parts", None) or load_parts(role=role)
    # The routers of knowledge, tools and the optional parts, mounted at their order among
    # core's own (see parts.add_router and decision P131).
    part_routers = parts.routers_for(None if role == "all" else role)
    service_id = "geonemo-services-api" if toolkit else f"{role}-api"

    def include_part_routers(application: FastAPI, below: int) -> None:
        while part_routers and part_routers[0][0] < below:
            application.include_router(part_routers.pop(0)[1]())

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        configure_tracing(
            service_name=service_id,
            otlp_endpoint=resolved_settings.otlp_endpoint,
        )
        owned = runtime is None
        application.state.runtime = runtime or ServiceRuntime.from_environment(
            settings=resolved_settings
        )

        heartbeat = start_component_heartbeat(application.state.runtime, service_id)
        try:
            yield
        finally:
            heartbeat.close()
            if owned:
                application.state.runtime.close()

    application = FastAPI(
        title="GeoNeMo Services",
        description=(
            "Private trusted-network APIs for canonical GKB artifacts, authoritative "
            "catalog data, vector retrieval, structured telemetry, and status. "
            "Destructive administration is intentionally absent."
        ),
        version=__version__,
        lifespan=lifespan,
        dependencies=[Depends(project_metadata_header), Depends(authorize_request)],
        openapi_url="/openapi.json",
        docs_url="/docs",
        redoc_url=None,
    )
    from fastapi.openapi.utils import get_openapi

    from .path_parameters import describe_path_parameters

    def authenticated_openapi():
        if application.openapi_schema is None:
            schema = get_openapi(
                title=application.title,
                version=application.version,
                description=application.description,
                routes=application.routes,
            )
            schema.setdefault("components", {})["securitySchemes"] = {
                "ApiBearer": {
                    "type": "http",
                    "scheme": "bearer",
                    "description": "Audience-bound API OAuth access or personal token.",
                },
                "ConsoleSession": {"type": "apiKey", "in": "cookie", "name": "geonemo_session"},
            }
            schema["security"] = [{"ApiBearer": []}, {"ConsoleSession": []}]
            for path in PUBLIC:
                for operation in schema.get("paths", {}).get(path, {}).values():
                    if isinstance(operation, dict):
                        operation["security"] = []
            application.openapi_schema = describe_path_parameters(schema)
        return application.openapi_schema

    application.openapi = authenticated_openapi

    application.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.cors_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=[
            "Authorization",
            "Content-Type",
            "Idempotency-Key",
            "Range",
            "X-Correlation-ID",
            "X-GeoNemo-Project-ID",
        ],
        expose_headers=[
            "Accept-Ranges",
            "Content-Disposition",
            "Content-Length",
            "Content-Range",
            "ETag",
            "Server-Timing",
            "X-Correlation-ID",
            "X-GeoNemo-Asset-SHA256",
            "X-GeoNemo-Media-Asset",
            "X-GeoNemo-Media-Role",
            "X-GeoNemo-Project-ID",
            "X-GeoNemo-Record-Revision",
            # The media headers that parts add (PartRegistry.add_media_headers).
            *parts.exposed_headers,
        ],
    )

    @application.middleware("http")
    async def correlation_id(request: Request, call_next):
        supplied = request.headers.get("X-Correlation-ID", "")
        value = supplied if _CORRELATION_ID.fullmatch(supplied) else uuid.uuid4().hex
        request.state.correlation_id = value
        try:
            project_id = validate_project_id(request.headers.get("X-GeoNemo-Project-ID", "default"))
        except ValueError:
            response = JSONResponse(
                {"detail": "X-GeoNemo-Project-ID must be a safe project identifier"},
                status_code=400,
            )
            response.headers["X-Correlation-ID"] = value
            return response
        request.state.project_id = project_id
        response = await call_next(request)
        response.headers["X-Correlation-ID"] = value
        response.headers["X-GeoNemo-Project-ID"] = project_id
        return response

    # Registered middleware, such as knowledge's retrieval timing (decision P131).
    for middleware, options in parts.middleware:
        application.add_middleware(middleware(), **options)

    if role == "toolkit" and resolved_settings.api_service_endpoints:
        # Other services' paths go to their own processes (phase 7); clients keep one address.
        from .forwarding import ServiceForwarding

        application.add_middleware(
            ServiceForwarding,
            endpoints=resolved_settings.api_service_endpoints,
            transport=forward_transport,
        )

    # Keep the byte guard outermost so oversized bodies never enter a
    # BaseHTTPMiddleware request buffer.
    application.add_middleware(
        RequestBodyLimitMiddleware,
        max_bytes=resolved_settings.max_request_body_bytes,
    )

    include_part_routers(application, below=20)
    from .auth import router as auth_router

    if toolkit:
        application.include_router(auth_router)
    include_part_routers(application, below=40)

    from fastapi.exceptions import RequestValidationError

    @application.exception_handler(RequestValidationError)
    async def redacted_validation(request, exc):
        return JSONResponse(
            {"detail": [{k: e[k] for k in ("type", "loc", "msg")} for e in exc.errors()]},
            status_code=422,
        )

    from mcp.server.auth.routes import create_auth_routes
    from mcp.server.auth.settings import ClientRegistrationOptions, RevocationOptions
    from pydantic import AnyHttpUrl

    from ..access.oauth import OAuthProvider
    from ..access.security import ALL_SCOPES, DEFAULT_SCOPES

    class LazyProvider:
        def __getattr__(self, name):
            return getattr(OAuthProvider(application.state.runtime.access), name)

    if toolkit:
        application.router.routes.extend(
            create_auth_routes(
                LazyProvider(),
                AnyHttpUrl(resolved_settings.public_services_endpoint),
                client_registration_options=ClientRegistrationOptions(
                    enabled=True, valid_scopes=ALL_SCOPES, default_scopes=DEFAULT_SCOPES
                ),
                revocation_options=RevocationOptions(enabled=True),
            )
        )

    @application.middleware("http")
    async def private_responses(request, call_next):
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        return response

    if toolkit:
        application.include_router(discovery_router)
    # Knowledge's GKB, embedding, retrieval, layer and catalog routers (41 to 45).
    include_part_routers(application, below=46)
    if toolkit:
        application.include_router(mcp_catalog_router)
        from .events import router as events_router

        application.include_router(events_router)
    # The parts' routers below 60, then knowledge's media router (60) and the rest below 81.
    include_part_routers(application, below=81)

    # Keeping this import here avoids circular runtime setup.
    from .health import create_health_router
    from .health import router as health_router

    if toolkit:
        application.include_router(health_router)
    else:
        # Liveness and readiness for this process; status history is the toolkit's.
        application.include_router(create_health_router(service_id=service_id))
    # Tools' GPU router (82) and any later part router.
    include_part_routers(application, below=1_000_000)
    return application


app = create_app()

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Authenticate every API request and enforce ownership across execution routes."""

from __future__ import annotations

import json

from fastapi import HTTPException, Request
from starlette.concurrency import run_in_threadpool

from geonemo.client.orchestration import DELEGATE_SCOPE

from ..access.context import current_principal
from ..access.security import ALL_SCOPES, COOKIE, Principal
from ..parts import PartRegistry, runtime_parts
from ..request_timing import measure
from .routing import service_for
from .workloads import admit, authorize_workload

PUBLIC = {
    "/v1/auth/login",
    "/v1/auth/callback",
    "/v1/auth/consent",
    "/v1/health/live",
    "/v1/health/ready",
}


def _parts(runtime) -> PartRegistry:
    return runtime_parts(runtime)


def _change_scope(runtime, path: str) -> str:
    """The scope a changing request needs. Parts name the scopes of their routes."""
    if path.startswith("/v1/ontology/versions/") and path.endswith("/publish"):
        return "ontology:publish"
    if path.startswith("/v1/status/gpus"):
        return "gpu:manage"
    for prefixes, scope in _parts(runtime).route_scopes:
        if path.startswith(prefixes):
            return scope
    if path.startswith("/v1/gkb"):
        return "gkb:publish"
    return "tools:execute"


async def authorize_request(request: Request):
    with measure("auth"):
        await _authorize_request(request)


async def _authorize_request(request: Request):
    runtime = request.app.state.runtime
    if not runtime.settings.auth_enabled:
        request.state.principal = Principal(
            "offline-development", frozenset([*ALL_SCOPES, DELEGATE_SCOPE])
        )
        current_principal.set(request.state.principal)
        return
    if request.url.path in PUBLIC or request.method == "OPTIONS":
        return
    service = getattr(runtime, "access", None)
    if service is None:
        raise HTTPException(503, "authorization service unavailable")
    auth = request.headers.get("authorization", "")
    if auth:
        if not auth.startswith("Bearer "):
            raise HTTPException(401, "bearer authorization required")
        audience = (
            service.mcp_resource
            if request.url.path == "/v1/auth/mcp-delegate"
            else service.api_resource
        )
        p = service.authenticate(auth[7:], audience)
        # A service credential only reads, even where reading uses POST (decision P94),
        # except the toolkit's own on the routes its delegate scope is for (P211).
        if (
            getattr(p, "read_only", False)
            and request.method not in {"GET", "HEAD"}
            and not (
                DELEGATE_SCOPE in p.scopes
                and _change_scope(runtime, request.url.path) == DELEGATE_SCOPE
            )
        ):
            raise HTTPException(403, "service credentials are read-only")
    else:
        p = service.browser(request.cookies.get(COOKIE, ""))
        if request.method not in {"GET", "HEAD", "OPTIONS"}:
            if request.headers.get("origin") != runtime.settings.public_console_endpoint.rstrip(
                "/"
            ):
                raise HTTPException(403, "invalid request origin")
    request.state.principal = p
    current_principal.set(p)
    body = {}
    if request.headers.get("content-type", "").startswith("application/json"):
        try:
            raw = await request.body()
            parsed = json.loads(raw) if raw else {}
            body = parsed if isinstance(parsed, dict) else {}
        except (ValueError, TypeError):
            body = {}
    if p.deployment_id:
        if service_for(request.url.path) == "toolkit":
            # The toolkit checks them on its own routes, with the issuing orchestration's
            # admission (decision P212). The admission may be a request to another process,
            # so it runs in a worker thread rather than on the event loop.
            admission = await run_in_threadpool(admit, request, runtime, p)
            authorize_workload(request, runtime, p, body, admission=admission)
            return
        # On another service's routes, the part that issued them checks them.
        checks = _parts(runtime).workload_checks
        if not checks:
            raise HTTPException(403, "workload credentials are not accepted")
        for check in checks:
            check(request, runtime, p, body)
        return
    if request.url.path.startswith("/v1/auth/"):
        return
    path = request.url.path
    mutating = request.method not in {"GET", "HEAD", "OPTIONS"}
    searching = path == "/v1/retrieval/sources/resolve" or path.endswith(
        (
            "/search",
            "/window",
            "/search-page",
            "/query",
            "/overlap",
            "/catalog-page",
            "/scan",
            "/relationships",
            "/map-page",
            "/timeline-overview",
        )
    )
    p.require("services:read" if not mutating or searching else _change_scope(runtime, path))
    if not mutating:
        return
    # Parts check the records they own, such as who controls an agent deployment.
    for check in _parts(runtime).control_checks:
        check(request, runtime, p, body)
    if body.get("publication_requested"):
        p.require("gkb:publish")

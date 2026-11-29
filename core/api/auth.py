# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Browser sign-in, personal tokens, and private MCP delegation."""

from __future__ import annotations

import html
import secrets
import time
from urllib.parse import urlencode

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from pydantic import BaseModel, ConfigDict, Field

from ..access.consent import consent_policy
from ..access.oauth import OAuthProvider
from ..access.security import (
    ALL_SCOPES,
    COOKIE,
    FLOW_COOKIE,
    PERSONAL_PRUNE_AFTER_SECONDS,
    digest,
)

router = APIRouter(tags=["authorization"])


def access(request):
    return request.app.state.runtime.access


def principal(request):
    return request.state.principal


@router.get("/v1/auth/login", summary="Start sign-in")
def login(request: Request, return_to: str = "/"):
    """Redirects the browser to the configured OIDC provider and sets a short-lived login-flow
    cookie. `return_to` must be `/` or a consent path, otherwise the request fails with 400. Needs
    no credentials.
    """
    if not (return_to == "/" or return_to.startswith("/v1/auth/consent?")):
        raise HTTPException(400, "invalid login return path")
    url, binding = access(request).oidc_start(return_to)
    response = RedirectResponse(url, status_code=302)
    response.set_cookie(
        FLOW_COOKIE,
        binding,
        httponly=True,
        secure=_secure(request),
        samesite="lax",
        max_age=600,
        path="/",
    )
    return response


def _secure(request):
    return request.app.state.runtime.settings.public_console_endpoint.startswith("https://")


@router.get("/v1/auth/callback", summary="Complete sign-in")
def callback(request: Request, state: str, code: str):
    """Finishes the OIDC sign-in with the provider's `state` and `code`, sets the session cookie and
    redirects to the console. Fails with 400 when sign-in cannot be completed. Needs no credentials.
    """
    try:
        session, return_to = access(request).oidc_finish(
            state, code, request.cookies.get(FLOW_COOKIE, "")
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(400, "sign-in failed") from exc
    console = access(request).settings.public_console_endpoint.rstrip("/")
    target = console + ("/api/services" + return_to if return_to != "/" else "/")
    response = RedirectResponse(target, status_code=302)
    response.set_cookie(
        COOKIE,
        session,
        httponly=True,
        secure=_secure(request),
        samesite="lax",
        max_age=28800,
        path="/",
    )
    response.delete_cookie(FLOW_COOKIE, path="/")
    return response


@router.get("/v1/auth/me", summary="Get current principal")
def me(request: Request):
    """Returns the signed-in principal's ID, display name and granted scopes, plus an opaque
    `cache_scope` that differs for each credential.
    """
    p = principal(request)
    user = access(request).store.get("user", p.user_id)
    return {
        "id": p.user_id,
        "cache_scope": digest(
            p.user_id
            + "\0"
            + (request.cookies.get(COOKIE) or request.headers.get("authorization", ""))
        ),
        "name": user["name"] if user else p.user_id,
        "scopes": sorted(p.scopes),
    }


@router.post("/v1/auth/logout", summary="Sign out")
def logout(request: Request):
    """Deletes the browser session, clears its cookie and redirects to the console login page."""
    access(request).store.delete("session", digest(request.cookies.get(COOKIE, "")))
    response = RedirectResponse(
        access(request).settings.public_console_endpoint.rstrip("/") + "/login", status_code=303
    )
    response.delete_cookie(COOKIE, path="/")
    return response


class PersonalTokenRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=128)
    scopes: list[str] = Field(min_length=1, max_length=6)
    audience: str = Field(pattern=r"^(api|mcp)$")
    lifetime_days: int = Field(default=90, ge=1, le=90)


@router.post("/v1/auth/tokens", status_code=201, summary="Create personal token")
def create_token(body: PersonalTokenRequest, request: Request):
    """Issues a personal access token for the `api` or `mcp` audience, limited to scopes the caller
    already holds and valid for 1 to 90 days (default 90). The token value appears only in this
    response. Requires a browser session; bearer credentials get 403.
    """
    p, service = principal(request), access(request)
    # Credentials cannot mint more credentials; only a signed-in person can grant one.
    if not request.cookies.get(COOKIE) or request.headers.get("authorization"):
        raise HTTPException(403, "browser sign-in required to grant tokens")
    if not set(body.scopes) <= p.scopes or not set(body.scopes) <= set(ALL_SCOPES):
        raise HTTPException(403, "invalid token scopes")
    token, row = service.issue(
        p.user_id,
        body.scopes,
        service.api_resource if body.audience == "api" else service.mcp_resource,
        lifetime=body.lifetime_days * 86400,
        kind="personal",
    )
    row["name"] = body.name
    service.store.put("credential", row["id"], row)
    return {"id": row["id"], "token": token, "expires_at": row["expires_at"]}


@router.get("/v1/auth/tokens", summary="List personal tokens")
def list_tokens(request: Request):
    """Lists the caller's personal tokens with ID, name, scopes, audience and expiry. Token values
    are never returned. An expired token is listed for 30 days after its expiry.
    """
    # The same cutoff the pruning uses, applied here too: pruning removes a bounded number of
    # records per call, so a token may outlive its 30 days in the store for a while.
    cutoff = time.time() - PERSONAL_PRUNE_AFTER_SECONDS
    return {
        "items": [
            {k: r[k] for k in ("id", "name", "scopes", "audience", "expires_at")}
            for r in access(request).store.list("credential")
            if r["user_id"] == principal(request).user_id
            and r["kind"] == "personal"
            and r["expires_at"] > cutoff
        ]
    }


@router.delete("/v1/auth/tokens/{token_id}", status_code=204, summary="Revoke personal token")
def revoke_token(token_id: str, request: Request):
    """Revokes one of the caller's personal tokens. Returns 404 when the token does not exist or
    belongs to someone else.
    """
    row = access(request).store.get("credential", token_id)
    if not row or row["user_id"] != principal(request).user_id or row["kind"] != "personal":
        raise HTTPException(404, "token not found")
    access(request).revoke(token_id)


@router.get("/v1/auth/consent", response_class=HTMLResponse, summary="Show consent page")
def consent(request: Request, request_id: str):
    """Shows the OAuth consent page for a pending authorization request. Redirects to sign-in when
    there is no browser session, and fails with 400 when the request has expired.
    """
    service = access(request)
    row = service.store.get("oauth_request", request_id)
    if not row or row["expires_at"] <= time.time():
        raise HTTPException(400, "authorization request expired")
    try:
        service.browser(request.cookies.get(COOKIE, ""))
    except HTTPException:
        return RedirectResponse(
            "/api/services/v1/auth/login?"
            + urlencode({"return_to": "/v1/auth/consent?" + urlencode({"request_id": request_id})}),
            302,
        )
    session = service.store.get("session", digest(request.cookies[COOKIE]))
    client = service.store.get("oauth_client", row["client_id"])
    name = html.escape(str(client.get("client_name") or "External application"))
    scopes = html.escape(", ".join(row["params"].get("scopes") or []))
    destination = html.escape(row["params"]["redirect_uri"])
    response = HTMLResponse(f'''<!doctype html><title>Authorize GeoNeMo access</title>
        <h1>Allow {name} to access GeoNeMo?</h1><p>Permissions: {scopes}</p>
        <p>Return destination: {destination}</p>
        <form method="post">
        <input type="hidden" name="request_id" value="{html.escape(request_id)}">
        <input type="hidden" name="csrf" value="{session["csrf"]}">
        <button name="decision" value="allow">Allow</button>
        <button name="decision" value="deny">Deny</button></form>''')
    # Chromium checks the post-consent redirect against form-action as well as the POST.
    response.headers["Content-Security-Policy"] = consent_policy(row["params"]["redirect_uri"])
    response.headers["Cache-Control"] = "no-store"
    return response


@router.post("/v1/auth/consent", summary="Submit consent decision")
async def approve(request: Request):
    """Records the decision from the consent form. On `allow` it redirects to finish the OAuth
    authorization; any other decision discards the request. Requires a browser session and a valid
    CSRF value (403 otherwise).
    """
    form = await request.form()
    service = access(request)
    p = service.browser(request.cookies.get(COOKIE, ""))
    session = service.store.get("session", digest(request.cookies[COOKIE]))
    if not secrets.compare_digest(str(form.get("csrf", "")), session["csrf"]):
        raise HTTPException(403, "invalid consent")
    if form.get("decision") != "allow":
        service.store.delete("oauth_request", str(form.get("request_id", "")))
        return RedirectResponse(service.settings.public_console_endpoint + "/", 303)
    return RedirectResponse(OAuthProvider(service).approve(str(form["request_id"]), p), 303)


@router.post("/v1/auth/mcp-delegate", summary="Issue MCP delegation token")
def delegate(request: Request):
    """Exchanges the caller's credential for a five-minute API token limited to the `services:read`,
    `tools:execute` and `gkb:publish` scopes the caller holds. For the MCP server only; it must
    present the configured delegation key header (403 otherwise).
    """
    service = access(request)
    configured = service.settings.mcp_delegation_key
    supplied = request.headers.get("x-geonemo-mcp-delegation", "")
    if not configured or not secrets.compare_digest(supplied, configured.get_secret_value()):
        raise HTTPException(403, "delegation denied")
    p = principal(request)
    # MCP tools receive only their API capabilities, including when the caller
    # is a GPU operator or the isolated development principal has every scope.
    scopes = sorted(p.scopes & {"services:read", "tools:execute", "gkb:publish"})
    token, row = service.issue(
        p.user_id,
        scopes,
        service.api_resource,
        lifetime=300,
        kind="delegation",
        parent_id=digest(request.headers["authorization"][7:]),
        deployment_id=p.deployment_id,
        grant=p.grant,
    )
    return {
        "token": token,
        "subject": p.user_id,
        "scopes": scopes,
        "expires_at": int(row["expires_at"]),
        "resource": service.mcp_resource,
    }

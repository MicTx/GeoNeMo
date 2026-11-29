# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MCP SDK OAuth server provider, backed by existing OIDC and durable grants."""

from __future__ import annotations

import secrets
import time
from urllib.parse import urlencode, urlsplit

from fastapi import HTTPException
from mcp.server.auth.provider import (
    AccessToken,
    AuthorizationCode,
    RefreshToken,
    RegistrationError,
    TokenError,
)
from mcp.shared.auth import OAuthClientInformationFull, OAuthToken

from .security import digest


class OAuthProvider:
    def __init__(self, access):
        self.access, self.store = access, access.store

    async def get_client(self, client_id):
        row = self.store.get("oauth_client", client_id)
        return OAuthClientInformationFull.model_validate(row) if row else None

    async def register_client(self, client_info):
        if client_info.token_endpoint_auth_method != "none":
            raise RegistrationError(
                "invalid_client_metadata", "Only public PKCE clients are supported"
            )
        for uri in client_info.redirect_uris:
            parsed = urlsplit(str(uri))
            if (
                parsed.fragment
                or parsed.username
                or parsed.password
                or not (
                    parsed.scheme == "https"
                    or (
                        parsed.scheme == "http"
                        and parsed.hostname in {"localhost", "127.0.0.1", "::1"}
                    )
                )
            ):
                raise RegistrationError(
                    "invalid_redirect_uri", "HTTPS or loopback redirect required"
                )
        self.store.put("oauth_client", client_info.client_id, client_info.model_dump(mode="json"))

    async def authorize(self, client, params):
        if params.resource not in {self.access.api_resource, self.access.mcp_resource}:
            raise HTTPException(400, "invalid_target")
        key = secrets.token_urlsafe(32)
        self.store.put(
            "oauth_request",
            key,
            {
                "client_id": client.client_id,
                "params": params.model_dump(mode="json"),
                "expires_at": time.time() + 600,
            },
        )
        console = self.access.settings.public_console_endpoint.rstrip("/")
        return console + "/api/services/v1/auth/consent?" + urlencode({"request_id": key})

    def approve(self, key, principal):
        with self.store.transaction():
            row = self.store.get("oauth_request", key)
            if not row or row["expires_at"] <= time.time():
                raise HTTPException(400, "authorization request expired")
            self.store.delete("oauth_request", key)
            p = row["params"]
            scopes = p.get("scopes") or []
            if not set(scopes) <= principal.scopes:
                raise HTTPException(403, "insufficient_scope")
            code = secrets.token_urlsafe(32)
            self.store.put(
                "oauth_code",
                digest(code),
                {
                    "client_id": row["client_id"],
                    "scopes": scopes,
                    "expires_at": time.time() + 120,
                    "code_challenge": p["code_challenge"],
                    "redirect_uri": p["redirect_uri"],
                    "redirect_uri_provided_explicitly": p["redirect_uri_provided_explicitly"],
                    "resource": p["resource"],
                    "subject": principal.user_id,
                },
            )
            values = {"code": code}
            if p.get("state") is not None:
                values["state"] = p["state"]
            return (
                p["redirect_uri"] + ("&" if "?" in p["redirect_uri"] else "?") + urlencode(values)
            )

    async def load_authorization_code(self, client, authorization_code):
        row = self.store.get("oauth_code", digest(authorization_code))
        if not row or row["client_id"] != client.client_id or row["expires_at"] <= time.time():
            return None
        return AuthorizationCode(code=authorization_code, **row)

    def _tokens(self, user_id, scopes, resource, client_id, family, expires_at):
        token, _ = self.access.issue(user_id, scopes, resource, client_id=client_id, family=family)
        refresh = secrets.token_urlsafe(32)
        self.store.put(
            "refresh",
            digest(refresh),
            {
                "client_id": client_id,
                "scopes": scopes,
                "resource": resource,
                "subject": user_id,
                "family": family,
                "expires_at": expires_at,
                "used": False,
            },
        )
        return OAuthToken(
            access_token=token,
            token_type="Bearer",
            expires_in=3600,
            refresh_token=refresh,
            scope=" ".join(scopes),
        )

    async def exchange_authorization_code(self, client, authorization_code):
        with self.store.transaction():
            row = self.store.get("oauth_code", digest(authorization_code.code))
            if not row or row["expires_at"] <= time.time() or row["client_id"] != client.client_id:
                raise TokenError("invalid_grant", "Authorization code is invalid")
            self.store.delete("oauth_code", digest(authorization_code.code))
            return self._tokens(
                row["subject"],
                row["scopes"],
                row["resource"],
                client.client_id,
                secrets.token_urlsafe(32),
                int(time.time()) + 2592000,
            )

    async def load_refresh_token(self, client, refresh_token):
        with self.store.transaction():
            row = self.store.get("refresh", digest(refresh_token))
            if not row or row["client_id"] != client.client_id:
                return None
            if row["used"]:
                self.store.put("revoked_family", row["family"], {"revoked": True})
                return None
            if row["expires_at"] <= time.time() or self.store.get("revoked_family", row["family"]):
                return None
            return RefreshToken(
                token=refresh_token, **{k: v for k, v in row.items() if k not in {"family", "used"}}
            )

    async def exchange_refresh_token(self, client, refresh_token, scopes):
        with self.store.transaction():
            key = digest(refresh_token.token)
            row = self.store.get("refresh", key)
            if (
                not row
                or row["used"]
                or row["expires_at"] <= time.time()
                or row["client_id"] != client.client_id
                or self.store.get("revoked_family", row["family"])
                or not set(scopes) <= set(row["scopes"])
            ):
                raise TokenError("invalid_grant", "Refresh credential is invalid")
            row["used"] = True
            self.store.put("refresh", key, row)
            return self._tokens(
                row["subject"],
                scopes,
                row["resource"],
                client.client_id,
                row["family"],
                row["expires_at"],
            )

    async def load_access_token(self, token):
        row = self.store.get("credential", digest(token))
        if not row:
            return None
        try:
            self.access.authenticate(token, row["audience"])
        except HTTPException:
            return None
        return AccessToken(
            token=token,
            client_id=row["client_id"],
            scopes=row["scopes"],
            expires_at=int(row["expires_at"]),
            resource=row["audience"],
            subject=row["user_id"],
        )

    async def revoke_token(self, token):
        with self.store.transaction():
            row = self.store.get("refresh", digest(token.token))
            if row:
                self.store.put("revoked_family", row["family"], {"revoked": True})
            self.access.revoke(digest(token.token))

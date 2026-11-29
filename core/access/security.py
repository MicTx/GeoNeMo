# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""OIDC identity and opaque, audience-bound authorization credentials."""

from __future__ import annotations

import hashlib
import re
import secrets
import time
from dataclasses import dataclass

from fastapi import HTTPException

from geonemo.client.orchestration import DELEGATE_SCOPE

SCOPES = ["services:read", "tools:execute", "agents:control", "gkb:publish", "connections:manage"]
ALL_SCOPES = [*SCOPES, "gpu:manage", "ontology:publish", "collections:manage"]
DEFAULT_SCOPES = SCOPES[:3]
COOKIE = "geonemo_session"
FLOW_COOKIE = "geonemo_login"
# A service credential reads the API for another backend process, such as the agent
# controller reading the event feeds (decision P94). It changes nothing, except on the
# routes DELEGATE_SCOPE is for.
# The toolkit's own service credential also carries DELEGATE_SCOPE, to act for its callers
# at an agent orchestration's /v1/orchestration/ operations, which may change the
# orchestration's records (decision P211). Only an in-process issuer grants it, and no
# other credential can carry it.
SERVICE_KIND = "service"
SERVICE_SCOPES = ("services:read",)
# Issuing a service credential prunes those that expired at least this long ago, with
# their by-name records. The margin keeps any credential the API could still
# accept, even where the issuing and the checking process disagree on the time.
SERVICE_PRUNE_AFTER_SECONDS = 3600
# At most this many expired names per issuance, oldest first. This bounds the queries
# pruning makes under the access store's lock, which authentication also takes. Each
# container start adds at most one name, so later issuances drain any backlog.
SERVICE_PRUNE_LIMIT = 100
# Other expired access records are pruned at sign-in and when the host issues deployment
# check credentials (P229). The margin is the one above; an expired personal token
# stays longer, so its owner still sees in the token list that it expired (P230).
EXPIRED_PRUNE_AFTER_SECONDS = SERVICE_PRUNE_AFTER_SECONDS
PERSONAL_PRUNE_AFTER_SECONDS = 30 * 86400
# At most this many records per call, the earliest expired first (P231).
EXPIRED_PRUNE_LIMIT = 500
# The record kinds that expire, each with an ``expires_at``. Service credentials are not
# here: their by-name records go with them (``prune_service_tokens``).
EXPIRING_KINDS = ("oidc_flow", "oauth_request", "oauth_code", "session", "refresh", "credential")
_SERVICE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def service_name(name):
    if not isinstance(name, str) or not _SERVICE_NAME.fullmatch(name):
        raise ValueError("service names are 1-64 letters, digits, '.', '_' or '-'")
    return name


@dataclass(frozen=True)
class Principal:
    user_id: str
    scopes: frozenset[str]
    deployment_id: str | None = None
    grant: dict | None = None
    # A service credential: only safe (GET or HEAD) requests are accepted.
    read_only: bool = False

    def require(self, scope):
        if scope not in self.scopes:
            raise HTTPException(
                403,
                "insufficient_scope",
                headers={"WWW-Authenticate": f'Bearer error="insufficient_scope", scope="{scope}"'},
            )


class AccessService:
    def __init__(self, settings, store):
        self.settings, self.store = settings, store

    @property
    def api_resource(self):
        return self.settings.public_services_endpoint.rstrip("/")

    @property
    def mcp_resource(self):
        return self.settings.public_mcp_endpoint.rstrip("/")

    def identity(self, issuer, subject, name):
        user_id = digest(issuer + "\0" + subject)
        self.store.put(
            "user", user_id, {"id": user_id, "name": name, "issuer": issuer, "subject": subject}
        )
        return user_id

    def gpu_operator(self, user_id):
        return user_id in self.settings.gpu_operator_user_ids or (
            self.settings.gpu_all_authenticated_operators
            and self.store.get("user", user_id) is not None
        )

    def issue(
        self,
        user_id,
        scopes,
        audience,
        *,
        lifetime=3600,
        kind="access",
        client_id="personal",
        family=None,
        deployment_id=None,
        grant=None,
        parent_id=None,
    ):
        if "gpu:manage" in scopes and (
            deployment_id or not self.gpu_operator(user_id)
        ):
            raise HTTPException(403, "GPU control requires an authorized operator account")
        allowed = set(ALL_SCOPES) | ({DELEGATE_SCOPE} if kind == SERVICE_KIND else set())
        if audience not in {self.api_resource, self.mcp_resource} or not set(scopes) <= allowed:
            raise HTTPException(400, "invalid credential scope or audience")
        value = secrets.token_urlsafe(32)
        record = {
            "id": digest(value),
            "user_id": user_id,
            "scopes": scopes,
            "audience": audience,
            "expires_at": time.time() + lifetime,
            "kind": kind,
            "client_id": client_id,
            "family": family,
            "deployment_id": deployment_id,
            "grant": grant,
            "parent_id": parent_id,
        }
        self.store.put("credential", record["id"], record)
        return value, record

    def deployment_check_credentials(self, *, publication=False, lifetime=3600):
        """Host-local bootstrap checks, without a browser session or identity impersonation."""
        if not 60 <= lifetime <= 3600:
            raise ValueError("deployment check lifetime must be between 60 and 3600 seconds")
        scopes = ["services:read", "tools:execute"] + (["gkb:publish"] if publication else [])
        self.prune_expired()
        result = {}
        for name, resource in (("api", self.api_resource), ("mcp", self.mcp_resource)):
            value, record = self.issue(
                "host-local-deployment-check",
                scopes,
                resource,
                lifetime=lifetime,
                kind="deployment-check",
            )
            result[name] = {"token": value, "expires_at": record["expires_at"]}
        return result

    def authenticate(self, value, audience):
        record = self.store.get("credential", digest(value))
        if not record or record["expires_at"] <= time.time() or record["audience"] != audience:
            raise HTTPException(401, "invalid_token", headers={"WWW-Authenticate": "Bearer"})
        if record.get("parent_id"):
            parent = self.store.get("credential", record["parent_id"])
            if (
                not parent
                or parent["expires_at"] <= time.time()
                or (parent.get("family") and self.store.get("revoked_family", parent["family"]))
            ):
                raise HTTPException(401, "invalid_token")
        if record.get("family") and self.store.get("revoked_family", record["family"]):
            raise HTTPException(401, "invalid_token")
        if record.get("deployment_id") and self.store.get(
            "revoked_workload", record["deployment_id"]
        ):
            raise HTTPException(401, "invalid_token")
        if "gpu:manage" in record["scopes"] and (
            record.get("deployment_id")
            or not self.gpu_operator(record["user_id"])
        ):
            raise HTTPException(403, "GPU operator authorization was removed")
        return Principal(
            record["user_id"],
            frozenset(record["scopes"]),
            record.get("deployment_id"),
            record.get("grant"),
            read_only=record.get("kind") == SERVICE_KIND,
        )

    def issue_service_token(self, name, *, lifetime=365 * 86400, delegate=False):
        """A read-only API credential for a backend service; returns its value once.

        Only its digest is stored, like every credential. A name has one token at a
        time: issuing the name again replaces the earlier token. Issuing also prunes
        other names' expired service credentials (``prune_service_tokens``). ``delegate``
        adds ``toolkit:delegate`` for the toolkit's own calls to an orchestration (P211);
        the host command never passes it.
        """
        scopes = [*SERVICE_SCOPES, *([DELEGATE_SCOPE] if delegate else [])]
        name = service_name(name)
        if not 60 <= lifetime <= 3650 * 86400:
            raise ValueError("service token lifetime must be between 60 seconds and 10 years")
        with self.store.transaction():
            pruned = self.prune_service_tokens(keep=name)
            previous = self.store.get("service_credential", name)
            value, record = self.issue(
                SERVICE_KIND + ":" + name,
                scopes,
                self.api_resource,
                lifetime=lifetime,
                kind=SERVICE_KIND,
                client_id=SERVICE_KIND,
            )
            if previous:
                self.store.delete("credential", previous["credential_id"])
            self.store.put(
                "service_credential",
                name,
                {
                    "name": name,
                    "credential_id": record["id"],
                    "issued_at": time.time(),
                    "expires_at": record["expires_at"],
                },
            )
        return {
            "name": name,
            "token": value,
            "scopes": scopes,
            "expires_at": record["expires_at"],
            "replaced": bool(previous),
            "pruned": pruned,
        }

    def prune_service_tokens(self, *, keep=None):
        """Delete the service credentials that expired at least an hour ago, and their
        records; returns how many names were pruned.

        A process that issues itself a credential under a per-container name leaves one
        name behind at each container start; this bounds them. A credential is kept
        while its by-name record or the credential itself expires later than the margin,
        so one the API still accepts is never removed. ``keep`` is the name being issued,
        which replaces its own token instead. Each call checks at most
        ``SERVICE_PRUNE_LIMIT`` expired names, the earliest first; later calls continue.
        """
        cutoff = time.time() - SERVICE_PRUNE_AFTER_SECONDS
        pruned = 0
        with self.store.transaction():
            expired = sorted(
                (
                    row
                    for row in self.store.list("service_credential")
                    if row["name"] != keep and row.get("expires_at", 0) <= cutoff
                ),
                key=lambda row: row.get("expires_at", 0),
            )
            for row in expired[:SERVICE_PRUNE_LIMIT]:
                credential = self.store.get("credential", row["credential_id"])
                if credential is not None and credential["expires_at"] > cutoff:
                    # Only editing the store by hand makes a record expire before its
                    # credential. Align the record, so the name leaves the expired ones
                    # and never takes a later call's checks from names it can prune.
                    self.store.put(
                        "service_credential",
                        row["name"],
                        {**row, "expires_at": credential["expires_at"]},
                    )
                    continue
                self.store.delete("credential", row["credential_id"])
                self.store.delete("service_credential", row["name"])
                pruned += 1
        return pruned

    def prune_expired(self, *, limit=EXPIRED_PRUNE_LIMIT):
        """Delete access records that expired at least an hour ago; returns how many.

        Covers sign-in flows, OAuth requests and codes, sessions, refresh credentials and
        every credential except service credentials (``prune_service_tokens``). Nothing
        the API still accepts is removed: each of these is refused from its
        ``expires_at``, and the margin covers processes that disagree on the time. A used
        refresh credential is kept until then too, so replaying it still revokes its
        family while any credential of the family can be valid. An expired personal token
        is kept for ``PERSONAL_PRUNE_AFTER_SECONDS``, so the token list still shows it.
        Each call deletes at most ``limit`` records, the earliest expired first; later
        calls continue.
        """
        now = time.time()
        cutoff = now - EXPIRED_PRUNE_AFTER_SECONDS
        personal_cutoff = now - PERSONAL_PRUNE_AFTER_SECONDS
        # Each query returns at most ``limit`` keys, the earliest expired first, so a
        # backlog costs no more under the access store's lock than a small store does.
        queries = [
            *((kind, cutoff, {}) for kind in EXPIRING_KINDS if kind != "credential"),
            ("credential", cutoff, {"exclude": (SERVICE_KIND, "personal")}),
            ("credential", personal_cutoff, {"only": ("personal",)}),
        ]
        with self.store.transaction():
            expired = sorted(
                (expires_at, kind, key)
                for kind, before, record_kinds in queries
                for key, expires_at in self.store.expired(
                    kind, before, limit=limit, **record_kinds
                )
            )[:limit]
            for kind in EXPIRING_KINDS:
                keys = [key for _, expired_kind, key in expired if expired_kind == kind]
                if keys:
                    self.store.delete_many(kind, keys)
        return len(expired)

    def revoke_service_token(self, name):
        name = service_name(name)
        with self.store.transaction():
            row = self.store.get("service_credential", name)
            if row:
                self.store.delete("credential", row["credential_id"])
                self.store.delete("service_credential", name)
        return {"name": name, "revoked": bool(row)}

    def session(self, user_id):
        self.prune_expired()
        value = secrets.token_urlsafe(32)
        self.store.put(
            "session",
            digest(value),
            {
                "user_id": user_id,
                "expires_at": time.time() + 28800,
                "csrf": secrets.token_urlsafe(32),
            },
        )
        return value

    def browser(self, value):
        row = self.store.get("session", digest(value)) if value else None
        if not row or row["expires_at"] <= time.time():
            raise HTTPException(401, "sign-in required")
        scopes = set(SCOPES)
        if self.gpu_operator(row["user_id"]):
            scopes.add("gpu:manage")
        return Principal(row["user_id"], frozenset(scopes))

    def revoke(self, credential_id):
        with self.store.transaction():
            row = self.store.get("credential", credential_id)
            if row and row.get("family"):
                self.store.put("revoked_family", row["family"], {"revoked": True})
            self.store.delete("credential", credential_id)

    def revoke_workload(self, deployment_id):
        self.store.put("revoked_workload", deployment_id, {"revoked": True})

    def oidc_start(self, return_to):
        import httpx
        from authlib.integrations.httpx_client import OAuth2Client

        if not self.settings.oidc_issuer or not self.settings.oidc_client_id:
            raise HTTPException(503, "OIDC is not configured")
        with httpx.Client(timeout=15, follow_redirects=False) as client:
            response = client.get(
                self.settings.oidc_issuer.rstrip("/") + "/.well-known/openid-configuration"
            )
            response.raise_for_status()
            metadata = response.json()
        if metadata.get("issuer") != self.settings.oidc_issuer:
            raise HTTPException(503, "OIDC issuer mismatch")
        for field in ("authorization_endpoint", "token_endpoint", "jwks_uri"):
            if not str(metadata.get(field, "")).startswith("https://"):
                raise HTTPException(503, "OIDC requires HTTPS endpoints")
        verifier = secrets.token_urlsafe(48)
        nonce = secrets.token_urlsafe(32)
        oauth = OAuth2Client(
            self.settings.oidc_client_id,
            redirect_uri=self.settings.oidc_callback_url,
            code_challenge_method="S256",
        )
        try:
            url, state = oauth.create_authorization_url(
                metadata["authorization_endpoint"],
                scope="openid profile email",
                nonce=nonce,
                code_verifier=verifier,
            )
        finally:
            oauth.close()
        binding = secrets.token_urlsafe(32)
        self.store.put(
            "oidc_flow",
            digest(state),
            {
                "state": state,
                "nonce": nonce,
                "verifier": verifier,
                "metadata": metadata,
                "return_to": return_to,
                "binding": digest(binding),
                "expires_at": time.time() + 600,
            },
        )
        return url, binding

    def oidc_finish(self, state, code, binding):
        import httpx
        from authlib.integrations.httpx_client import OAuth2Client
        from authlib.jose import JsonWebToken
        from authlib.oidc.core import CodeIDToken

        with self.store.transaction():
            flow = self.store.get("oidc_flow", digest(state))
            if (
                not flow
                or flow["expires_at"] <= time.time()
                or not secrets.compare_digest(flow["binding"], digest(binding))
            ):
                raise HTTPException(400, "invalid login state")
            self.store.delete("oidc_flow", digest(state))
        secret = self.settings.oidc_client_secret
        with OAuth2Client(
            self.settings.oidc_client_id,
            client_secret=secret.get_secret_value() if secret else None,
            redirect_uri=self.settings.oidc_callback_url,
            timeout=15,
            code_challenge_method="S256",
        ) as oauth:
            token = oauth.fetch_token(
                flow["metadata"]["token_endpoint"],
                code=code,
                code_verifier=flow["verifier"],
                grant_type="authorization_code",
            )
        with httpx.Client(timeout=15, follow_redirects=False) as client:
            response = client.get(flow["metadata"]["jwks_uri"])
            response.raise_for_status()
            jwks = response.json()
        claims = JsonWebToken(["RS256", "RS384", "RS512", "ES256", "ES384", "ES512"]).decode(
            token["id_token"],
            jwks,
            claims_cls=CodeIDToken,
            claims_options={
                "iss": {"essential": True, "value": self.settings.oidc_issuer},
                "aud": {"essential": True, "value": self.settings.oidc_client_id},
                "exp": {"essential": True},
                "sub": {"essential": True},
            },
            claims_params={
                "nonce": flow["nonce"],
                "client_id": self.settings.oidc_client_id,
                "access_token": token.get("access_token"),
            },
        )
        claims.validate(leeway=30)
        user = self.identity(claims["iss"], claims["sub"], claims.get("name", claims["sub"]))
        return self.session(user), flow["return_to"]

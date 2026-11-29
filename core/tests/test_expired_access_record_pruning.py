# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sign-in and the deployment check prune expired access records (P229 to P231)."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from geonemo.core.access import oauth, security
from geonemo.core.access.security import (
    EXPIRED_PRUNE_AFTER_SECONDS,
    EXPIRED_PRUNE_LIMIT,
    PERSONAL_PRUNE_AFTER_SECONDS,
    AccessService,
    digest,
)
from geonemo.core.access.store import MemoryAccessStore
from geonemo.core.config import Settings

DAY = 86_400
MARGIN = EXPIRED_PRUNE_AFTER_SECONDS


@pytest.fixture
def system(monkeypatch):
    now = [1_000_000.0]
    clock = SimpleNamespace(time=lambda: now[0])
    monkeypatch.setattr(security, "time", clock)
    monkeypatch.setattr(oauth, "time", clock)
    store = MemoryAccessStore()
    return SimpleNamespace(
        now=now, store=store, access=AccessService(Settings(_env_file=None), store)
    )


def _kinds(store):
    return sorted(kind for kind, _ in store.records)


def _accepted(access, token):
    try:
        access.authenticate(token, access.api_resource)
    except HTTPException:
        return False
    return True


def _issue(access, kind, lifetime, **options):
    token, record = access.issue(
        "user", ["services:read"], access.api_resource, lifetime=lifetime, kind=kind, **options
    )
    return token, record


def test_every_expiring_kind_is_pruned_an_hour_after_it_expires(system):
    access, store, now = system.access, system.store, system.now
    _issue(access, "access", 3600)
    _issue(access, "deployment-check", 3600)
    _issue(access, "delegation", 300)
    _issue(access, "workload", 3600, deployment_id="deployment-1")
    store.put("session", "s", {"user_id": "user", "expires_at": now[0] + 3600, "csrf": "c"})
    store.put("oidc_flow", "f", {"state": "x", "expires_at": now[0] + 600})
    store.put("oauth_request", "r", {"client_id": "c", "expires_at": now[0] + 600})
    store.put("oauth_code", "o", {"client_id": "c", "expires_at": now[0] + 120})
    store.put("refresh", "t", {"family": "f", "used": True, "expires_at": now[0] + 3600})
    now[0] += 3600 + MARGIN - 1
    # The four short-lived records are past the margin; the hour-long ones are not yet.
    assert access.prune_expired() == 4
    assert _kinds(store) == ["credential", "credential", "credential", "refresh", "session"]
    now[0] += 1
    assert access.prune_expired() == 5
    assert store.records == {}


def test_records_the_api_still_accepts_are_kept(system):
    access, store, now = system.access, system.store, system.now
    valid, _ = _issue(access, "access", 3 * DAY)
    workload, _ = _issue(access, "workload", 3650 * DAY, deployment_id="deployment-1")
    session = access.session("user")
    _issue(access, "access", 60)
    now[0] += 3 * 3600
    assert access.prune_expired() == 1
    assert _accepted(access, valid) and _accepted(access, workload)
    assert access.browser(session).user_id == "user"
    # Records without an expiry are never touched.
    store.put("user", "user", {"id": "user"})
    store.put("revoked_family", "family", {"revoked": True})
    store.put("oauth_client", "client", {"client_id": "client"})
    now[0] += 3650 * DAY
    access.prune_expired()
    assert _kinds(store) == ["oauth_client", "revoked_family", "user"]


def test_an_expired_personal_token_stays_listed_for_thirty_days(system):
    access, store, now = system.access, system.store, system.now
    _, personal = _issue(access, "personal", DAY)
    now[0] += DAY + PERSONAL_PRUNE_AFTER_SECONDS - 1
    assert access.prune_expired() == 0
    assert store.get("credential", personal["id"]) is not None
    now[0] += 1
    assert access.prune_expired() == 1 and store.records == {}


def test_service_credentials_are_left_to_their_own_pruning(system):
    access, store, now = system.access, system.store, system.now
    access.issue_service_token("wakes.a", lifetime=DAY)
    now[0] += 30 * DAY
    assert access.prune_expired() == 0
    assert _kinds(store) == ["credential", "service_credential"]


def test_a_used_refresh_credential_revokes_its_family_while_the_family_can_be_valid(system):
    """Pruning never drops a used refresh credential while one of its family's access
    credentials can still be accepted, so a replay still revokes the family."""
    access, store, now = system.access, system.store, system.now
    provider = oauth.OAuthProvider(access)
    client = SimpleNamespace(client_id="client")
    family_expiry = int(now[0]) + 30 * DAY
    first = provider._tokens(
        "user", ["services:read"], access.api_resource, "client", "family", family_expiry
    )
    refresh = asyncio.run(provider.load_refresh_token(client, first.refresh_token))
    # The family's last access credential is issued just before the family expires.
    now[0] = family_expiry - 1
    last = asyncio.run(provider.exchange_refresh_token(client, refresh, ["services:read"]))
    now[0] = family_expiry + MARGIN - 2
    assert _accepted(access, last.access_token)
    access.prune_expired()
    assert store.get("refresh", digest(first.refresh_token))["used"] is True
    assert asyncio.run(provider.load_refresh_token(client, first.refresh_token)) is None
    assert store.get("revoked_family", "family") == {"revoked": True}
    assert not _accepted(access, last.access_token)
    # Once nothing of the family can be accepted, its refresh credentials go.
    now[0] = family_expiry + MARGIN
    access.prune_expired()
    assert [kind for kind in _kinds(store) if kind == "refresh"] == []


def test_sign_in_and_the_deployment_check_prune(system):
    access, store, now = system.access, system.store, system.now
    _issue(access, "delegation", 300)
    now[0] += 300 + MARGIN
    access.session("user")
    assert _kinds(store) == ["session"]
    _issue(access, "delegation", 300)
    now[0] += 300 + MARGIN
    checks = access.deployment_check_credentials()
    assert sorted(checks) == ["api", "mcp"]
    assert sorted(row["kind"] for row in store.list("credential")) == ["deployment-check"] * 2


def test_one_call_prunes_a_bounded_number_of_records_oldest_first(system):
    access, store, now = system.access, system.store, system.now
    backlog = EXPIRED_PRUNE_LIMIT + 50
    for index in range(backlog):
        store.put("session", f"s{index:04}", {"user_id": "u", "expires_at": now[0] + index})
    now[0] += backlog + MARGIN
    assert access.prune_expired() == EXPIRED_PRUNE_LIMIT
    assert sorted(key for _, key in store.records)[0] == f"s{EXPIRED_PRUNE_LIMIT:04}"
    assert access.prune_expired() == 50 and store.records == {}
    assert access.prune_expired() == 0


def test_the_stores_return_a_bounded_number_of_expired_keys(system):
    """A backlog is not read whole under the access store's lock."""
    store, now = system.store, system.now
    for index in range(40):
        store.put("session", f"s{index:02}", {"user_id": "u", "expires_at": now[0] + index})
    for kind in ("service", "personal", "access", "delegation"):
        store.put("credential", kind, {"kind": kind, "expires_at": now[0]})
    assert store.expired("session", now[0] + 100, limit=3) == [
        ("s00", now[0]),
        ("s01", now[0] + 1),
        ("s02", now[0] + 2),
    ]
    assert store.expired("session", now[0] + 1, limit=10) == [("s00", now[0]), ("s01", now[0] + 1)]
    others = store.expired("credential", now[0], limit=10, exclude=("service", "personal"))
    assert [key for key, _ in others] == ["access", "delegation"]
    personal = store.expired("credential", now[0], limit=10, only=("personal",))
    assert [key for key, _ in personal] == ["personal"]

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Issuing a service credential prunes the expired ones (decisions P200, P201)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from geonemo.core.access import security
from geonemo.core.access.security import (
    SERVICE_PRUNE_AFTER_SECONDS,
    SERVICE_PRUNE_LIMIT,
    AccessService,
)
from geonemo.core.access.store import MemoryAccessStore
from geonemo.core.config import Settings

DAY = 86_400


@pytest.fixture
def system(monkeypatch):
    now = [1_000_000.0]
    monkeypatch.setattr(security, "time", SimpleNamespace(time=lambda: now[0]))
    store = MemoryAccessStore()
    return SimpleNamespace(
        now=now, store=store, access=AccessService(Settings(_env_file=None), store)
    )


def _names(store):
    return sorted(row["name"] for row in store.list("service_credential"))


def _service_credentials(store):
    return [row for row in store.list("credential") if row["kind"] == "service"]


def _accepted(access, token):
    try:
        access.authenticate(token, access.api_resource)
    except HTTPException:
        return False
    return True


def test_issuing_prunes_only_credentials_expired_past_the_margin(system):
    access, now = system.access, system.now
    old = access.issue_service_token("wakes.old", lifetime=DAY)
    recent = access.issue_service_token("wakes.recent", lifetime=DAY + 1800)
    valid = access.issue_service_token("wakes.valid", lifetime=3 * DAY)
    now[0] += DAY + SERVICE_PRUNE_AFTER_SECONDS
    # wakes.old expired an hour ago; wakes.recent half an hour ago; wakes.valid is valid.
    assert not _accepted(access, old["token"]) and not _accepted(access, recent["token"])
    issued = access.issue_service_token("wakes.new", lifetime=DAY)
    assert issued["pruned"] == 1 and issued["replaced"] is False
    assert _names(system.store) == ["wakes.new", "wakes.recent", "wakes.valid"]
    assert len(_service_credentials(system.store)) == 3
    assert _accepted(access, valid["token"]) and _accepted(access, issued["token"])
    now[0] += 1800
    assert access.issue_service_token("monitoring.new", lifetime=DAY)["pruned"] == 1
    assert _names(system.store) == ["monitoring.new", "wakes.new", "wakes.valid"]


def test_a_name_issued_again_is_replaced_not_pruned(system):
    access, now = system.access, system.now
    access.issue_service_token("feeds", lifetime=DAY)
    now[0] += 2 * DAY
    again = access.issue_service_token("feeds", lifetime=DAY)
    assert again["replaced"] is True and again["pruned"] == 0
    assert _names(system.store) == ["feeds"] and len(_service_credentials(system.store)) == 1


def test_a_credential_that_outlives_its_record_is_kept(system):
    """The record and the credential agree when issued; if they ever disagree, the later
    expiry wins, so nothing the API accepts is removed."""
    access, store, now = system.access, system.store, system.now
    issued = access.issue_service_token("wakes.a", lifetime=DAY)
    row = store.get("service_credential", "wakes.a")
    store.put("service_credential", "wakes.a", {**row, "expires_at": now[0]})
    now[0] += 2 * SERVICE_PRUNE_AFTER_SECONDS
    assert access.prune_service_tokens() == 0
    assert _accepted(access, issued["token"])
    # The record now expires with its credential, so the name is no longer an expired one.
    assert store.get("service_credential", "wakes.a")["expires_at"] == issued["expires_at"]


def test_kept_names_do_not_block_later_expired_names(system):
    """A full window of kept names ahead of a prunable one delays it by one call only."""
    access, store, now = system.access, system.store, system.now
    kept = [f"wakes.kept-{index:03}" for index in range(SERVICE_PRUNE_LIMIT)]
    for name in kept:
        access.issue_service_token(name, lifetime=3 * DAY)
    access.issue_service_token("wakes.gone", lifetime=DAY)
    # Hand edits: each kept record now expires before every other name's.
    for name in kept:
        row = store.get("service_credential", name)
        store.put("service_credential", name, {**row, "expires_at": now[0] - DAY})
    now[0] += DAY + SERVICE_PRUNE_AFTER_SECONDS
    assert access.prune_service_tokens() == 0
    assert access.prune_service_tokens() == 1
    assert "wakes.gone" not in _names(store) and len(_names(store)) == SERVICE_PRUNE_LIMIT


def test_a_record_whose_credential_is_gone_is_pruned(system):
    access, store, now = system.access, system.store, system.now
    access.issue_service_token("wakes.a", lifetime=DAY)
    store.delete("credential", store.get("service_credential", "wakes.a")["credential_id"])
    now[0] += DAY + SERVICE_PRUNE_AFTER_SECONDS
    assert access.prune_service_tokens() == 1 and _names(store) == []


def test_pruning_leaves_other_credentials_alone(system):
    access, store, now = system.access, system.store, system.now
    personal, _ = access.issue("user", ["services:read"], access.api_resource, lifetime=60)
    access.issue_service_token("wakes.a", lifetime=60)
    now[0] += DAY
    access.issue_service_token("wakes.b", lifetime=DAY)
    kinds = sorted(row["kind"] for row in store.list("credential"))
    assert kinds == ["access", "service"] and _names(store) == ["wakes.b"]
    assert not _accepted(access, personal)


def test_per_container_names_do_not_grow_the_store_without_bound(system):
    """A new container every six hours for 30 days, each overlapping the previous one."""
    access, store, now = system.access, system.store, system.now
    interval = 6 * 3600
    # Names issued within the last day and the margin.
    bound = (DAY + SERVICE_PRUNE_AFTER_SECONDS) // interval + 1
    running = None
    for generation in range(120):
        issued = access.issue_service_token(f"wakes.host-{generation}", lifetime=DAY)
        if running is not None:
            # The previous container keeps reading until the rollout stops it.
            assert _accepted(access, running["token"])
        running = issued
        assert len(store.list("service_credential")) <= bound
        assert len(_service_credentials(store)) <= bound
        now[0] += interval
    assert len(store.list("service_credential")) == bound


def test_one_issuance_prunes_a_bounded_number_of_names_oldest_first(system):
    """A backlog never holds the access store's lock for long; later issuances drain it."""
    access, store, now = system.access, system.store, system.now
    backlog = SERVICE_PRUNE_LIMIT + 50
    for index in range(backlog):
        access.issue_service_token(f"wakes.host-{index}", lifetime=DAY)
        now[0] += 1
    now[0] += DAY + SERVICE_PRUNE_AFTER_SECONDS
    first = access.issue_service_token("wakes.next", lifetime=DAY)
    assert first["pruned"] == SERVICE_PRUNE_LIMIT
    assert _names(store)[:3] == ["wakes.host-100", "wakes.host-101", "wakes.host-102"]
    second = access.issue_service_token("monitoring.next", lifetime=DAY)
    assert second["pruned"] == backlog - SERVICE_PRUNE_LIMIT
    assert _names(store) == ["monitoring.next", "wakes.next"]

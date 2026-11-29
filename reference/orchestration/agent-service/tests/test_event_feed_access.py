# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The controller's own credential for the toolkit's event feeds (decisions P93, P94)."""

from types import SimpleNamespace

import pytest

from geonemo.client.errors import ServicesClientError
from geonemo.core.access.security import service_name
from geonemo.reference.orchestration.agent_service.events.feed_access import (
    LIFETIME_SECONDS,
    SelfIssuedFeed,
    process_credential_name,
)


class Access:
    def __init__(self):
        self.issued = []

    def issue_service_token(self, name, *, lifetime):
        self.issued.append((name, lifetime))
        return {"token": f"token-{len(self.issued)}"}


class Client:
    def __init__(self, endpoint, token, failures=()):
        self.endpoint, self.token = endpoint, token
        self.failures = list(failures)
        self.reads = []
        self.closed = False

    def catalog(self, collection, **kwargs):
        if self.failures:
            raise self.failures.pop(0)
        self.reads.append(("catalog", collection, kwargs))
        return self.token

    def gkb(self, project_id, **kwargs):
        self.reads.append(("gkb", project_id, kwargs))
        return self.token

    def close(self):
        self.closed = True


def feed(access, clock, clients, failures=()):
    def factory(endpoint, token):
        client = Client(endpoint, token, failures if not clients else ())
        clients.append(client)
        return client

    return SelfIssuedFeed(
        lambda: access,
        "http://services-live:8000",
        name="wakes.test",
        clock=lambda: clock[0],
        client_factory=factory,
    )


def test_the_controller_issues_one_short_lived_credential_and_renews_it_at_half_life():
    access, clock, clients = Access(), [1000.0], []
    reader = feed(access, clock, clients)
    assert reader.available
    assert reader.catalog("north", after=3, limit=10) == "token-1"
    assert reader.gkb("project-a", after=0) == "token-1"
    assert access.issued == [("wakes.test", LIFETIME_SECONDS)]
    assert clients[0].endpoint == "http://services-live:8000"
    assert clients[0].reads == [
        ("catalog", "north", {"after": 3, "limit": 10}),
        ("gkb", "project-a", {"after": 0}),
    ]
    clock[0] += LIFETIME_SECONDS / 2
    assert reader.catalog("north") == "token-2"
    # A read in progress may still use the replaced client: it closes at the next renewal.
    assert len(access.issued) == 2 and not clients[0].closed
    clock[0] += LIFETIME_SECONDS / 2
    assert reader.catalog("north") == "token-3"
    assert clients[0].closed and not clients[1].closed


def test_a_refused_credential_is_issued_again_once():
    access, clock, clients = Access(), [0.0], []
    refused = ServicesClientError("invalid_token", status_code=401, operation="readCatalogEvents")
    reader = feed(access, clock, clients, failures=[refused])
    assert reader.catalog("north") == "token-2"
    assert len(access.issued) == 2


def test_other_errors_reach_the_wake_consumer():
    access, clock, clients = Access(), [0.0], []
    forbidden = ServicesClientError("forbidden", status_code=403, operation="readCatalogEvents")
    reader = feed(access, clock, clients, failures=[forbidden])
    with pytest.raises(ServicesClientError):
        reader.catalog("north")
    assert len(access.issued) == 1


def test_without_the_access_store_nothing_is_issued():
    reader = SelfIssuedFeed(lambda: None, "http://services-live:8000", name="wakes.test")
    assert not reader.available
    with pytest.raises(RuntimeError, match="access store"):
        reader.catalog("north")


@pytest.mark.parametrize(
    "hostname", ["live-agent-controller-0123456789abcdef", "host with spaces", "x" * 80]
)
def test_each_process_has_its_own_valid_credential_name(hostname):
    name = process_credential_name(hostname)
    assert name.startswith("wakes.") and service_name(name) == name


def test_the_access_store_is_looked_up_when_first_read():
    runtime = SimpleNamespace()
    reader = SelfIssuedFeed(lambda: getattr(runtime, "access", None), "http://api:8000")
    assert not reader.available
    runtime.access = Access()
    assert reader.available


def test_restarted_controllers_keep_their_credential_and_do_not_grow_the_store(monkeypatch):
    """Each container issues under its own name; issuing prunes the expired ones."""
    from fastapi import HTTPException

    from geonemo.core.access import security
    from geonemo.core.access.security import AccessService
    from geonemo.core.access.store import MemoryAccessStore
    from geonemo.core.config import Settings

    now = [1_000_000.0]
    monkeypatch.setattr(security, "time", SimpleNamespace(time=lambda: now[0]))
    store = MemoryAccessStore()
    access = AccessService(Settings(_env_file=None), store)

    def accepted(reader):
        try:
            access.authenticate(reader.catalog("north"), access.api_resource)
        except HTTPException:
            return False
        return True

    def controller(generation):
        return SelfIssuedFeed(
            lambda: access,
            "http://services-live:8000",
            name=process_credential_name(f"live-agent-controller-{generation}"),
            clock=lambda: now[0],
            client_factory=lambda endpoint, token: Client(endpoint, token),
        )

    # A rollout every 30 hours for 90 days. Each controller reads every hour, so it
    # renews its credential twice; the new one starts while the old one still runs.
    running = controller(0)
    assert accepted(running)
    for generation in range(1, 73):
        for _ in range(30):
            now[0] += 3600
            assert accepted(running)
        replacement = controller(generation)
        assert accepted(replacement) and accepted(running)
        running = replacement
        # The two running controllers' names; the earlier ones expired and were pruned.
        assert len(store.list("service_credential")) == 2
    assert len([row for row in store.list("credential") if row["kind"] == "service"]) == 2

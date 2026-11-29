# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Monitoring's HTTP reader of the agent service: credential, endpoint and errors (#96).

Its answers against the agent service's own API are checked in
deploy/tests/test_monitoring_reads_agent_service_over_http.py, which needs both parts.
"""

from __future__ import annotations

from types import SimpleNamespace

import httpx
import pytest

from geonemo.client.transport import HttpTransport
from geonemo.core.agent_service_reader import AgentServiceUnavailableError
from geonemo.core.config import Settings
from geonemo.core.conflicts import RecordNotFoundError
from geonemo.reference.application.monitoring import agent_service_http
from geonemo.reference.application.monitoring.agent_service_http import (
    HttpAgentServiceReader,
    process_credential_name,
)


class Access:
    def __init__(self):
        self.issued = []

    def issue_service_token(self, name, *, lifetime):
        self.issued.append((name, lifetime))
        return {"token": f"token-{len(self.issued)}", "name": name}


def _mock_reader(handler, **kwargs):
    seen = []

    def factory(url, token):
        seen.append(token)
        return HttpTransport(
            url, token=token, client=httpx.Client(transport=httpx.MockTransport(handler))
        )

    reader = HttpAgentServiceReader("http://services-api:8000", transport_factory=factory, **kwargs)
    return reader, seen


def test_the_process_issues_its_own_read_only_credential_and_renews_it():
    access = Access()
    clock = [0.0]
    refused = []

    def handler(request):
        token = request.headers["authorization"].removeprefix("Bearer ")
        if token in refused:
            return httpx.Response(401, json={"detail": "refused"})
        return httpx.Response(200, json={"items": []})

    reader, seen = _mock_reader(
        handler, access=lambda: access, name="monitoring.host", clock=lambda: clock[0]
    )
    assert reader.available
    assert reader.list_agents() == [] and reader.list_agents() == []
    assert access.issued == [("monitoring.host", agent_service_http.LIFETIME_SECONDS)]
    clock[0] += agent_service_http.LIFETIME_SECONDS / 2
    reader.list_agents()
    assert seen == ["token-1", "token-2"]
    # An operator revoked it: the API refuses it once, and the process issues another.
    refused.append("token-2")
    assert reader.list_agents() == []
    assert seen == ["token-1", "token-2", "token-3"]


def test_an_explicit_token_is_used_as_is_and_never_issued():
    access = Access()
    reader, seen = _mock_reader(
        lambda request: httpx.Response(401), token="operator-token", access=lambda: access
    )
    with pytest.raises(AgentServiceUnavailableError):
        reader.list_agents()
    assert seen == ["operator-token"] and access.issued == []


def test_without_a_credential_or_a_reachable_service_reads_are_unavailable():
    reader, _ = _mock_reader(lambda request: httpx.Response(200), access=lambda: None)
    assert not reader.available
    with pytest.raises(AgentServiceUnavailableError):
        reader.list_agents()

    def answers(status):
        return lambda request: httpx.Response(status, json={"detail": "x"})

    for status in (502, 503, 500):
        reader, _ = _mock_reader(answers(status), token="t")
        with pytest.raises(AgentServiceUnavailableError):
            reader.list_runs()
    # A toolkit API without the agent service has no such collection.
    reader, _ = _mock_reader(answers(404), token="t")
    with pytest.raises(AgentServiceUnavailableError):
        reader.list_agents()
    with pytest.raises(RecordNotFoundError):
        reader.get_agent("agent")
    reader, _ = _mock_reader(answers(422), token="t")
    with pytest.raises(ValueError):
        reader.list_runs(project_id="bad")


def test_a_failing_access_store_makes_reads_unavailable_not_fatal():
    class Failing:
        def issue_service_token(self, name, *, lifetime):
            raise ConnectionError("access store down")

    reader, seen = _mock_reader(
        lambda request: httpx.Response(200, json={"items": []}), access=lambda: Failing()
    )
    # The agent monitor's loop skips a cycle on this error instead of stopping.
    with pytest.raises(AgentServiceUnavailableError):
        reader.list_agents()
    assert seen == []


def test_restarted_monitoring_processes_keep_their_credential_and_do_not_grow_the_store(
    monkeypatch,
):
    """Each container issues under its own name; issuing prunes the expired ones."""
    from fastapi import HTTPException

    from geonemo.core.access import security
    from geonemo.core.access.security import AccessService
    from geonemo.core.access.store import MemoryAccessStore

    now = [1_000_000.0]
    monkeypatch.setattr(security, "time", SimpleNamespace(time=lambda: now[0]))
    store = MemoryAccessStore()
    access = AccessService(Settings(_env_file=None), store)

    def handler(request):
        token = request.headers["authorization"].removeprefix("Bearer ")
        try:
            access.authenticate(token, access.api_resource)
        except HTTPException:
            return httpx.Response(401, json={"detail": "refused"})
        return httpx.Response(200, json={"items": []})

    def monitoring(generation):
        reader, seen = _mock_reader(
            handler,
            access=lambda: access,
            name=process_credential_name(f"live-monitoring-api-{generation}"),
            clock=lambda: now[0],
        )
        return reader, seen

    # A rollout every 30 hours for 90 days; each process reads every hour, renewing its
    # credential twice, and the new one serves beside the old one for a while.
    running, seen = monitoring(0)
    for generation in range(1, 73):
        for _ in range(30):
            now[0] += 3600
            assert running.list_agents() == []
        replacement, replacement_seen = monitoring(generation)
        assert replacement.list_agents() == [] and running.list_agents() == []
        # No read was refused: each process issued only at its start and its renewals.
        assert len(seen) == 3
        running, seen = replacement, replacement_seen
        assert len(store.list("service_credential")) == 2
    assert len([row for row in store.list("credential") if row["kind"] == "service"]) == 2


def test_the_credential_name_follows_the_service_name_rules():
    assert process_credential_name("monitoring-api-1") == "monitoring.monitoring-api-1"
    assert process_credential_name("a" * 80) == ("monitoring." + "a" * 80)[:64]
    assert process_credential_name("host name/1") == "monitoring.host-name-1"


@pytest.mark.parametrize(
    ("role", "endpoints", "in_process", "expected"),
    [
        ("all", {}, True, None),
        ("all", {}, False, "http://services-api:8000"),
        ("monitoring", {}, True, "http://services-api:8000"),
        (
            "toolkit",
            {"agent-service": "http://agent-service-api:8000"},
            True,
            "http://agent-service-api:8000",
        ),
        (
            "all",
            {"agent-service": "http://agent-service-api:8000"},
            True,
            "http://agent-service-api:8000",
        ),
    ],
)
def test_monitoring_reads_over_http_where_the_agent_service_runs_elsewhere(
    role, endpoints, in_process, expected
):
    settings = Settings(
        api_role=role,
        api_service_endpoints=endpoints,
        services_api_endpoint="http://services-api:8000",
    )
    original = object() if in_process else None
    runtime = SimpleNamespace(settings=settings, agent_service_reader=original)
    agent_service_http.attach(runtime)
    reader = runtime.agent_service_reader
    if expected is None:
        assert reader is original
    else:
        assert isinstance(reader, HttpAgentServiceReader) and reader._endpoint == expected

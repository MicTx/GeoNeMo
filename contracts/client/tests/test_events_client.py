# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The event feed client: typed pages, paging parameters and an expired cursor."""

from __future__ import annotations

import httpx
import pytest

from geonemo.client import GeoNeMoClient
from geonemo.client.errors import ServicesProtocolError, ServicesUnavailableError
from geonemo.client.events import EventCursorExpiredError, EventsClient

CATALOG_ITEM = {
    "id": "catalog:north:3",
    "type": "catalog.record.changed.v1",
    "occurred_at": "2026-11-18T10:00:00+00:00",
    "collection": "north",
    "revision": 3,
    "record_id": "scene-3",
    "before": None,
    "after": {"product": "S2MSI2A"},
}
GKB_ITEM = {
    "id": "gkb:abc",
    "type": "gkb.project.changed.v1",
    "occurred_at": "2026-11-18T10:00:00Z",
    "sequence": 7,
    "project_id": "coast",
    "artifact_id": "gkb_01J00000000000000000000000",
    "content_hash": "f" * 64,
    "origin": {"instance_id": "agent-1", "ancestry": ["agent-1"], "trace_relations": []},
}


def _client(handler):
    return EventsClient(
        "https://services.example.test",
        token="service-token",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )


def test_pages_are_typed_and_send_the_position_and_limit():
    seen = []

    def handler(request):
        seen.append(request)
        if "/catalog/" in request.url.path:
            return httpx.Response(200, json={"items": [CATALOG_ITEM], "latest": 3, "earliest": 1})
        return httpx.Response(200, json={"items": [GKB_ITEM], "latest": 7, "earliest": None})

    client = _client(handler)
    catalog = client.catalog("north", after=2, limit=50)
    assert catalog.items[0].revision == 3 and catalog.latest == 3
    gkb = client.gkb("coast", after=6)
    assert gkb.items[0].sequence == 7 and gkb.items[0].origin.instance_id == "agent-1"
    assert gkb.earliest is None
    assert seen[0].url.path == "/v1/events/catalog/north"
    assert dict(seen[0].url.params) == {"after": "2", "limit": "50"}
    assert dict(seen[1].url.params) == {"after": "6", "limit": "100"}
    assert seen[0].method == "GET"
    assert seen[0].headers["authorization"] == "Bearer service-token"


def test_an_expired_cursor_carries_the_feed_bounds():
    def handler(request):
        return httpx.Response(
            410,
            json={
                "detail": {
                    "code": "CURSOR_EXPIRED",
                    "message": "the feed no longer keeps every event after this position",
                    "latest": 40,
                    "earliest": 31,
                }
            },
        )

    with pytest.raises(EventCursorExpiredError) as expired:
        _client(handler).catalog("north", after=3)
    assert (expired.value.latest, expired.value.earliest) == (40, 31)
    assert expired.value.status_code == 410 and "north" not in str(expired.value)


def test_invalid_and_failed_responses_map_to_typed_errors():
    responses = iter(
        [
            httpx.Response(410, json={"detail": "gone"}),
            httpx.Response(200, json={"items": [{"id": "x"}], "latest": 1}),
            httpx.Response(503, json={"detail": "down"}),
        ]
    )
    client = _client(lambda request: next(responses))
    with pytest.raises(ServicesProtocolError):
        client.gkb("coast")
    with pytest.raises(ServicesProtocolError):
        client.gkb("coast")
    with pytest.raises(ServicesUnavailableError):
        client.gkb("coast")


def test_arguments_are_checked_before_any_request():
    client = _client(lambda request: pytest.fail("no request expected"))
    for call in (
        lambda: client.catalog("north", limit=0),
        lambda: client.catalog("north", limit=501),
        lambda: client.catalog("north", after=-1),
        lambda: client.catalog("../north"),
        lambda: client.gkb("-coast"),
    ):
        with pytest.raises(ValueError):
            call()


def test_the_toolkit_client_has_the_events_area():
    with GeoNeMoClient("https://services.example.test") as client:
        assert isinstance(client.events, EventsClient)
        assert client.events.base_url == client.gkb.base_url

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The collection listing pages by name (decisions P232 and P233)."""

from types import SimpleNamespace

from geonemo.client.catalog import CatalogClient, CollectionInfo, CollectionList
from geonemo.core.access.context import current_principal
from geonemo.core.access.security import Principal
from geonemo.core.config import Settings
from geonemo.knowledge.api.catalog import list_collections
from geonemo.knowledge.inventory import ToolkitInventory


def _catalog(names):
    def collection_counts(*, limit=64, after=""):
        following = sorted(name for name in names if name > after)
        return {name: 1 for name in following[:limit]}

    return SimpleNamespace(collection_counts=collection_counts)


def _layers(ids, *, page=100):
    calls = []

    def collections(principal, *, after, limit):
        calls.append(after)
        following = sorted(name for name in ids if name > after)[: min(limit, page)]
        more = len([name for name in ids if name > after]) > len(following)
        return [SimpleNamespace(id=name) for name in following], (following[-1] if more else None)

    return SimpleNamespace(storage=SimpleNamespace(collections=collections)), calls


def _runtime(names, **values):
    settings = Settings(_env_file=None, catalog_collection="c000")
    return SimpleNamespace(
        settings=settings,
        catalog_collections=set,
        spatial_catalog=_catalog(names),
        **values,
    )


def _all(runtime, *, limit=None):
    names, after, pages = [], "", 0
    while True:
        page = list_collections(runtime, after=after, limit=limit)
        pages += 1
        names.extend(item.name for item in page.items)
        if page.next_after is None:
            return names, pages
        assert page.next_after > after
        after = page.next_after


def test_an_unpaged_request_gets_the_first_64_and_no_continuation():
    names = [f"c{index:03}" for index in range(150)]
    page = list_collections(_runtime(names))
    assert [item.name for item in page.items] == names[:64]
    assert page.next_after is None
    assert "next_after" not in page.model_dump(exclude_none=True)


def test_paging_reaches_every_collection_once_in_name_order():
    names = [f"c{index:03}" for index in range(150)]
    listed, pages = _all(_runtime(names))
    assert listed == names and pages == 3
    listed, pages = _all(_runtime(names), limit=7)
    assert listed == names and pages == 22
    exact, pages = _all(_runtime(names[:64]))
    assert exact == names[:64] and pages == 1


def test_catalog_and_layer_only_collections_merge_in_one_order():
    catalog = [f"c{index:03}" for index in range(0, 100, 2)]
    layer_only = [f"c{index:03}" for index in range(1, 100, 2)] + ["zz-notes"]
    layers, _ = _layers(layer_only + catalog[:5], page=10)
    runtime = _runtime(catalog, layer_service=layers)
    token = current_principal.set(Principal("alice", frozenset({"services:read"})))
    try:
        listed, _ = _all(runtime, limit=16)
    finally:
        current_principal.reset(token)
    assert listed == sorted(catalog + layer_only)


def test_a_registry_in_another_order_loses_no_collection():
    """The registry may sort by locale, not bytes; the listing compares names itself."""
    ids = ["apple", "Zebra", "mango"]

    def collections(principal, *, after, limit):
        ordered = sorted(ids, key=str.lower)
        following = [name for name in ordered if name.lower() > after.lower()][:2]
        more = len([name for name in ordered if name.lower() > after.lower()]) > 2
        return [SimpleNamespace(id=name) for name in following], (following[-1] if more else None)

    runtime = _runtime(
        [], layer_service=SimpleNamespace(storage=SimpleNamespace(collections=collections))
    )
    token = current_principal.set(Principal("alice", frozenset({"services:read"})))
    try:
        listed, pages = _all(runtime, limit=1)
    finally:
        current_principal.reset(token)
    assert listed == ["Zebra", "apple", "c000", "mango"] and pages == 4


def test_a_continuation_never_names_a_collection_outside_a_workload_s_grant(monkeypatch):
    from geonemo.knowledge.api import catalog as catalog_api

    monkeypatch.setattr(catalog_api, "_LAYER_COLLECTION_PAGES", 2)
    # The first registry pages are all outside the workload's grant.
    hidden = [f"a{index:03}" for index in range(30)]

    def collections(principal, *, after, limit):
        following = sorted(name for name in [*hidden, "z-granted"] if name > after)[:10]
        visible = [SimpleNamespace(id=name) for name in following if name == "z-granted"]
        return visible, (following[-1] if len(following) == 10 else None)

    runtime = _runtime(
        [], layer_service=SimpleNamespace(storage=SimpleNamespace(collections=collections))
    )
    token = current_principal.set(Principal("alice", frozenset({"services:read"})))
    try:
        first = list_collections(runtime, after="", limit=64)
    finally:
        current_principal.reset(token)
    # The scan's budget ran out before the granted collection, as before paging; the
    # response carries no registry key.
    assert [item.name for item in first.items] == ["c000"]
    assert first.next_after is None


def test_the_launch_inventory_sees_collections_past_the_first_page():
    names = [f"c{index:03}" for index in range(150)]
    assert ToolkitInventory(_runtime(names)).ready_collections() == frozenset(names)


def test_the_listing_and_its_readers_have_no_page_budget():
    names = [f"c{index:04}" for index in range(64 * 64 + 5)]
    assert ToolkitInventory(_runtime(names)).ready_collections() == frozenset(names)


def test_the_client_refuses_a_listing_that_does_not_advance():
    import pytest

    from geonemo.client.errors import ServicesProtocolError

    def stuck(method, path, response_type, *, operation, params=None):
        return CollectionList(
            items=(CollectionInfo(name="a", record_count=1, status="ready"),), next_after="a"
        )

    client = CatalogClient.__new__(CatalogClient)
    client._transport = SimpleNamespace(request_json=stuck)
    with pytest.raises(ServicesProtocolError):
        client.list_collections()


def test_the_client_follows_pages_and_still_reads_an_older_server():
    names = [f"c{index:03}" for index in range(150)]
    requests = []

    def request_json(method, path, response_type, *, operation, params=None):
        requests.append(dict(params))
        following = [name for name in names if name > params.get("after", "")]
        page = following[: params["limit"]]
        return CollectionList(
            items=tuple(CollectionInfo(name=name, record_count=1, status="ready") for name in page),
            next_after=page[-1] if len(following) > len(page) else None,
        )

    client = CatalogClient.__new__(CatalogClient)
    client._transport = SimpleNamespace(request_json=request_json)
    assert [item.name for item in client.list_collections()] == names
    assert requests == [
        {"limit": 64},
        {"limit": 64, "after": "c063"},
        {"limit": 64, "after": "c127"},
    ]

    # A server from before paging ignores the parameters and sends no continuation.
    def older(method, path, response_type, *, operation, params=None):
        return CollectionList.model_validate(
            {"items": [{"name": name, "record_count": 1, "status": "ready"} for name in names[:64]]}
        )

    client._transport = SimpleNamespace(request_json=older)
    assert [item.name for item in client.list_collections()] == names[:64]

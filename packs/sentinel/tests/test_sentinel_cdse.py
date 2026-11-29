# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

import httpx
import pytest

from geonemo.packs.sentinel.cdse import (
    CDSE_STAC_SEARCH_URL,
    CdseProtocolError,
    CdseRequestError,
    CdseS3InventoryClient,
    CdseS3SafeLocation,
    CdseSafeLocationError,
    CdseStacClient,
    CdseStacItem,
    IncompleteCdseListingError,
    UnsafeCdseKeyError,
    resolve_s3_safe_location,
)

S1_COLLECTION = "sentinel-1-grd"
S2_COLLECTION = "sentinel-2-l2a"
SAFE_PREFIX = "Sentinel-1/SAR/IW_GRDH_1S-COG/2026/08/18/S1C_IW_GRDH_EXAMPLE_COG.SAFE/"


def _feature(
    collection: str,
    item_id: str,
    *,
    links: list[dict[str, Any]] | None = None,
    assets: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "type": "Feature",
        "stac_version": "1.1.0",
        "id": item_id,
        "collection": collection,
        "geometry": None,
        "bbox": None,
        "properties": {"datetime": "2026-08-18T22:41:53Z", "proj:code": None},
        "links": links or [],
        "assets": assets or {},
    }


def _item(
    *,
    links: list[dict[str, Any]] | None = None,
    assets: dict[str, Any] | None = None,
) -> CdseStacItem:
    raw = _feature(S1_COLLECTION, "s1-item", links=links, assets=assets)
    enclosures = tuple(link for link in raw["links"] if link.get("rel") == "enclosure")
    return CdseStacItem(
        item_id="s1-item",
        collection=S1_COLLECTION,
        raw=raw,
        enclosure_links=enclosures,
    )


class FakeS3Client:
    def __init__(self, responses: list[Any]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def list_objects_v2(self, **kwargs: Any) -> Mapping[str, Any]:
        self.calls.append(kwargs)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def _location() -> CdseS3SafeLocation:
    return CdseS3SafeLocation(
        bucket="eodata",
        prefix=SAFE_PREFIX,
        href=f"s3://eodata/{SAFE_PREFIX}",
        source="enclosure",
    )


def test_search_all_queries_supported_collections_separately() -> None:
    calls: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        calls.append(body)
        collection = body["collections"][0]
        return httpx.Response(
            200,
            json={
                "type": "FeatureCollection",
                "features": [_feature(collection, f"{collection}-item")],
                "links": [],
            },
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        result = CdseStacClient(http_client).search_all(
            {
                "collections": ["must-be-overridden"],
                "datetime": "2026-08-01T00:00:00Z/2026-08-19T00:00:00Z",
                "intersects": {"type": "Polygon", "coordinates": []},
                "limit": 50,
            }
        )

    assert [call["collections"] for call in calls] == [[S1_COLLECTION], [S2_COLLECTION]]
    assert [item.collection for item in result] == [S1_COLLECTION, S2_COLLECTION]


def test_search_follows_post_next_link_method_body_token_and_headers_verbatim() -> None:
    next_body = {
        "collections": [S1_COLLECTION],
        "datetime": "2026-08-01T00:00:00Z/2026-08-19T00:00:00Z",
        "limit": 1,
        "token": "next:sentinel-1-grd:opaque/item-token",
    }
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(
                200,
                json={
                    "features": [_feature(S1_COLLECTION, "page-1")],
                    "links": [
                        {
                            "rel": "next",
                            "href": "/v1/search",
                            "method": "POST",
                            "body": next_body,
                            "headers": {"X-CDSE-Cursor": "verbatim"},
                        }
                    ],
                },
            )
        assert request.method == "POST"
        assert str(request.url) == CDSE_STAC_SEARCH_URL
        assert json.loads(request.content) == next_body
        assert request.headers["X-CDSE-Cursor"] == "verbatim"
        return httpx.Response(
            200,
            json={"features": [_feature(S1_COLLECTION, "page-2")], "links": []},
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        items = CdseStacClient(http_client).search_collection(
            S1_COLLECTION,
            {"datetime": next_body["datetime"], "limit": 1},
        )

    assert [item.item_id for item in items] == ["page-1", "page-2"]


def test_search_follows_get_next_href_without_synthesizing_a_body() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(
                200,
                json={
                    "features": [],
                    "links": [{"rel": "next", "href": "/v1/search?token=opaque"}],
                },
            )
        assert request.method == "GET"
        assert request.url.params["token"] == "opaque"
        assert request.content == b""
        return httpx.Response(200, json={"features": [], "links": []})

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        CdseStacClient(http_client).search_collection(S1_COLLECTION, {"limit": 1})

    assert len(requests) == 2


def test_search_retries_transient_statuses_and_honors_retry_after() -> None:
    attempts = 0
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, headers={"Retry-After": "0.25"})
        if attempts == 2:
            return httpx.Response(503)
        return httpx.Response(200, json={"features": [], "links": []})

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        CdseStacClient(
            http_client,
            max_attempts=3,
            backoff_seconds=0.5,
            sleep=sleeps.append,
        ).search_collection(S1_COLLECTION, {"limit": 1})

    assert attempts == 3
    assert sleeps == [0.25, 1.0]


def test_search_does_not_retry_non_transient_client_error() -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(400, json={"detail": "bad filter"})

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        with pytest.raises(CdseRequestError, match="status 400"):
            CdseStacClient(http_client, max_attempts=3).search_collection(
                S1_COLLECTION, {"limit": 1}
            )

    assert attempts == 1


def test_search_preserves_raw_item_and_enclosure_link() -> None:
    enclosure = {
        "rel": "enclosure",
        "href": f"s3://eodata/{SAFE_PREFIX}",
        "type": "application/x-directory",
        "auth:refs": ["s3"],
        "provider:opaque": {"keep": True},
    }
    raw = _feature(
        S1_COLLECTION,
        "preserved",
        links=[enclosure, {"rel": "self", "href": "https://example.invalid/item"}],
        assets={
            "Product": {
                "href": "https://download.dataspace.copernicus.eu/odata/v1/Products(uuid)/$value",
                "file:size": 3_424_038_905,
                "file:checksum": "d50110eaff92c91b7ea5d9ce9da13c51b042a6",
            }
        },
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"features": [raw], "links": []})

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        item = CdseStacClient(http_client).search_collection(S1_COLLECTION, {})[0]

    assert item.raw == raw
    assert item.enclosure_links == (enclosure,)
    assert item.raw["assets"]["Product"]["file:size"] > 2**31
    assert item.raw["properties"]["proj:code"] is None


def test_search_rejects_repeated_next_request() -> None:
    next_link = {
        "rel": "next",
        "href": CDSE_STAC_SEARCH_URL,
        "method": "POST",
        "body": {"collections": [S1_COLLECTION], "token": "stuck"},
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"features": [], "links": [next_link]})

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        with pytest.raises(CdseProtocolError, match="repeated"):
            CdseStacClient(http_client).search_collection(S1_COLLECTION, {})


def test_safe_location_prefers_enclosure_and_normalizes_to_safe_root() -> None:
    enclosure = {
        "rel": "enclosure",
        "href": f"s3://eodata/{SAFE_PREFIX}measurement/example.tiff",
        "type": "application/x-directory",
    }

    location = resolve_s3_safe_location(_item(links=[enclosure]))

    assert location == _location()


def test_safe_location_falls_back_to_historical_item_asset_prefix() -> None:
    # Some historical CDSE S1 Items have no rel=enclosure at all.
    assets = {
        "vv": {
            "href": f"s3://eodata/{SAFE_PREFIX}measurement/vv.tiff",
            # Historical STAC metadata can be inconsistent with the S3 object.
            "file:size": 370_734,
            "file:checksum": "d5011040900cb981c9511c1432111498ae0141",
        },
        "safe_manifest": {"href": f"s3://eodata/{SAFE_PREFIX}manifest.safe"},
    }

    location = resolve_s3_safe_location(_item(assets=assets))

    assert location.bucket == "eodata"
    assert location.prefix == SAFE_PREFIX
    assert location.source == "asset"


def test_safe_location_rejects_ambiguous_asset_prefixes() -> None:
    assets = {
        "one": {"href": f"s3://eodata/{SAFE_PREFIX}manifest.safe"},
        "two": {"href": "s3://eodata/Sentinel-2/OTHER.SAFE/manifest.safe"},
    }

    with pytest.raises(CdseSafeLocationError, match="multiple SAFE prefixes"):
        resolve_s3_safe_location(_item(assets=assets))


def test_s3_inventory_paginates_exact_prefix_and_preserves_object_metadata() -> None:
    fake = FakeS3Client(
        [
            {
                "Name": "eodata",
                "Prefix": SAFE_PREFIX,
                "KeyCount": 2,
                "Contents": [
                    {"Key": SAFE_PREFIX, "Size": 0},
                    {
                        "Key": f"{SAFE_PREFIX}manifest.safe",
                        "Size": 16_826,
                        "ETag": '"opaque-etag-not-a-checksum"',
                    },
                ],
                "IsTruncated": True,
                "NextContinuationToken": "opaque/page+2==",
            },
            {
                "Name": "eodata",
                "Prefix": SAFE_PREFIX,
                "KeyCount": 1,
                "Contents": [
                    {
                        "Key": f"{SAFE_PREFIX}measurement/vv.tiff",
                        "Size": 629_255_390,
                        "ChecksumAlgorithm": ["CRC64NVME"],
                    }
                ],
                "IsTruncated": False,
            },
        ]
    )

    inventory = CdseS3InventoryClient(fake).list_safe(_location())

    assert fake.calls == [
        {"Bucket": "eodata", "Prefix": SAFE_PREFIX},
        {
            "Bucket": "eodata",
            "Prefix": SAFE_PREFIX,
            "ContinuationToken": "opaque/page+2==",
        },
    ]
    assert inventory.page_count == 2
    assert [obj.relative_path for obj in inventory.objects] == [
        "manifest.safe",
        "measurement/vv.tiff",
    ]
    assert inventory.total_size_bytes == 629_272_216
    assert inventory.objects[0].etag == '"opaque-etag-not-a-checksum"'
    assert inventory.objects[1].checksum_algorithms == ("CRC64NVME",)


@pytest.mark.parametrize(
    "unsafe_key",
    [
        f"{SAFE_PREFIX}../outside.tiff",
        f"{SAFE_PREFIX}measurement\\outside.tiff",
        f"{SAFE_PREFIX}measurement//outside.tiff",
        f"{SAFE_PREFIX}measurement/./outside.tiff",
        "Sentinel-1/SAR/SIBLING.SAFE/outside.tiff",
    ],
)
def test_s3_inventory_rejects_unsafe_or_out_of_prefix_keys(unsafe_key: str) -> None:
    fake = FakeS3Client(
        [
            {
                "KeyCount": 1,
                "Contents": [{"Key": unsafe_key, "Size": 10}],
                "IsTruncated": False,
            }
        ]
    )

    with pytest.raises(UnsafeCdseKeyError):
        CdseS3InventoryClient(fake).list_safe(_location())


@pytest.mark.parametrize(
    ("pages", "message"),
    [
        (
            [{"KeyCount": 0, "Contents": [], "IsTruncated": True}],
            "NextContinuationToken",
        ),
        (
            [
                {
                    "KeyCount": 1,
                    "Contents": [{"Key": f"{SAFE_PREFIX}one", "Size": 1}],
                    "IsTruncated": True,
                    "NextContinuationToken": "repeat",
                },
                {
                    "KeyCount": 1,
                    "Contents": [{"Key": f"{SAFE_PREFIX}two", "Size": 2}],
                    "IsTruncated": True,
                    "NextContinuationToken": "repeat",
                },
            ],
            "repeated a continuation token",
        ),
        (
            [
                {
                    "KeyCount": 2,
                    "Contents": [{"Key": f"{SAFE_PREFIX}one", "Size": 1}],
                    "IsTruncated": False,
                }
            ],
            "KeyCount",
        ),
        (
            [
                {
                    "KeyCount": 1,
                    "Contents": [{"Key": f"{SAFE_PREFIX}one", "Size": 1}],
                }
            ],
            "IsTruncated",
        ),
        (
            [{"KeyCount": 0, "Contents": [], "IsTruncated": False}],
            "contained no files",
        ),
    ],
)
def test_s3_inventory_rejects_incomplete_listing_shapes(
    pages: list[dict[str, Any]],
    message: str,
) -> None:
    with pytest.raises(IncompleteCdseListingError, match=message):
        CdseS3InventoryClient(FakeS3Client(pages)).list_safe(_location())


def test_s3_inventory_rejects_duplicate_paths_across_pages() -> None:
    key = f"{SAFE_PREFIX}manifest.safe"
    pages = [
        {
            "KeyCount": 1,
            "Contents": [{"Key": key, "Size": 1}],
            "IsTruncated": True,
            "NextContinuationToken": "page-2",
        },
        {
            "KeyCount": 1,
            "Contents": [{"Key": f"{SAFE_PREFIX}MANIFEST.SAFE", "Size": 1}],
            "IsTruncated": False,
        },
    ]

    with pytest.raises(IncompleteCdseListingError, match="case-colliding"):
        CdseS3InventoryClient(FakeS3Client(pages)).list_safe(_location())


def test_s3_inventory_retries_retryable_boto_style_error() -> None:
    class SlowDownError(Exception):
        def __init__(self) -> None:
            self.response = {
                "Error": {"Code": "SlowDown"},
                "ResponseMetadata": {"HTTPStatusCode": 503},
            }

    sleeps: list[float] = []
    fake = FakeS3Client(
        [
            SlowDownError(),
            {
                "KeyCount": 1,
                "Contents": [{"Key": f"{SAFE_PREFIX}manifest.safe", "Size": 1}],
                "IsTruncated": False,
            },
        ]
    )

    inventory = CdseS3InventoryClient(
        fake,
        max_attempts=2,
        backoff_seconds=0.1,
        sleep=sleeps.append,
    ).list_safe(_location())

    assert len(inventory.objects) == 1
    assert sleeps == [0.1]

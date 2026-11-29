# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand L1B ortho media routes against a fake ortho service (no GPU)."""

from __future__ import annotations

import io
import json

import httpx
import pytest

from geonemo.knowledge.spatial_catalog.base import SpatialRecord
from geonemo.packs.sentinel import l1b_ortho
from test_api_contract import service_clients as service_clients

np = pytest.importorskip("numpy")
rasterio = pytest.importorskip("rasterio")

GRANULE = "S2B_OPER_MSI_L1B_GR_2BPS_20260922T221139_S20260922T171403_D02_N05.13"
GRID = {
    "width": 300,
    "height": 200,
    "transform": [700000.0, 10.0, 0.0, 3900000.0, 0.0, -10.0],
    "crs": "EPSG:32614",
}


class FakeService:
    """The ortho service's HTTP contract: products and in-memory rendered planes."""

    def __init__(self):
        self.requests = []
        self.status = 200
        self.down = False

    def __call__(self, method, url, *, timeout, **kwargs):
        self.requests.append((method, url, kwargs.get("json")))
        if self.down:
            raise httpx.ConnectError("refused")
        request = httpx.Request(method, url)
        path = url.split("8080", 1)[1]
        if method == "GET" and path == f"/v1/products/{GRANULE}":
            body = {"product": GRANULE, "bands": list(l1b_ortho.CLAY_BANDS), "grid": GRID}
            return httpx.Response(200, json=body, request=request)
        if method == "GET":
            return httpx.Response(404, json={"detail": "unknown"}, request=request)
        if self.status != 200:
            return httpx.Response(self.status, json={"detail": "window outside"}, request=request)
        payload = kwargs["json"]
        window = payload["window"] or {"x": 0, "y": 0, **{k: GRID[k] for k in ("width", "height")}}
        left, step, _, top, _, step_y = GRID["transform"]
        bands = payload["bands"]
        reduce = payload["reduce"]
        height, width = window["height"] // reduce, window["width"] // reduce
        planes = np.stack(
            [np.full((height, width), 1000 * (i + 1), np.float32) for i in range(len(bands))]
        )
        planes[:, 0, 0] = 0
        grid = {
            "product": payload["product"],
            "bands": bands,
            "crs": GRID["crs"],
            "transform": [
                left + window["x"] * step,
                step * reduce,
                0.0,
                top + window["y"] * step_y,
                0.0,
                step_y * reduce,
            ],
            "width": width,
            "height": height,
            "scale": 10000,
            "nodata": 0,
            "recipe": {"correction": "terrain"},
        }
        buffer = io.BytesIO()
        np.savez(buffer, planes=planes, grid=np.array(json.dumps(grid)))
        return httpx.Response(200, content=buffer.getvalue(), request=request)


@pytest.fixture
def ortho(service_clients, monkeypatch):
    http_client, _sdk, _ = service_clients
    runtime = http_client.app.state.runtime
    runtime.settings.media_gateway_enabled = True
    runtime.settings.l1b_ortho_endpoint = "http://l1b-ortho:8080"
    runtime.spatial_catalog.upsert_many(
        [
            SpatialRecord(
                source_id=GRANULE,
                collection="imagery",
                payload={"source_id": GRANULE, "l1b_granule": GRANULE},
            ),
            SpatialRecord(source_id="not-l1b", collection="imagery", payload={"source_id": "x"}),
        ]
    )
    service = FakeService()
    monkeypatch.setattr(l1b_ortho.httpx, "request", service)
    return http_client, runtime, service


def test_l1b_ortho_is_disabled_without_an_endpoint(ortho) -> None:
    http_client, runtime, service = ortho
    runtime.settings.l1b_ortho_endpoint = None
    response = http_client.get(f"/v1/media/records/imagery/{GRANULE}/l1b-ortho/grid")
    assert response.status_code == 404
    assert service.requests == []


def test_l1b_ortho_grid_describes_the_prepared_grid(ortho) -> None:
    http_client, _runtime, _service = ortho
    response = http_client.get(f"/v1/media/records/imagery/{GRANULE}/l1b-ortho/grid")
    assert response.status_code == 200
    body = response.json()
    assert body["granule"] == GRANULE and body["product"] == "l1b-ortho-surface-reflectance"
    assert (body["width"], body["height"], body["crs"]) == (300, 200, "EPSG:32614")
    assert body["bands"] == list(l1b_ortho.CLAY_BANDS)


def test_l1b_ortho_window_is_a_georeferenced_float_geotiff(ortho) -> None:
    http_client, _runtime, service = ortho
    response = http_client.get(
        f"/v1/media/records/imagery/{GRANULE}/l1b-ortho",
        params={"bands": "B08,B04", "x": 10, "y": 20, "width": 64, "height": 32},
    )
    assert response.status_code == 200, response.text
    assert response.headers["content-type"] == "image/tiff"
    assert response.headers["x-geonemo-media-product"] == "l1b-ortho-surface-reflectance"
    assert response.headers["x-geonemo-l1b-granule"] == GRANULE
    assert service.requests[-1][2] == {
        "product": GRANULE,
        "window": {"x": 10, "y": 20, "width": 64, "height": 32},
        "bands": ["B08", "B04"],
        "reduce": 1,
    }
    with rasterio.io.MemoryFile(response.content) as memory, memory.open() as output:
        assert output.crs == rasterio.crs.CRS.from_epsg(32614)
        assert output.transform.c == 700100.0 and output.transform.f == 3899800.0
        assert (output.width, output.height, output.count) == (64, 32, 2)
        assert output.descriptions == ("B08", "B04")
        assert output.nodata == 0
        values = output.read()
        assert values.dtype == np.float32
        assert values[0, 1, 1] == 1000 and values[1, 1, 1] == 2000 and values[0, 0, 0] == 0
        assert output.tags()["granule"] == GRANULE


def test_l1b_ortho_preview_is_true_colour_jpeg(ortho) -> None:
    http_client, _runtime, service = ortho
    response = http_client.get(
        f"/v1/media/records/imagery/{GRANULE}/l1b-ortho/preview", params={"max_width": 100}
    )
    assert response.status_code == 200, response.text
    assert response.headers["content-type"] == "image/jpeg"
    assert service.requests[-1][2]["bands"] == ["B04", "B03", "B02"]
    assert service.requests[-1][2]["window"] is None
    assert service.requests[-1][2]["reduce"] == 1
    from PIL import Image

    image = Image.open(io.BytesIO(response.content))
    assert image.size == (100, 67)
    too_many = http_client.get(
        f"/v1/media/records/imagery/{GRANULE}/l1b-ortho/preview",
        params={"bands": "B02,B03,B04,B08"},
    )
    assert too_many.status_code == 422


def test_l1b_ortho_reduces_on_the_service(ortho) -> None:
    http_client, _runtime, service = ortho
    base = f"/v1/media/records/imagery/{GRANULE}/l1b-ortho"
    response = http_client.get(base, params={"bands": "B04", "reduce": 4})
    assert response.status_code == 200, response.text
    assert service.requests[-1][2]["reduce"] == 4
    with rasterio.io.MemoryFile(response.content) as memory, memory.open() as output:
        assert (output.width, output.height) == (75, 50)
        assert output.transform.a == 40.0 and output.transform.e == -40.0
    # A preview asks the service for blocks about the size of the image it returns.
    preview = http_client.get(f"{base}/preview", params={"max_width": 64, "max_height": 64})
    assert preview.status_code == 200
    assert service.requests[-1][2]["reduce"] == 3
    assert http_client.get(base, params={"reduce": 65}).status_code == 422


def test_l1b_ortho_maps_request_and_service_failures(ortho) -> None:
    http_client, _runtime, service = ortho
    base = f"/v1/media/records/imagery/{GRANULE}/l1b-ortho"
    assert http_client.get(base, params={"x": 0, "y": 0}).status_code == 422
    assert http_client.get(base, params={"bands": "B01"}).status_code == 422
    assert http_client.get("/v1/media/records/imagery/not-l1b/l1b-ortho").status_code == 404
    assert http_client.get("/v1/media/records/imagery/absent/l1b-ortho").status_code == 404
    service.status = 422
    assert (
        http_client.get(base, params={"x": 0, "y": 0, "width": 16, "height": 16}).status_code == 422
    )
    service.status = 503
    busy = http_client.get(base, params={"x": 0, "y": 0, "width": 16, "height": 16})
    assert busy.status_code == 503 and busy.headers["retry-after"] == "2"
    service.status = 200
    service.down = True
    assert http_client.get(base).status_code == 503


def test_l1b_ortho_refuses_windows_beyond_the_service_gpu_budget(ortho) -> None:
    http_client, _runtime, service = ortho
    base = f"/v1/media/records/imagery/{GRANULE}/l1b-ortho"
    # Ten bands of 4096 x 4096 reduce to 40 MiB but correct 160 M values on the GPU first.
    window = {"x": 0, "y": 0, "width": 4096, "height": 4096, "reduce": 2}
    assert http_client.get(base, params=window).status_code == 413
    assert service.requests == []


def test_l1b_ortho_escapes_the_granule_in_the_service_path(ortho) -> None:
    http_client, runtime, service = ortho
    name = "../products?x#y"
    runtime.spatial_catalog.upsert_many(
        [
            SpatialRecord(
                source_id="odd",
                collection="imagery",
                payload={"source_id": "odd", "l1b_granule": name},
            )
        ]
    )
    response = http_client.get("/v1/media/records/imagery/odd/l1b-ortho/grid")
    assert response.status_code == 404
    assert service.requests[-1][1].endswith("/v1/products/..%2Fproducts%3Fx%23y")

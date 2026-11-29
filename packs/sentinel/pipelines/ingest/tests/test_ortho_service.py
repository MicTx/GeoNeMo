# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The L1B ortho service's windows and HTTP contract, without a GPU."""

from __future__ import annotations

import io
import json

import numpy as np
import pytest

from cugeo.pipeline.ortho_service import (
    RendererBusy,
    RenderError,
    UnknownProduct,
    create_app,
    encode,
    reduce_planes,
    reduced_destination,
    window_destination,
)

DESTINATION = {
    "width": 300,
    "height": 200,
    "transform": [700000.0, 10.0, 0.0, 3900000.0, 0.0, -10.0],
    "crs": "EPSG:32614",
}


def test_window_destination_selects_a_sub_grid():
    assert window_destination(DESTINATION, None) == DESTINATION
    window = window_destination(DESTINATION, {"x": 10, "y": 20, "width": 64, "height": 32})
    assert window == {
        "width": 64,
        "height": 32,
        "transform": [700100.0, 10.0, 0.0, 3899800.0, 0.0, -10.0],
        "crs": "EPSG:32614",
    }


@pytest.mark.parametrize(
    "window",
    [
        {"x": 0, "y": 0, "width": 8, "height": 64},
        {"x": 290, "y": 0, "width": 16, "height": 16},
        {"x": 0, "y": 190, "width": 16, "height": 16},
        {"x": -1, "y": 0, "width": 16, "height": 16},
        {"x": 0, "y": 0, "width": 16},
    ],
)
def test_window_destination_rejects_windows_outside_the_grid(window):
    with pytest.raises(RenderError):
        window_destination(DESTINATION, window)


class FakeRenderer:
    plans = {"G": {}}

    def __init__(self):
        self.calls = []

    def products(self):
        return [{"product": "G", "bands": ["B02"], "grid": DESTINATION}]

    def render(self, product, window, bands, reduce=1):
        self.calls.append((product, window, bands, reduce))
        if product == "busy":
            raise RendererBusy("4 renders are already queued")
        if product != "G":
            raise UnknownProduct(product)
        if bands == ["B01"]:
            raise RenderError("bands must be Clay bands")
        destination = window_destination(DESTINATION, window)
        values = np.ones((len(bands or ["B02"]), destination["height"], destination["width"]), np.float32)
        return values, {**destination, "bands": bands, "product": product}


def test_app_serves_products_and_in_memory_planes():
    from fastapi.testclient import TestClient

    renderer = FakeRenderer()
    client = TestClient(create_app(renderer))
    assert client.get("/health").json() == {"status": "ok", "products": 1}
    assert client.get("/v1/products/G").json()["grid"] == DESTINATION
    assert client.get("/v1/products/H").status_code == 404
    response = client.post(
        "/v1/render",
        json={"product": "G", "window": {"x": 0, "y": 0, "width": 16, "height": 16}, "bands": ["B04"]},
    )
    assert response.status_code == 200
    with np.load(io.BytesIO(response.content), allow_pickle=False) as payload:
        assert payload["planes"].shape == (1, 16, 16)
        assert json.loads(str(payload["grid"]))["bands"] == ["B04"]
    assert client.post("/v1/render", json={"product": "H"}).status_code == 404
    assert client.post("/v1/render", json={"product": "G", "bands": ["B01"]}).status_code == 422
    small = {"product": "G", "window": {"x": 0, "y": 0, "width": 8, "height": 8}}
    assert client.post("/v1/render", json=small).status_code == 422
    assert client.post("/v1/render", json={"product": "G", "reduce": 4}).status_code == 200
    assert renderer.calls[-1] == ("G", None, None, 4)
    assert client.post("/v1/render", json={"product": "G", "reduce": 65}).status_code == 422
    busy = client.post("/v1/render", json={"product": "busy"})
    assert busy.status_code == 503 and busy.headers["retry-after"] == "2"


def test_app_reports_internal_key_errors_as_failures_not_unknown_granules():
    from fastapi.testclient import TestClient

    class Broken(FakeRenderer):
        def render(self, product, window, bands, reduce=1):
            raise KeyError("recipe")

    client = TestClient(create_app(Broken()), raise_server_exceptions=False)
    assert client.post("/v1/render", json={"product": "G"}).status_code == 500


def test_renderer_refuses_renders_beyond_the_queue_limit():
    import threading

    from cugeo.pipeline import ortho_service

    release = threading.Event()
    started = threading.Semaphore(0)
    renderer = ortho_service.OrthoRenderer.__new__(ortho_service.OrthoRenderer)
    renderer._gpu = ortho_service.ThreadPoolExecutor(max_workers=1)
    renderer._queued = threading.BoundedSemaphore(ortho_service.MAX_QUEUED)

    def slow(*_):
        started.release()
        release.wait(5)
        return "done"

    renderer._render = slow
    waiting = [
        threading.Thread(target=renderer.render, args=("G", None, None)) for _ in range(ortho_service.MAX_QUEUED)
    ]
    for thread in waiting:
        thread.start()
    started.acquire(timeout=5)
    try:
        for _ in range(50):
            if renderer._queued._value == 0:
                break
            threading.Event().wait(0.01)
        with pytest.raises(RendererBusy):
            renderer.render("G", None, None)
    finally:
        release.set()
        for thread in waiting:
            thread.join(5)
        renderer._gpu.shutdown()
    assert renderer._queued._value == ortho_service.MAX_QUEUED


def test_reduce_averages_valid_pixels_per_block():
    planes = np.array([[[1, 3, 0, 0, 7], [5, 7, 0, 0, 7], [9, 9, 9, 9, 7]]], np.float32)
    reduced = reduce_planes(np, planes, 2)
    assert reduced.dtype == np.float32
    assert reduced.tolist() == [[[4.0, 0.0]]]
    assert reduce_planes(np, planes, 1) is planes
    with pytest.raises(RenderError):
        reduce_planes(np, planes, 4)
    assert reduced_destination(DESTINATION, 4) == {
        "width": 75,
        "height": 50,
        "transform": [700000.0, 40.0, 0.0, 3900000.0, 0.0, -40.0],
        "crs": "EPSG:32614",
    }


def test_encode_round_trips():
    values = np.arange(6, dtype=np.float32).reshape(1, 2, 3)
    with np.load(io.BytesIO(encode(values, {"bands": ["B02"]})), allow_pickle=False) as payload:
        assert (payload["planes"] == values).all()
        assert json.loads(str(payload["grid"])) == {"bands": ["B02"]}

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand orthorectified L1B surface reflectance over HTTP; nothing is stored.

One process owns one GPU, one CUDA stream and the workload's Sen2Cor tables. It
serves the granules of one L1B index (``--l1b-manifest``) whose band inputs name
already-extracted granule directories. A request names a granule, a window of its
prepared 10 m destination grid, a subset of the ten Clay bands and an optional
block-average factor (``reduce``) for coarser outputs such as previews. The service runs
the same calibration, orthorectification and atmospheric correction as batch
ingestion (``sentinel_l1b.correct_bands``) on that window and returns the planes in
memory. Requests run one at a time on one dedicated GPU thread.

The response is an uncompressed NumPy ``.npz``: ``planes`` (bands, height, width)
float32 surface reflectance * 10000, zero for missing contributors, and ``grid``, a
JSON string with the bands, CRS, GDAL transform and recipe. Encoding to GeoTIFF or
JPEG belongs to the caller, which keeps GDAL out of this runtime.
"""

from __future__ import annotations

import io
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field

from cugeo.pipeline.safe import SafeProductError
from cugeo.pipeline.sentinel_l1b import _input_identities, _runtime, correct_bands, load_plan
from cugeo.pipeline.sentinel_l2a import CLAY_BANDS

MIN_WINDOW = 16
MAX_WINDOW = 4096
MAX_VALUES = 64 * 1024 * 1024  # returned bands * pixels, 256 MiB of float32
MAX_DEVICE_VALUES = 128 * 1024 * 1024  # corrected on the GPU before reduce, 512 MiB
MAX_REDUCE = 64
# Renders waiting for or running on the GPU thread. More are refused (503), so a burst of
# previews cannot leave renders queued after their callers have timed out.
MAX_QUEUED = 4


class RenderError(ValueError):
    """A request outside the served granules, grid or bands."""


class UnknownProduct(LookupError):
    """The index serves no granule of that name."""


class RendererBusy(RuntimeError):
    """MAX_QUEUED renders are already waiting for the GPU thread."""


def reduce_planes(xp, planes, factor: int):
    """Average ``factor`` x ``factor`` blocks of valid (nonzero) pixels; zero if none.

    Edge rows and columns that do not fill a block are dropped. ``xp`` is NumPy or CuPy.
    """
    if factor == 1:
        return planes
    bands, height, width = planes.shape
    rows, cols = height // factor, width // factor
    if rows < 1 or cols < 1:
        raise RenderError("reduce is larger than the window")
    blocks = planes[:, : rows * factor, : cols * factor].reshape(bands, rows, factor, cols, factor)
    valid = blocks > 0
    count = valid.sum(axis=(2, 4))
    total = xp.where(valid, blocks, 0).sum(axis=(2, 4))
    return xp.where(count > 0, total / xp.maximum(count, 1), 0).astype(xp.float32)


def reduced_destination(destination: dict, factor: int) -> dict:
    left, step_x, _, top, _, step_y = destination["transform"]
    return {
        "width": destination["width"] // factor,
        "height": destination["height"] // factor,
        "transform": [left, step_x * factor, 0.0, top, 0.0, step_y * factor],
        "crs": destination["crs"],
    }


def window_destination(destination: dict, window: dict | None) -> dict:
    """The sub-grid of ``destination`` that ``window`` selects, in its pixels."""
    if window is None:
        return dict(destination)
    try:
        x, y, width, height = (int(window[k]) for k in ("x", "y", "width", "height"))
    except (KeyError, TypeError, ValueError) as exc:
        raise RenderError("window needs integer x, y, width and height") from exc
    if not (MIN_WINDOW <= width <= MAX_WINDOW and MIN_WINDOW <= height <= MAX_WINDOW):
        raise RenderError(f"window sides must be {MIN_WINDOW} to {MAX_WINDOW} pixels")
    if x < 0 or y < 0 or x + width > destination["width"] or y + height > destination["height"]:
        raise RenderError("window must lie inside the granule's grid")
    left, step_x, _, top, _, step_y = destination["transform"]
    return {
        "width": width,
        "height": height,
        "transform": [left + x * step_x, step_x, 0.0, top + y * step_y, 0.0, step_y],
        "crs": destination["crs"],
    }


class OrthoRenderer:
    """Validate the whole index once, then correct requested windows on demand.

    cuGeo's prepared Sen2Cor tables belong to the thread that opened them, so one
    dedicated thread opens the GPU owners, runs every render and closes them. Requests
    from other threads queue for it, one at a time on one dedicated GPU thread.
    """

    def __init__(self, manifest):
        self._gpu = ThreadPoolExecutor(max_workers=1, thread_name_prefix="l1b-ortho-gpu")
        self._queued = threading.BoundedSemaphore(MAX_QUEUED)
        try:
            self._gpu.submit(self._open, manifest).result()
        except BaseException:
            self._gpu.shutdown()
            raise

    def _open(self, manifest):
        import cupy as cp

        self.manifest = Path(manifest).expanduser().resolve()
        index = json.loads(self.manifest.read_text())
        startup = {}
        self.plans, self.granules = {}, {}
        for product, inputs in index["products"].items():
            first = json.loads((self.manifest.parent / inputs[0]).read_text())
            granule = Path(first["paths"]["granule"])
            if granule.name != product or not granule.is_dir():
                raise SafeProductError(f"{product}: band inputs must name its extracted granule")
            self.plans[product] = load_plan(self.manifest, granule, startup=startup)
            self.granules[product] = granule
        if not self.plans:
            raise SafeProductError("the L1B index serves no granules")
        first = next(iter(self.plans.values()))
        self.runtime = _runtime(first)
        self._owners = ExitStack()
        stream = self._owners.enter_context(cp.cuda.Stream(non_blocking=True))
        tables = self._owners.enter_context(self.runtime.PreparedSen2CorTables(stream=stream))
        configurations = [c for plan in self.plans.values() for c in plan["configs"].values()]
        lut_resources = self.runtime.LutResources(tables)
        lut_resources.register(configurations)
        input_resources = _input_identities(self.runtime, configurations)
        self.shared = dict(stream=stream, lut_resources=lut_resources, input_resources=input_resources)

    def close(self):
        try:
            self._gpu.submit(self._owners.close).result()
        finally:
            self._gpu.shutdown()

    def products(self) -> list[dict]:
        return [
            {"product": product, "bands": list(CLAY_BANDS), "grid": plan["destination"]}
            for product, plan in sorted(self.plans.items())
        ]

    def render(self, product: str, window: dict | None, bands, reduce: int = 1):
        """Correct ``bands`` on the window, averaged over ``reduce``-pixel blocks."""
        if not self._queued.acquire(blocking=False):
            raise RendererBusy(f"{MAX_QUEUED} renders are already queued")
        try:
            return self._gpu.submit(self._render, product, window, bands, reduce).result()
        finally:
            self._queued.release()

    def _render(self, product, window, bands, reduce=1) -> tuple[np.ndarray, dict]:
        import cupy as cp

        plan = self.plans.get(product)
        if plan is None:
            raise UnknownProduct(product)
        bands = tuple(bands or CLAY_BANDS)
        if not bands or len(set(bands)) != len(bands) or not set(bands) <= set(CLAY_BANDS):
            raise RenderError(f"bands must be distinct names from {', '.join(CLAY_BANDS)}")
        if not 1 <= reduce <= MAX_REDUCE:
            raise RenderError(f"reduce must be 1 to {MAX_REDUCE}")
        destination = window_destination(plan["destination"], window)
        pixels = destination["width"] * destination["height"]
        reduced = (destination["width"] // reduce) * (destination["height"] // reduce)
        if len(bands) * pixels > MAX_DEVICE_VALUES or len(bands) * reduced > MAX_VALUES:
            raise RenderError("window and bands exceed the render budget")
        with ExitStack() as resources:
            stream = self.shared["stream"]
            resources.enter_context(stream)
            planes, _ = correct_bands(
                plan,
                self.runtime,
                self.shared,
                self.granules[product],
                bands,
                resources,
                destination=None if window is None else destination,
            )
            values = reduce_planes(cp, cp.stack(planes), reduce).get()
            stream.synchronize()
        grid_destination = reduced_destination(destination, reduce)
        grid = {
            "product": product,
            "bands": list(bands),
            "crs": grid_destination["crs"],
            "transform": grid_destination["transform"],
            "width": grid_destination["width"],
            "height": grid_destination["height"],
            "reduce": reduce,
            "scale": 10000,
            "nodata": 0,
            "quantity": "surface_reflectance",
            "recipe": plan["recipe"],
        }
        return values.astype(np.float32, copy=False), grid


def encode(values: np.ndarray, grid: dict) -> bytes:
    buffer = io.BytesIO()
    np.savez(buffer, planes=values, grid=np.array(json.dumps(grid, sort_keys=True)))
    return buffer.getvalue()


class Window(BaseModel):
    x: int = Field(ge=0)
    y: int = Field(ge=0)
    width: int = Field(ge=MIN_WINDOW, le=MAX_WINDOW)
    height: int = Field(ge=MIN_WINDOW, le=MAX_WINDOW)


class RenderRequest(BaseModel):
    product: str = Field(min_length=1, max_length=256)
    window: Window | None = None
    bands: list[str] | None = Field(default=None, max_length=len(CLAY_BANDS))
    reduce: int = Field(default=1, ge=1, le=MAX_REDUCE)


def create_app(renderer: OrthoRenderer):
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import Response

    app = FastAPI(title="L1B ortho", docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/health")
    def health():
        return {"status": "ok", "products": len(renderer.plans)}

    @app.get("/v1/products")
    def products():
        return {"items": renderer.products()}

    @app.get("/v1/products/{product}")
    def product(product: str):
        found = [item for item in renderer.products() if item["product"] == product]
        if not found:
            raise HTTPException(404, "unknown L1B granule")
        return found[0]

    # A plain def runs in the thread pool; the renderer serializes GPU work itself.
    @app.post("/v1/render")
    def render(request: RenderRequest):
        try:
            values, grid = renderer.render(
                request.product,
                None if request.window is None else request.window.model_dump(),
                request.bands,
                request.reduce,
            )
        except UnknownProduct:
            raise HTTPException(404, "unknown L1B granule") from None
        except RenderError as exc:
            raise HTTPException(422, str(exc)) from None
        except RendererBusy as exc:
            raise HTTPException(503, str(exc), headers={"Retry-After": "2"}) from None
        return Response(encode(values, grid), media_type="application/octet-stream")

    return app


def serve(manifest, host: str, port: int) -> None:
    import uvicorn

    renderer = OrthoRenderer(manifest)
    try:
        uvicorn.run(create_app(renderer), host=host, port=port, log_level="info")
    finally:
        renderer.close()

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline orchestration checks; these do not qualify native sensor geometry."""

import copy
import importlib.util
import json
import os
import subprocess
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from cugeo.pipeline import sentinel_l1b as l1b
from cugeo.pipeline.l1b import L1bGeometryError
from cugeo.pipeline.safe import SafeProductError
from cugeo.pipeline.sentinel_l2a import CLAY_BANDS
from cugeo.pipeline.sentinel_pipeline import discover_sentinel_products

NAME = "S2B_OPER_MSI_L1B_GR_2BPS_20260927T212910_S20260927T180256_D07_N05.13"


@pytest.mark.parametrize("fail", [False, True])
def test_worker_file_list_shares_and_closes_l1b_resources(fail):
    from cugeo.pipeline.sentinel_pipeline import SentinelCudaIoActor

    actor = object.__new__(SentinelCudaIoActor)
    seen, closed = [], []

    def read(path, **kwargs):
        owners, shared = actor._l1b_workload
        if not shared:
            shared["owner"] = object()
            owners.callback(closed.append, shared["owner"])
        seen.append(shared["owner"])
        if fail and path == "second":
            raise RuntimeError("read failed")
        return path

    actor.read = read
    if fail:
        with pytest.raises(RuntimeError, match="read failed"):
            actor.read_files(["first", "second"])
    else:
        assert actor.read_files(["first", "second"]) == ["first", "second"]
    assert seen[0] is seen[1]
    assert closed == [seen[0]]
    assert actor._l1b_workload is None


def test_native_runtime_coexists_with_projection_reference_at_shutdown(tmp_path):
    """On demand: separate PROJ providers must survive complete process teardown."""
    manifest = os.environ.get("CUGEO_PIPELINE_L1B_MANIFEST")
    source = os.environ.get("CUGEO_PIPELINE_L1B_PRODUCT")
    if not manifest or not source:
        pytest.skip("L1B runtime shutdown check requires an external manifest and product")
    if importlib.util.find_spec("pyproj") is None:
        pytest.skip("L1B runtime shutdown check requires the independent pyproj reference")
    script = """
import math
import resource
import sys
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
from cugeo.pipeline.sentinel_l1b import _runtime, load_plan
runtime = _runtime(load_plan(sys.argv[1], sys.argv[2]))
from pyproj import Transformer
lon, lat = Transformer.from_crs(32619, 4326, always_xy=True).transform(300000, 4700000)
assert math.isclose(lon, -71.43118235153068, abs_tol=1e-10)
assert math.isclose(lat, 42.42654177214367, abs_tol=1e-10)
"""
    result = subprocess.run(
        [sys.executable, "-c", script, manifest, source],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, (result.returncode, result.stdout, result.stderr)


@pytest.fixture
def plan_files(tmp_path, monkeypatch):
    monkeypatch.setattr(l1b.subprocess, "check_output", lambda *a, **kw: "a" * 40)
    monkeypatch.setattr(l1b.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=0))
    resource = tmp_path / "resource"
    resource.write_bytes(b"resource")
    source = tmp_path / NAME
    source.mkdir()
    (source / "MTD_L1B_GR.xml").write_text(
        f"<root><GRANULE_ID>{NAME}</GRANULE_ID><SENSING_TIME>2026-09-27T18:02:56Z</SENSING_TIME></root>"
    )
    configs = []
    for band in CLAY_BANDS:
        config = dict(
            calibration=dict(band=band),
            spacecraft="S2B",
            l1c=str(resource),
            visibility_km=40,
            paths=dict(
                granule=str(source),
                source=str(source / f"{band}.jp2"),
                quality=str(source / f"{band}-quality.jp2"),
                datastrip=str(resource),
                gipp=str(resource),
                dem=str(resource),
                geoid=str(resource),
                lut=str(resource),
            ),
            hashes=dict.fromkeys(("source", "quality", "datastrip", "geoid", "lut"), l1b._hash(resource)),
            geometry=dict(resource_sha256={str(resource): l1b._hash(resource)}),
            destination=dict(width=256, height=256, transform=[500000, 10, 0, 4400000, 0, -10], crs="EPSG:32613"),
        )
        path = tmp_path / f"{band}.json"
        path.write_text(json.dumps(config))
        configs.append(path.name)
    index = dict(
        version=1,
        cugeo_checkout=".",
        correction="terrain",
        ordering="source-first",
        libraries=dict.fromkeys(
            ("session", "inverse", "helper", "physical_model", "physical_terrain", "projection", "nvjpeg2k"),
            resource.name,
        ),
        products={NAME: configs},
    )
    manifest = tmp_path / "l1b.json"
    manifest.write_text(json.dumps(index))
    return manifest, source


def test_requires_explicit_resources(tmp_path):
    with pytest.raises(L1bGeometryError, match="manifest"):
        l1b.load_plan(None, tmp_path)


def test_plan_has_exact_ten_bands_and_distinct_recipe(plan_files):
    manifest, source = plan_files
    plan = l1b.load_plan(manifest, source)
    assert set(plan["configs"]) == set(CLAY_BANDS)
    assert plan["recipe"]["ordering"] == "source-first"
    assert plan["recipe"]["cugeo_revision"] == "a" * 40
    assert "inputs" not in plan["recipe"]  # acquisitions may append to a common recipe
    assert "/" not in plan["input_digest"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("visibility_km", float("nan")),
        ("destination", dict(width=256, height=256, transform=[0, 20, 0, 0, 0, -20], crs="EPSG:32613")),
        ("spacecraft", "S2C"),
    ],
)
def test_inconsistent_or_invalid_band_policy_fails(plan_files, field, value):
    manifest, source = plan_files
    path = manifest.parent / "B03.json"
    config = json.loads(path.read_text())
    config[field] = value
    path.write_text(json.dumps(config))
    with pytest.raises(SafeProductError):
        l1b.load_plan(manifest, source)


def test_build_revision_must_match_the_floating_checkout(plan_files):
    manifest, source = plan_files
    index = json.loads(manifest.read_text())
    checkout = manifest.parent / "cugeo"
    checkout.mkdir()
    index["cugeo_checkout"] = checkout.name
    manifest.write_text(json.dumps(index))
    revision_file = manifest.parent / "cugeo-revision"
    revision_file.write_text("b" * 40)
    with pytest.raises(SafeProductError, match="matching its worker build"):
        l1b.load_plan(manifest, source)


def test_changed_geometry_resource_fails(plan_files):
    manifest, source = plan_files
    (manifest.parent / "resource").write_bytes(b"changed")
    with pytest.raises(SafeProductError, match="resource changed"):
        l1b.load_plan(manifest, source)


def test_shared_resources_are_hashed_once_per_validation_without_stale_reuse(plan_files, monkeypatch):
    manifest, source = plan_files
    original = l1b._hash
    reads = []

    def tracked(path):
        reads.append(path)
        return original(path)

    monkeypatch.setattr(l1b, "_hash", tracked)
    l1b.load_plan(manifest, source)
    assert reads == [manifest.parent / "resource"]
    (manifest.parent / "resource").write_bytes(b"changed")
    with pytest.raises(SafeProductError, match="resource changed"):
        l1b.load_plan(manifest, source)
    assert len(reads) == 2


def test_startup_resource_set_retains_identity_until_next_workload(plan_files):
    manifest, source = plan_files
    startup = {}
    first = l1b.load_plan(manifest, source, startup=startup)
    (manifest.parent / "resource").write_bytes(b"replacement")
    second = l1b.load_plan(manifest, source, startup=startup)
    assert second["recipe"] == first["recipe"]
    with pytest.raises(SafeProductError, match="resource changed"):
        l1b.load_plan(manifest, source, startup={})


def test_missing_band_fails(plan_files):
    manifest, source = plan_files
    index = json.loads(manifest.read_text())
    index["products"][NAME].pop()
    manifest.write_text(json.dumps(index))
    with pytest.raises(SafeProductError, match="ten Clay bands"):
        l1b.load_plan(manifest, source)


def test_discovery_includes_archives_and_extracted_granules_only_when_enabled(tmp_path):
    archive = tmp_path / "uuid" / f"{NAME}.tar"
    archive.parent.mkdir()
    archive.touch()
    assert discover_sentinel_products(tmp_path, allow_l1b=True) == [archive]
    with pytest.raises(ValueError):
        discover_sentinel_products(tmp_path)
    archive.unlink()
    granule = tmp_path / NAME
    granule.mkdir()
    (granule / "MTD_L1B_GR.xml").touch()
    assert discover_sentinel_products(tmp_path, allow_l1b=True) == [granule]


class DeviceArray(np.ndarray):
    def get(self):
        return np.asarray(self)


def device(value):
    return np.asarray(value).view(DeviceArray)


@pytest.fixture
def fake_device():
    return SimpleNamespace(
        float32=np.float32,
        isfinite=np.isfinite,
        maximum=np.maximum,
        where=lambda *a: device(np.where(*a)),
        stack=lambda *a, **kw: device(np.stack(*a, **kw)),
        logical_or=np.logical_or,
        lib=SimpleNamespace(
            stride_tricks=SimpleNamespace(as_strided=lambda *a, **kw: device(np.lib.stride_tricks.as_strided(*a, **kw)))
        ),
    )


@pytest.mark.parametrize("stride", [64, 96, 128])
@pytest.mark.parametrize("threshold", [0, 0.1, 1])
def test_chip_validity_matches_per_window_oracle_with_one_download(fake_device, monkeypatch, stride, threshold):
    from cugeo.pipeline.sentinel_pipeline import chip_origins

    planes = [device(np.ones((275, 301), np.float32)) for _ in CLAY_BANDS]
    planes[0][:128, :128] = 0
    planes[4][135:210, 100:220] = 0
    planes[9][::37, ::5] = 0
    origins = chip_origins(275, 301, 128, stride)
    expected = [
        (r, c)
        for r, c in origins
        if np.any(np.stack([p[r : r + 128, c : c + 128] for p in planes]) == 0, axis=0).mean() <= threshold
    ]
    downloads = []

    def get(value):
        downloads.append(value.shape)
        return np.asarray(value)

    monkeypatch.setattr(DeviceArray, "get", get)
    assert l1b._valid_chip_origins(fake_device, planes, origins, 128, stride, threshold) == expected
    assert downloads == [((275 - 128) // stride + 1, (301 - 128) // stride + 1)]
    assert l1b._valid_chip_origins(fake_device, planes, [], 128, stride, threshold) == []
    assert len(downloads) == 1


@pytest.mark.parametrize("fail", [False, True])
@pytest.mark.parametrize("file_list", [False, True])
def test_resident_ten_band_chips_limits_nodata_and_product_rollback(
    plan_files, monkeypatch, fake_device, fail, file_list
):
    manifest, source = plan_files

    class Stream:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def synchronize(self):
            pass

    stream = Stream()
    cp = fake_device
    cp.cuda = SimpleNamespace(Stream=lambda **kw: nullcontext(stream), Device=lambda: SimpleNamespace(id=0))
    monkeypatch.setitem(__import__("sys").modules, "cupy", cp)
    calls = []

    def run(config, *, grid_step, **kwargs):
        assert grid_step == 64
        band = config["calibration"]["band"]
        calls.append((band, kwargs))
        plane = device(np.full((256, 256), (CLAY_BANDS.index(band) + 1) / 100, np.float32))
        plane[:128, :128] = np.nan  # first chip has no valid contributors
        plane[128:, :128] = -0.01  # negative reflectance follows Clay's positive COG floor
        return {"bilinear": {"surface": plane}}, None, {}

    monkeypatch.setattr(
        l1b,
        "_runtime",
        lambda p: SimpleNamespace(
            NativeGeometry=lambda *a, **kw: nullcontext(object()),
            GranuleSession=lambda *a, **kw: nullcontext(object()),
            PreparedSen2CorTables=lambda **kw: nullcontext(object()),
            LutResources=lambda tables: SimpleNamespace(register=lambda configs: None),
            checked_inputs=lambda config, identities=None: identities if identities is not None else object(),
            OutputDemand=lambda *args: args,
        ),
    )
    monkeypatch.setitem(sys.modules, "file_runner", SimpleNamespace(run_file=run))
    coordinate_calls = []

    def locations(t, crs, origins, size):
        coordinate_calls.append(list(origins))
        return (
            None,
            None,
            np.full((len(origins), 5), -105.0),
            np.full((len(origins), 5), 40.0),
        )

    monkeypatch.setattr("cugeo.pipeline.geo.window_locations", locations)
    committed, pending = [], []

    class Transaction:
        def __enter__(self):
            return self

        def __exit__(self, kind, value, tb):
            if kind is None:
                committed.extend(pending)
            pending.clear()

    batches = []

    def embed(chips, times, latlons, gsds, centers, **kwargs):
        batches.append((copy.deepcopy(chips), copy.deepcopy(centers), kwargs))
        pending.extend(centers)
        if fail and len(batches) == 2:
            raise RuntimeError("encoder failed")
        assert all(c.shape == (128, 128, 10) for c in chips)
        assert gsds == [10.0] * len(chips)
        return dict(embeddings=len(chips), cuvs_rows=len(chips), embedding_nbytes=len(chips) * 4096)

    actor = SimpleNamespace(
        chip_size=128,
        chip_stride=128,
        reference_manifest=None,
        l1b_manifest=manifest,
        clay_batch_size=2,
        max_nodata_fraction=0.1,
        chip_limit=None if fail else 2,
        raster_backend="cugeo_raster",
        _vector_store=lambda: SimpleNamespace(product_transaction=Transaction),
        _embed_batch=embed,
    )

    def read():
        if file_list:
            from cugeo.pipeline.sentinel_pipeline import SentinelCudaIoActor

            actor.read = lambda path, **kwargs: l1b.read_l1b(actor, path)
            return SentinelCudaIoActor.read_files(actor, [source])[0]
        return l1b.read_l1b(actor, source)

    if fail:
        with pytest.raises(RuntimeError, match="encoder failed"):
            read()
        assert committed == []
        assert len(batches) == 2
        return
    result = read()
    assert [b for b, _ in calls] == list(CLAY_BANDS)
    assert all(kw["ordering"] == "source-first" for _, kw in calls)
    assert len({id(kw["granule_session"]) for _, kw in calls}) == 1
    assert len({id(kw["lut_resources"]) for _, kw in calls}) == 1
    assert all(kw["output_demand"] == (("bilinear",), ("surface",), False) for _, kw in calls)
    assert result["chips"] == result["embeddings"] == result["cuvs_rows"] == 2
    assert [c[:2] for c in committed] == [(0, 128), (128, 0)]
    np.testing.assert_allclose(batches[0][0][0][0, 0], np.arange(1, 11) * 100, atol=0.001)
    assert len(batches) == 1 and len(batches[0][0]) == 2
    assert coordinate_calls == [[(0, 128), (128, 0)]]
    np.testing.assert_array_equal(batches[0][0][1], np.ones((128, 128, 10)))
    assert batches[0][2]["source_metadata"]["sensor"] == "sentinel-2-l1b-surface"
    assert batches[0][2]["metadata_path"] == source


def test_l1b_vectors_carry_a_separate_store_contract(tmp_path):
    torch = pytest.importorskip("torch")
    from cugeo.pipeline.sentinel_pipeline import SentinelCudaIoActor

    class Encoder:
        precision = "fp32"
        impl = "pytorch"

        def prepare_cuda_batch(self, *args, **kwargs):
            return {}

        def encode_cuda_batch(self, cube):
            return torch.ones((1, 1024))

    class Store:
        def append_vectors(self, vectors, rows):
            self.rows = rows
            return {"written": len(rows)}

    store = Store()
    actor = SentinelCudaIoActor(chip_size=128, encoder=Encoder(), store=store)
    product = l1b._Product(NAME, NAME, "stable-granule-id")
    recipe = dict(cugeo_revision="a" * 40, correction="terrain", ordering="source-first")
    actor._embed_batch(
        [object()],
        [(0, 1, 0, 1)],
        [(0, 1, 0, 1)],
        [10.0],
        [(0, 128, 40.0, -105.0)],
        metadata_path=tmp_path / f"{NAME}.tar",
        sensing_time="2026-09-27T18:02:56Z",
        page_start=0,
        product=product,
        source_metadata=dict(sensor="sentinel-2-l1b-surface", preprocessing=l1b.PREPROCESSING, l1b_recipe=recipe),
    )
    row = store.rows[0]
    contract = json.loads(row["embedding_contract"])
    assert contract["sensor"] == "sentinel-2-l1b-surface"
    assert contract["l1b_recipe"] == recipe
    assert contract["chip_size"] == 128
    assert row["chip_id"] == "stable-granule-id:r0_c128_s128"
    assert json.loads(row["metadata_json"])["product_uri"] == NAME

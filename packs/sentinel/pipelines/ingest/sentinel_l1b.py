# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compose cuGeo's source-only L1B experiment with resident Clay batches.

Resource choices are explicit; this module supplies neither sensor geometry nor
an atmospheric model. No operational ESA L2A equivalence is implied.
"""

from __future__ import annotations

import copy
import ctypes
import hashlib
import importlib
import json
import os
import re
import subprocess
import sys
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from affine import Affine

from cugeo.pipeline.l1b import L1bGeometryError, L1bGranule, is_l1b_granule_dir, is_l1b_granule_tar, is_l1b_metadata
from cugeo.pipeline.safe import SafeProductError, product_discriminator, sensing_timestamp
from cugeo.pipeline.sentinel_l2a import CLAY_BANDS

PREPROCESSING = "clay-v1.5-l1b-cugeo-surface-10m-v1"
_LIBRARY_ENV = {
    "session": "CUGEO_RASTER_LIBRARY",
    "physical_model": "CUGEO_PHYSICAL_MODEL_LIBRARY",
    "physical_terrain": "CUGEO_PHYSICAL_TERRAIN_LIBRARY",
    "projection": "CUGEO_PROJ_LIBRARY",
}


def _hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json(path):
    try:
        return json.loads(Path(path).read_text())
    except (ValueError, OSError) as exc:
        raise SafeProductError(f"Cannot read L1B configuration {path}: {exc}") from exc


def load_plan(manifest, source, *, startup=None):
    """Validate explicit resources before opening a store or decoding imagery.

    Paths in the index are relative to it. Band inputs use the absolute paths
    emitted by upstream prepare.py. Source/quality/granule paths alone are
    rebound to the isolated extraction at execution time.
    """
    if manifest is None:
        raise L1bGeometryError("L1B requires --l1b-manifest with cugeo geometry and atmosphere resources")
    manifest = Path(manifest).expanduser().resolve()
    startup = {} if startup is None else startup
    if "index" not in startup:
        startup.update(manifest=manifest, index=_json(manifest))
    if startup["manifest"] != manifest:
        raise SafeProductError("A startup resource set requires one L1B manifest")
    index = startup["index"]
    source = Path(source)
    key = source.parent.name if is_l1b_metadata(source) else source.stem if source.is_file() else source.name

    def resolve(value):
        return (manifest.parent / value).resolve()

    verified_hashes = startup.setdefault("hashes", {})

    def resource_hash(path):
        path = Path(path).resolve()
        if path not in verified_hashes:
            verified_hashes[path] = _hash(path)
        return verified_hashes[path]

    try:
        if index["version"] != 1:
            raise ValueError("Expected L1B manifest version 1")
        checkout = resolve(index["cugeo_checkout"])
        revision = startup.get("revision")
        built_revision = checkout.parent / "cugeo-revision"
        if revision is None:
            revision = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
        if "revision" not in startup and (
            not re.fullmatch(r"[0-9a-f]{40}", revision)
            or (built_revision.exists() and built_revision.read_text().strip() != revision)
            or subprocess.run(
                ["git", "-C", str(checkout), "diff", "--quiet", "HEAD", "--", "cugeo-raster", "cugeo-proj"],
                check=False,
            ).returncode
        ):
            raise ValueError("L1B requires an unmodified cuGeo checkout matching its worker build")
        startup["revision"] = revision
        libraries = {
            k: resolve(index["libraries"][k])
            for k in ("session", "inverse", "helper", "physical_model", "physical_terrain", "projection", "nvjpeg2k")
        }
        library_hashes = {k: resource_hash(v) for k, v in libraries.items()}
        configs = [_json(resolve(p)) for p in index["products"][key]]
        by_band = {c["calibration"]["band"]: c for c in configs}
        if len(configs) != 10 or set(by_band) != set(CLAY_BANDS):
            raise ValueError("L1B requires exactly the ten Clay bands, including B04/B8A/B12")
        first = configs[0]
        destination = first["destination"]
        transform = destination["transform"]
        if (
            len(transform) != 6
            or not np.isfinite(transform).all()
            or (transform[1], transform[2], transform[4], transform[5]) != (10, 0, 0, -10)
            or min(destination["width"], destination["height"]) < 128
            or not str(destination["crs"]).startswith(("EPSG:326", "EPSG:327"))
        ):
            raise ValueError("L1B destination must be a north-up 10m WGS84 UTM grid containing 128px chips")
        correction = index["correction"]
        ordering = index["ordering"]
        if correction not in ("flat", "terrain") or ordering not in ("ortho-first", "source-first"):
            raise ValueError("L1B supports explicit flat/terrain correction and ortho-first/source-first ordering")
        for c in configs:
            if any(c[k] != first[k] for k in ("destination", "spacecraft", "l1c", "geometry", "visibility_km")):
                raise ValueError("L1B bands must share ground grid, spacecraft, geometry and atmosphere")
            if not np.isfinite(c["visibility_km"]) or not 5 <= c["visibility_km"] <= 120:
                raise ValueError("Explicit initial visibility must be in [5,120] km")
            if Path(c["paths"]["granule"]).name != key:
                raise ValueError("Configured granule identity differs from source")
            if any(c["paths"][k] != first["paths"][k] for k in ("datastrip", "gipp", "dem", "geoid")):
                raise ValueError("L1B bands must share physical resources")
            if Path(c["paths"]["lut"]).name != Path(first["paths"]["lut"]).name:
                raise ValueError("L1B bands must share the atmospheric preset")
            if not {"source", "quality", "datastrip", "geoid", "lut"} <= c["hashes"].keys():
                raise ValueError("L1B input hashes must cover imagery, quality, datastrip, geoid and LUT")
            if c["geometry"].get("solar", "spatial") == "mean" and any(
                c[k] != first[k] for k in ("solar_zenith_deg", "solar_azimuth_deg", "illumination")
            ):
                raise ValueError("L1B bands must share the mean solar controls")
            for name, path in c["paths"].items():
                if not Path(path).is_absolute():
                    raise ValueError(f"L1B band input paths must be absolute: {name}")
                if name not in ("granule", "source", "quality") and not Path(path).exists():
                    raise ValueError(f"Missing L1B resource {name}: {path}")
            for path, digest in c["geometry"]["resource_sha256"].items():
                if resource_hash(path) != digest:
                    raise ValueError(f"L1B geometry resource changed: {path}")
            for name, digest in c["hashes"].items():
                if name not in ("source", "quality") and resource_hash(c["paths"][name]) != digest:
                    raise ValueError(f"L1B input changed: {name}")
        # Paths never enter the public payload or recipe. Hashes identify data and binaries.
        recipe = dict(
            cugeo_revision=revision,
            libraries=library_hashes,
            correction=correction,
            ordering=ordering,
            visibility="explicit-fixed",
            visibility_km=first["visibility_km"],
            solar=first["geometry"].get("solar", "spatial"),
            source_solar=first["geometry"].get("source_solar", "l1b"),
            gradient=first["geometry"].get("gradient", "central"),
            dem_interpolation=first["geometry"].get("dem_interpolation", "bilinear"),
            constant_altitude_m=first["geometry"].get("constant_altitude_m"),
            atmospheric_preset=Path(first["paths"]["lut"]).name,
            grid_step=64,
        )
        return dict(
            checkout=checkout,
            libraries=libraries,
            configs=by_band,
            recipe=recipe,
            destination=destination,
            input_digest=hashlib.sha256(json.dumps(configs, sort_keys=True).encode()).hexdigest(),
            lut_sha256={band: c["hashes"]["lut"] for band, c in by_band.items()},
        )
    except (AttributeError, KeyError, TypeError, ValueError, OSError, subprocess.SubprocessError) as exc:
        raise SafeProductError(f"Invalid L1B plan for {key}: {exc}") from exc


def _runtime(plan):
    """Load the source-only provider; native implementations stay in cugeo."""
    for key, name in _LIBRARY_ENV.items():
        value = str(plan["libraries"][key])
        if name in os.environ and os.environ[name] != value:
            raise SafeProductError(f"{name} differs from the L1B manifest; use a separate worker")
        os.environ[name] = value
    root = plan["checkout"] / "cugeo-raster"
    raster = sys.modules.get("cugeo.raster")
    if raster is not None and not Path(raster.__file__).resolve().is_relative_to(root):
        raise SafeProductError("L1B needs a separate worker using the selected cuGeo source runtime")
    experiment = root / "experiments/surface_reflectance_pipeline"
    for name, expected in (("run", experiment / "run.py"), ("geometry", experiment / "geometry.py")):
        if name in sys.modules and Path(sys.modules[name].__file__).resolve() != expected:
            raise SafeProductError(f"Conflicting source-only cugeo module: {name}")
    for path in (root, experiment):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    # The session DSO links libcugeo_proj.so. Load the explicitly identified
    # matching providers before the session, without exporting their C++ symbols
    # into reference libraries such as pyproj's independently bundled PROJ.
    ctypes.CDLL(str(plan["libraries"]["projection"]), mode=ctypes.RTLD_LOCAL)
    ctypes.CDLL(str(plan["libraries"]["nvjpeg2k"]), mode=ctypes.RTLD_LOCAL)
    return importlib.import_module("run")


def _input_identities(runtime, configurations):
    """Share checked file identities across bands of the same workload."""
    identities = None
    for config in configurations:
        identities = runtime.checked_inputs(config, identities)
    return identities


def prepare_l1b(actor, files, resources, shared):
    """Validate immutable staged inputs and register shared owners before reads."""
    if not getattr(actor, "l1b_manifest", None):
        return
    sources = [Path(p).resolve() for p in files if is_l1b_metadata(p) or is_l1b_granule_tar(p) or is_l1b_granule_dir(p)]
    if not sources:
        return
    startup = {}
    plans = {source: load_plan(actor.l1b_manifest, source, startup=startup) for source in sources}
    first = next(iter(plans.values()))
    runtime = _runtime(first)
    import cupy as cp

    stream = resources.enter_context(cp.cuda.Stream(non_blocking=True))
    tables = resources.enter_context(runtime.PreparedSen2CorTables(stream=stream))
    configurations = [c for plan in plans.values() for c in plan["configs"].values()]
    lut_resources = runtime.LutResources(tables)
    lut_resources.register(configurations)
    input_resources = _input_identities(runtime, configurations)
    shared.update(
        plans=plans, runtime=runtime, stream=stream, lut_resources=lut_resources, input_resources=input_resources
    )


@dataclass(frozen=True)
class _Product:
    product_uri: str
    tile_id: str
    discriminator: str


def _valid_chip_origins(cp, planes, origins, size, stride, max_nodata_fraction):
    """Filter a complete row-major chip lattice with one validity download.

    Planes share a device grid and reserve zero for nodata. The strided view
    references only fully contained windows, including overlapping lattices.
    """
    if not origins:
        return []
    invalid = planes[0] == 0
    for plane in planes[1:]:
        cp.logical_or(invalid, plane == 0, out=invalid)
    height, width = invalid.shape
    step = size if stride is None else stride
    row_stride, col_stride = invalid.strides
    windows = cp.lib.stride_tricks.as_strided(
        invalid,
        shape=((height - size) // step + 1, (width - size) // step + 1, size, size),
        strides=(step * row_stride, step * col_stride, row_stride, col_stride),
    )
    keep = (windows.mean(axis=(2, 3)) <= max_nodata_fraction).get().ravel()
    return [origin for origin, valid in zip(origins, keep, strict=True) if valid]


def correct_bands(plan, runtime, shared, granule_root, bands, resources, *, destination=None):
    """Calibrate, orthorectify and correct ``bands`` of one extracted granule on the GPU.

    Returns one CuPy float32 plane per band on the destination grid, as physical
    reflectance * 10000 with a positive floor and zero for missing contributors, and
    each band's native resource hashes. ``destination`` replaces the plan's grid,
    for example with a window inside it; the plan's DEM cells must still cover it.
    ``shared`` holds the workload's stream, LUT and input resources.
    """
    import cupy as cp

    granule_root = Path(granule_root)
    stream, lut_resources = shared["stream"], shared["lut_resources"]
    recipe = plan["recipe"]
    configs = []
    for band in bands:
        c = copy.deepcopy(plan["configs"][band])
        original_root = Path(c["paths"]["granule"])
        for name in ("source", "quality"):
            relative = Path(c["paths"][name]).relative_to(original_root)
            rebound = (granule_root / relative).resolve()
            if not rebound.is_relative_to(granule_root):
                raise SafeProductError("L1B band path escapes extraction")
            c["paths"][name] = str(rebound)
        c["paths"]["granule"] = str(granule_root)
        if destination is not None:
            c["destination"] = copy.deepcopy(destination)
        configs.append(c)
    if destination is not None:
        for config in configs:
            runtime.checked_inputs(config, shared["input_resources"])
    lut_resources.register(configs)
    geometry = resources.enter_context(
        runtime.NativeGeometry(configs[0], stream=stream, input_resources=shared["input_resources"])
    )
    physical = resources.enter_context(
        runtime.GranuleSession(
            configs,
            stream=stream,
            session_library=plan["libraries"]["session"],
            inverse_library=plan["libraries"]["inverse"],
            helper_library=plan["libraries"]["helper"],
            grid_step=recipe["grid_step"],
        )
    )
    demand = runtime.OutputDemand(("bilinear",), ("surface",), False)
    run_file = importlib.import_module("file_runner").run_file
    planes, resource_hashes = [], {}
    for band, c in zip(bands, configs, strict=True):
        results, _grid, _receipt = run_file(
            c,
            stream=stream,
            session_library=plan["libraries"]["session"],
            inverse_library=plan["libraries"]["inverse"],
            helper_library=plan["libraries"]["helper"],
            grid_step=recipe["grid_step"],
            correction=recipe["correction"],
            ordering=recipe["ordering"],
            geometry=geometry,
            granule_session=physical,
            output_demand=demand,
            lut_resources=lut_resources,
            input_resources=shared["input_resources"],
        )
        # Match the existing Clay COG DN domain: physical reflectance * 10000.
        # Match L2A's positive COG floor; reserve zero for missing contributors.
        surface = results["bilinear"]["surface"]
        planes.append(cp.where(cp.isfinite(surface), cp.maximum(surface * 10000, 1), 0).astype(cp.float32))
        resource_hashes[band] = sorted(resource["sha256"] for resource in _receipt.get("resources", []))
        del results, surface, _grid
    return planes, resource_hashes


def read_l1b(actor, source):
    """Correct and register ten bands before making bounded 128x128 Clay batches."""
    from cugeo.pipeline.clay_embed import latlon_encoding, time_encoding
    from cugeo.pipeline.geo import window_locations
    from cugeo.pipeline.sentinel_pipeline import chip_origins

    if actor.l1b_manifest is None:
        raise L1bGeometryError("L1B requires --l1b-manifest with cugeo geometry and atmosphere resources")
    if actor.chip_size != 128 or actor.reference_manifest:
        raise ValueError("L1B ingestion requires 128px chips without reference footprints")
    workload = getattr(actor, "_l1b_workload", None)
    owners, shared = workload if workload is not None else (None, {})
    plan = shared["plans"][Path(source).resolve()] if "plans" in shared else load_plan(actor.l1b_manifest, source)
    runtime = shared["runtime"] if "runtime" in shared else _runtime(plan)
    import cupy as cp

    with ExitStack() as resources:
        granule = L1bGranule.from_path(source.parent if is_l1b_metadata(source) else source)
        if granule._workspace is not None:
            resources.callback(granule._workspace.cleanup)
        destination = plan["destination"]
        recipe = plan["recipe"]
        identity = product_discriminator(
            granule.granule_id, granule.sensing_time, json.dumps(destination, sort_keys=True)
        )
        product = _Product(granule.granule_id, granule.granule_id, identity)
        owners = resources if owners is None else owners
        if "stream" not in shared:
            stream = owners.enter_context(cp.cuda.Stream(non_blocking=True))
            tables = owners.enter_context(runtime.PreparedSen2CorTables(stream=stream))
            shared.update(stream=stream, lut_resources=runtime.LutResources(tables))
            shared["input_resources"] = _input_identities(
                runtime, plan["configs"].values()
            )
        stream = shared["stream"]
        resources.enter_context(stream)
        planes, resource_hashes = correct_bands(plan, runtime, shared, granule.root, CLAY_BANDS, resources)
        height, width = destination["height"], destination["width"]
        transform = Affine.from_gdal(*destination["transform"])
        origins = chip_origins(height, width, 128, actor.chip_stride)
        origins = _valid_chip_origins(cp, planes, origins, 128, actor.chip_stride, actor.max_nodata_fraction)
        if actor.chip_limit is not None:
            origins = origins[: actor.chip_limit]
        _, _, lons, lats = window_locations(transform, destination["crs"], origins, 128)
        centers = [(r, c, float(lat[-1]), float(lon[-1])) for (r, c), lat, lon in zip(origins, lats, lons, strict=True)]
        encoded_time = time_encoding(
            sensing_timestamp(granule.sensing_time).replace(minute=0, second=0, microsecond=0).isoformat()
        )
        totals = dict(embeddings=0, cuvs_rows=0, embedding_nbytes=0)
        batches = 0
        metadata = dict(
            sensor="sentinel-2-l1b-surface",
            bands=list(CLAY_BANDS),
            preprocessing=PREPROCESSING,
            l1b_recipe=recipe,
            wavelengths_unit="micrometres",
            destination=destination,
            l1b_input_digest=plan["input_digest"],
            l1b_lut_sha256=plan["lut_sha256"],
            l1b_native_resources_sha256=resource_hashes,
            l1b_band_inputs_sha256={band: c["hashes"] for band, c in plan["configs"].items()},
        )
        # Corrected bands are ready before store access. Failed batches roll back the product.
        with actor._vector_store().product_transaction():
            for start in range(0, len(origins), actor.clay_batch_size):
                selected = origins[start : start + actor.clay_batch_size]
                chips = [
                    cp.stack([p[row : row + 128, col : col + 128] for p in planes], axis=-1) for row, col in selected
                ]
                result = actor._embed_batch(
                    chips,
                    [encoded_time] * len(chips),
                    [latlon_encoding(lat, lon) for _, _, lat, lon in centers[start : start + len(selected)]],
                    [10.0] * len(chips),
                    centers[start : start + len(selected)],
                    metadata_path=source,
                    sensing_time=granule.sensing_time,
                    page_start=totals["embeddings"],
                    product=product,
                    source_metadata=metadata,
                )
                for key in totals:
                    totals[key] += result[key]
                batches += 1
        stream.synchronize()
    return dict(
        path=str(source),
        metadata_path=str(source),
        dataset="sentinel-2-l1b-surface/10m",
        raster_backend=actor.raster_backend,
        view="10m",
        height=height,
        width=width,
        count=10,
        dtype="float32",
        device_id=cp.cuda.Device().id,
        nbytes=10 * height * width * 4,
        chips=totals["embeddings"],
        chip_size=128,
        clay_batch_size=actor.clay_batch_size,
        embedding_batches=batches,
        **totals,
    )

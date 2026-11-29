# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare Sentinel-2 L1B granules of a benchmark corpus for on-demand ortho.

The corpus is the self-contained single-acquisition layout with
``worklists/ortho.jsonl`` (one row per L1B granule) and ``worklists/surface.jsonl``
(one row per L1C tile with its 10 m grid). For each selected granule this writes,
under a new work directory:

- the extracted granule and datastrip (the corpus archives stay unchanged);
- the DEM cells it needs, plus a one-cell halo, as SRTM-1 ``.hgt`` files resampled
  from the corpus's Copernicus GeoTIFF tiles (cuGeo reads HGT cells only);
- one cuGeo ``input.json`` per Clay band, in the schema of cuGeo's upstream
  ``prepare.py``, with the granule footprint on the matching
  L1C tile's 10 m grid as the destination;

and one L1B index (``l1b.json``) naming them, in the format ``--l1b-manifest`` and
the ortho service read. The index names the native libraries at their paths in the
L1B image (``/opt/l1b``); the data paths are host paths, so mount them at the same
paths in the service.

The atmosphere is an explicit Sen2Cor preset and fixed visibility; nothing is fitted
or retrieved. Run with GDAL available (the server environment has rasterio). This is
host-local preparation: keep the work directory and index private.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
import tarfile
import xml.etree.ElementTree as ET
from pathlib import Path

CLAY_BANDS = ("B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12")
# Index of each band in the L1B metadata's bandId numbering (B10 included).
BAND_IDS = (
    "B01",
    "B02",
    "B03",
    "B04",
    "B05",
    "B06",
    "B07",
    "B08",
    "B8A",
    "B09",
    "B10",
    "B11",
    "B12",
)
TEN_METRE = {"B02", "B03", "B04", "B08"}
L1B_ROOT = "/opt/l1b"
LIBRARIES = {
    "session": "build/warp/libcugeo_raster.so",
    "inverse": "build/warp/libnative_ortho_inverse.so",
    "helper": "build/warp/libnative_ortho_helpers.so",
    "physical_model": "build/physical/libcugeo_local_physical.so",
    "physical_terrain": "build/physical/libcugeo_physical_terrain.so",
    "projection": "build/proj/libcugeo_proj.so",
    "nvjpeg2k": "sdk/nvjpeg2k/lib/libnvjpeg2k.so.0",
}
HGT_SAMPLES = 3601


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def elements(root, name):
    return [e for e in root.iter() if e.tag.rsplit("}", 1)[-1] == name]


def one(items):
    if len(items) != 1:
        raise ValueError(f"expected one metadata value, found {len(items)}")
    return items[0]


def number(root, name) -> float:
    return float(one(elements(root, name)).text)


def extract(archive: Path, destination: Path) -> Path:
    """Extract one product archive once; its single top-level directory is returned."""
    with tarfile.open(archive) as tar:
        tops = {Path(member.name).parts[0] for member in tar.getmembers()}
        if len(tops) != 1:
            raise ValueError(f"{archive.name} must hold one product directory")
        root = destination / tops.pop()
        if not root.exists():
            destination.mkdir(parents=True, exist_ok=True)
            tar.extractall(destination, filter="data")
    return root


def hgt_name(lon: int, lat: int) -> str:
    return f"{'N' if lat >= 0 else 'S'}{abs(lat):02d}{'E' if lon >= 0 else 'W'}{abs(lon):03d}.hgt"


def copernicus_name(lon: int, lat: int) -> str:
    return (
        f"Copernicus_DSM_COG_10_{'N' if lat >= 0 else 'S'}{abs(lat):02d}_00_"
        f"{'E' if lon >= 0 else 'W'}{abs(lon):03d}_00_DEM.tif"
    )


def write_hgt(dem_root: Path, output: Path, lon: int, lat: int) -> Path:
    """Resample the cell's Copernicus tiles to an SRTM-1 point grid (big-endian int16).

    Heights stay orthometric to EGM2008, the Copernicus vertical reference; pair them
    with the corpus's EGM2008 geoid. A cell with no source tile is the corpus's
    documented zero-height ocean fill.
    """
    import numpy as np
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.transform import Affine
    from rasterio.warp import reproject

    path = output / hgt_name(lon, lat)
    if path.exists():
        return path
    step = 1 / (HGT_SAMPLES - 1)
    transform = Affine(step, 0, lon - step / 2, 0, -step, lat + 1 + step / 2)
    heights = np.zeros((HGT_SAMPLES, HGT_SAMPLES), dtype=np.float32)
    filled = np.zeros_like(heights, dtype=bool)
    for dlon in (-1, 0, 1):
        for dlat in (-1, 0, 1):
            source = dem_root / copernicus_name(lon + dlon, lat + dlat)
            if not source.is_file():
                continue
            with rasterio.open(source) as dataset:
                part = np.full_like(heights, np.nan)
                reproject(
                    rasterio.band(dataset, 1),
                    part,
                    dst_transform=transform,
                    dst_crs="EPSG:4326",
                    dst_nodata=np.nan,
                    resampling=Resampling.bilinear,
                )
            take = ~filled & np.isfinite(part)
            heights[take] = part[take]
            filled |= take
    output.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    np.rint(heights).astype(">i2").tofile(tmp)
    tmp.replace(path)
    return path


def tile_for(footprint: dict, tiles: list[dict]) -> tuple[dict, list[float]]:
    """The L1C tile whose 10 m grid contains the footprint with the widest margin."""
    from rasterio.warp import transform as warp

    ring = footprint["coordinates"][0]
    best = None
    for tile in tiles:
        grid = tile["grid_10m"]
        xs, ys = warp("EPSG:4326", grid["crs"], [p[0] for p in ring], [p[1] for p in ring])
        left, right = grid["ulx"], grid["ulx"] + grid["width"] * grid["xdim"]
        top, bottom = grid["uly"], grid["uly"] + grid["height"] * grid["ydim"]
        margin = min(min(xs) - left, right - max(xs), top - max(ys), min(ys) - bottom)
        if margin >= 0 and (best is None or margin > best[0]):
            best = (margin, tile, [min(xs), min(ys), max(xs), max(ys)])
    if best is None:
        raise ValueError("no L1C tile contains the granule footprint")
    return best[1], best[2]


def destination_for(tile: dict, bounds: list[float]) -> dict:
    grid = tile["grid_10m"]
    step = grid["xdim"]
    left = grid["ulx"] + math.floor((bounds[0] - grid["ulx"]) / step) * step
    right = grid["ulx"] + math.ceil((bounds[2] - grid["ulx"]) / step) * step
    top = grid["uly"] - math.floor((grid["uly"] - bounds[3]) / step) * step
    bottom = grid["uly"] - math.ceil((grid["uly"] - bounds[1]) / step) * step
    width, height = round((right - left) / step), round((top - bottom) / step)
    if min(width, height) < 128:
        raise ValueError("granule destination is smaller than one 128 px chip")
    return {
        "width": width,
        "height": height,
        "transform": [left, step, 0.0, top, 0.0, -step],
        "crs": grid["crs"],
    }


def prepare_granule(row: dict, args, tiles: list[dict], work: Path) -> list[str]:
    import rasterio

    dataset = args.dataset
    name = row["product"]
    granule = extract(dataset / row["archive"], work / "granules")
    datastrip_root = extract(dataset / row["datastrip_archive"], work / "datastrips")
    metadata = one(list(granule.glob("*MTD_L1B_GR*.xml")))
    datastrip = one(list(datastrip_root.glob("*MTD_L1B_DS*.xml")))
    tile, bounds = tile_for(row["footprint"], tiles)
    l1c = dataset / tile["input"]
    l2a = dataset / tile["reference_l2a"]
    destination = destination_for(tile, bounds)

    ring = row["footprint"]["coordinates"][0]
    lons, lats = [p[0] for p in ring], [p[1] for p in ring]
    cells = [
        (lon, lat)
        for lon in range(math.floor(min(lons)) - 1, math.floor(max(lons)) + 2)
        for lat in range(math.floor(min(lats)) - 1, math.floor(max(lats)) + 2)
    ]
    dem = work / "dem"
    hgt = [write_hgt(dataset / "auxiliary/dem", dem, lon, lat) for lon, lat in cells]
    geoid = one(list((dataset / "auxiliary/geoid").glob("*.tif")))
    gipp = dataset / "auxiliary/gipp"

    m = ET.parse(metadata).getroot()
    ds = ET.parse(datastrip).getroot()
    l1m = ET.parse(l1c / "MTD_MSIL1C.xml").getroot()
    solar = one(elements(m, "Solar_Angles"))
    view = one(elements(m, "Incidence_Angles"))
    sun_zenith, sun_azimuth = number(solar, "ZENITH_ANGLE"), number(solar, "AZIMUTH_ANGLE")
    view_zenith, view_azimuth = number(view, "ZENITH_ANGLE"), number(view, "AZIMUTH_ANGLE")
    relative_azimuth = 180 - abs((sun_azimuth - view_azimuth + 180) % 360 - 180)
    geometry_resources = [*hgt, l1c / "MTD_MSIL1C.xml", one(list(l1c.glob("GRANULE/*/MTD_TL.xml")))]
    geometry = {
        "hgt_cells": [[lon, lat] for lon, lat in cells],
        "resource_sha256": {str(p.resolve()): sha(p) for p in geometry_resources},
        "dem_interpolation": "bilinear",
        "solar": "spatial",
        "source_solar": "l1b",
        "gradient": "central",
        "constant_altitude_m": None,
    }
    # The ten band inputs go to a staging folder that replaces the old set only after every
    # band succeeded, so a failed rerun leaves the old inputs whole. A failed run's staging
    # folder is cleared the next time.
    staging = work / "inputs" / f".{name}.staging"
    shutil.rmtree(staging, ignore_errors=True)
    recover_directory(work / "inputs" / name)
    inputs = []
    for band in CLAY_BANDS:
        index = str(BAND_IDS.index(band))
        spectrum = one(
            [e for e in elements(ds, "Spectral_Band_Information") if e.get("bandId") == index]
        )
        calibration = {
            "band": band,
            "physical_gain": number(spectrum, "PHYSICAL_GAINS"),
            "l1b_offset": float(
                one([e for e in elements(ds, "RADIO_ADD_OFFSET") if e.get("band_id") == index]).text
            ),
            "solar_irradiance": float(
                one([e for e in elements(l1m, "SOLAR_IRRADIANCE") if e.get("bandId") == index]).text
            ),
            "nodata": 0,
            "saturated": 65535,
            "provenance": (
                "L1B datastrip gain/offset; matching L1C irradiance; explicit special-code policy"
            ),
        }
        source = one(list((granule / "IMG_DATA").glob(f"*_{band}.jp2")))
        quality = one(list((granule / "QI_DATA").glob(f"*_{band}_MSIL1B.jp2")))
        with rasterio.open(source) as image:
            shape = [image.height, image.width]
        lut = args.lut_library / ("10" if band in TEN_METRE else "20_60") / args.atmosphere
        if not lut.is_file():
            raise ValueError(f"missing Sen2Cor LUT {lut}")
        paths = {
            "granule": str(granule),
            "datastrip": str(datastrip),
            "gipp": str(gipp),
            "dem": str(dem),
            "geoid": str(geoid),
            "source": str(source),
            "quality": str(quality),
            "lut": str(lut),
        }
        payload = {
            "paths": paths,
            "source_shape": shape,
            "geometry": geometry,
            "calibration": calibration,
            "destination": destination,
            "spacecraft": name[:3],
            "resolution": 10 if band in TEN_METRE else 20,
            "solar_zenith_deg": sun_zenith,
            "solar_azimuth_deg": sun_azimuth,
            "view_zenith_deg": view_zenith,
            "relative_azimuth_deg": relative_azimuth,
            "illumination": number(l1m, "U") * math.cos(math.radians(sun_zenith)),
            "visibility_km": args.visibility_km,
            "l1c": str(l1c),
            "l2a": str(l2a),
            "group": row["dataset_id"],
            "policies": {
                "angles": "Native L1C spatial solar grids and per-band mean viewing angles",
                "atmosphere": (
                    f"Explicit Sen2Cor preset {args.atmosphere} and fixed visibility; no retrieval"
                ),
                "terrain": (
                    "Copernicus GLO-30 resampled to SRTM-1 HGT cells, EGM2008 orthometric heights"
                ),
                "quality": (
                    "Native device decode: reject components 1-8; cloud component 9 retained"
                ),
                "special_codes": "Explicit policy 0 nodata, 65535 saturated",
            },
            "hashes": {key: sha(Path(path)) for key, path in paths.items() if Path(path).is_file()},
            "preparation_oracle": "rasterio "
            + rasterio.__version__
            + " / GDAL "
            + rasterio.__gdal_version__,
        }
        target = staging / band / "input.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(payload, indent=2) + "\n")
        inputs.append(f"inputs/{name}/{band}/input.json")
    replace_directory(staging, work / "inputs" / name)
    return inputs


def recover_directory(target: Path) -> None:
    """Finish or undo a swap that stopped part way, so ``target`` holds a whole set.

    With ``target`` missing, the backup is the last whole set and is put back; with
    ``target`` present, the swap completed and the backup is stale.
    """
    old = target.with_name(f".{target.name}.old")
    if not old.exists():
        return
    if target.exists():
        shutil.rmtree(old)
    else:
        old.rename(target)


def replace_directory(new: Path, target: Path) -> None:
    """Put ``new`` at ``target``, keeping the old set as a backup until ``new`` is in."""
    recover_directory(target)
    old = target.with_name(f".{target.name}.old")
    if target.exists():
        target.rename(old)
    try:
        new.rename(target)
    except BaseException:
        if old.exists() and not target.exists():
            old.rename(target)
        raise
    shutil.rmtree(old, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset", type=Path, required=True, help="the benchmark corpus root")
    parser.add_argument("--work", type=Path, required=True, help="writable output directory")
    parser.add_argument("--granule", action="append", default=[], help="product name; repeatable")
    parser.add_argument("--limit", type=int, help="take the first N worklist granules instead")
    parser.add_argument(
        "--lut-library", type=Path, required=True, help="Sen2Cor lib_S2A/lib_S2B/lib_S2C directory"
    )
    parser.add_argument(
        "--atmosphere", default="h99000_wv20_rura.atm", help="Sen2Cor LUT file name"
    )
    parser.add_argument("--visibility-km", type=float, default=40.0)
    parser.add_argument("--correction", choices=("flat", "terrain"), default="terrain")
    parser.add_argument(
        "--ordering", choices=("ortho-first", "source-first"), default="source-first"
    )
    parser.add_argument("--l1b-root", default=L1B_ROOT, help="native library root in the image")
    args = parser.parse_args()
    if not 5 <= args.visibility_km <= 120:
        sys.exit("--visibility-km must be in [5, 120]")
    args.dataset = args.dataset.resolve()
    work = args.work.resolve()
    rows = [
        json.loads(line)
        for line in (args.dataset / "worklists/ortho.jsonl").read_text().splitlines()
    ]
    tiles = [
        json.loads(line)
        for line in (args.dataset / "worklists/surface.jsonl").read_text().splitlines()
    ]
    if args.granule:
        wanted = set(args.granule)
        rows = [row for row in rows if row["product"] in wanted]
        if len(rows) != len(wanted):
            sys.exit("some --granule names are not in worklists/ortho.jsonl")
    elif args.limit:
        rows = rows[: args.limit]
    else:
        sys.exit("pass --granule NAME or --limit N")

    index_path = work / "l1b.json"
    index = (
        json.loads(index_path.read_text())
        if index_path.exists()
        else {
            "version": 1,
            "cugeo_checkout": f"{args.l1b_root}/cugeo",
            "libraries": {key: f"{args.l1b_root}/{value}" for key, value in LIBRARIES.items()},
            "correction": args.correction,
            "ordering": args.ordering,
            "products": {},
        }
    )
    granules = {}
    for row in rows:
        try:
            index["products"][row["product"]] = prepare_granule(row, args, tiles, work)
        except (ValueError, OSError) as exc:
            print(f"skipped {row['product']}: {exc}", file=sys.stderr)
            continue
        granules[row["product"]] = {
            "footprint": row["footprint"],
            "sensing_time": row["sensing_time"],
            "detector": row["detector"],
        }
        print(f"prepared {row['product']}", file=sys.stderr)
    work.mkdir(parents=True, exist_ok=True)
    index_path.write_text(json.dumps(index, indent=2) + "\n")
    # Public facts for catalog registration; no private paths.
    catalog_path = work / "granules.json"
    known = json.loads(catalog_path.read_text()) if catalog_path.exists() else {}
    catalog_path.write_text(json.dumps(known | granules, indent=2, sort_keys=True) + "\n")
    print(f"{len(index['products'])} granules in {index_path}", file=sys.stderr)


if __name__ == "__main__":
    main()

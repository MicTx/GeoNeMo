# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Catalog metadata: make images findable by *where* and *when*.

Filenames in a raw geospatial archive are not meaningful (``323-1257_quad.tif``),
so the queryable signal lives in derived metadata. This module turns an on-disk
image path into an enriched payload the vector store can filter on:

- ``geo_bbox`` — footprint as ``[minx, miny, maxx, maxy]`` in lon/lat (EPSG:4326),
  reprojected from the raster's native CRS so every footprint is uniformly
  queryable, plus scalar corner fields ``geo_minx/geo_miny/geo_maxx/geo_maxy``
  (so a vector-store range filter can do bbox intersection).
- ``geo_crs`` — the native CRS string (e.g. ``"EPSG:3857"``).
- ``acquired_start`` / ``acquired_end`` — ISO timestamps, plus numeric
  ``acquired_start_ts`` / ``acquired_end_ts`` (unix seconds) for range filtering.
  Derived from a mosaic-month directory like ``2024_07`` when present; falls back
  to the file's mtime otherwise.
- ``product`` / ``tile_id`` — parsed from ``<col>-<row>_<product>.tif`` names.

The GeoTIFF read is metadata-only (``rasterio.open`` then ``src.bounds``/``src.crs``
— never ``src.read()``), and the whole geo path degrades to ``{}`` when the
optional ``rasterio``/``pyproj`` deps are missing.
"""

from __future__ import annotations

import calendar
import re
from datetime import UTC, datetime
from pathlib import Path

# ``<col>-<row>_<product>.<ext>`` e.g. ``323-1257_ortho_udm2.tif`` ->
# tile_id="323-1257", product="ortho_udm2".
_NAME_RE = re.compile(r"^(?P<tile>\d+-\d+)_(?P<product>.+)$")
# A mosaic-month directory component: ``YYYY_MM``.
_MONTH_RE = re.compile(r"^(?P<year>\d{4})_(?P<month>\d{2})$")


def parse_name(path: Path) -> dict:
    """Parse ``tile_id`` and ``product`` from a ``<col>-<row>_<product>`` stem.

    Returns ``{}`` when the pattern does not match (fields left absent rather
    than guessed)."""
    m = _NAME_RE.match(path.stem)
    if not m:
        return {}
    return {"tile_id": m.group("tile"), "product": m.group("product")}


def _mosaic_month(path: Path) -> tuple[int, int] | None:
    """Return ``(year, month)`` if any path component looks like ``YYYY_MM``."""
    for part in path.parts:
        m = _MONTH_RE.match(part)
        if m:
            year, month = int(m.group("year")), int(m.group("month"))
            if 1 <= month <= 12:
                return year, month
    return None


def _iso(dt: datetime) -> str:
    """UTC ISO-8601 with a trailing ``Z`` (drops microseconds)."""
    return dt.astimezone(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def time_window(path: Path) -> dict:
    """Derive an acquisition window for ``path``.

    A mosaic-month directory (``2024_07``) maps to the whole month
    ``2024-07-01T00:00:00Z .. 2024-07-31T23:59:59Z``. When no month is present we
    fall back to the file's modification time (start == end)."""
    month = _mosaic_month(path)
    if month is not None:
        year, mon = month
        last_day = calendar.monthrange(year, mon)[1]
        start = datetime(year, mon, 1, 0, 0, 0, tzinfo=UTC)
        end = datetime(year, mon, last_day, 23, 59, 59, tzinfo=UTC)
    else:
        try:
            mtime = datetime.fromtimestamp(path.stat().st_mtime, tz=UTC)
        except OSError:
            return {}
        start = end = mtime
    return {
        "acquired_start": _iso(start),
        "acquired_end": _iso(end),
        "acquired_start_ts": int(start.timestamp()),
        "acquired_end_ts": int(end.timestamp()),
    }


def _reproject_bbox(bbox: list[float], src_crs: str) -> list[float] | None:
    """Reproject a native ``[minx, miny, maxx, maxy]`` bbox to lon/lat (EPSG:4326).

    Transforms all four corners (not just the diagonal) and takes the envelope,
    so a rotated/warped projection stays a safe superset. Returns ``None`` if
    ``pyproj`` is unavailable or the transform fails."""
    try:
        from pyproj import Transformer
    except Exception:  # noqa: BLE001 - optional geo dep
        return None
    if src_crs.upper() in ("EPSG:4326", "OGC:CRS84"):
        return [float(v) for v in bbox]
    try:
        transformer = Transformer.from_crs(src_crs, "EPSG:4326", always_xy=True)
        minx, miny, maxx, maxy = bbox
        corners = [(minx, miny), (maxx, miny), (minx, maxy), (maxx, maxy)]
        lons: list[float] = []
        lats: list[float] = []
        for x, y in corners:
            lon, lat = transformer.transform(x, y)
            lons.append(lon)
            lats.append(lat)
        return [min(lons), min(lats), max(lons), max(lats)]
    except Exception:  # noqa: BLE001 - bad/unknown CRS
        return None


def _reproject_points(
    points: list[tuple[float, float]], src_crs: str
) -> list[list[float]] | None:
    try:
        from pyproj import Transformer
    except Exception:  # noqa: BLE001
        return None
    try:
        transformer = Transformer.from_crs(src_crs, "EPSG:4326", always_xy=True)
        output = [[float(lon), float(lat)] for lon, lat in (
            transformer.transform(x, y) for x, y in points
        )]
        if not all(-180 <= lon <= 180 and -90 <= lat <= 90 for lon, lat in output):
            return None
        return output
    except Exception:  # noqa: BLE001
        return None


def _footprint_fields(
    corners: list[tuple[float, float]],
    crs: str,
    *,
    basis: str,
    transform: list[float] | None = None,
    width: int | None = None,
    height: int | None = None,
) -> dict:
    projected = _reproject_points(corners, crs)
    if not projected:
        return {}
    ring = [*projected, projected[0]]
    lons = [point[0] for point in projected]
    lats = [point[1] for point in projected]
    result = {
        "geo_footprint": {"type": "Polygon", "coordinates": [ring]},
        "geometry_basis": basis,
        "geo_bbox": [min(lons), min(lats), max(lons), max(lats)],
        "geo_minx": min(lons),
        "geo_miny": min(lats),
        "geo_maxx": max(lons),
        "geo_maxy": max(lats),
    }
    if transform is not None:
        result["geo_transform"] = transform
    if width is not None:
        result["raster_width"] = width
    if height is not None:
        result["raster_height"] = height
    return result


def _bbox_footprint_fields(bbox: list[float], *, basis: str = "bbox_fallback") -> dict:
    if len(bbox) != 4:
        return {}
    minx, miny, maxx, maxy = (float(value) for value in bbox)
    return {
        "geo_footprint": {
            "type": "Polygon",
            "coordinates": [[
                [minx, miny],
                [maxx, miny],
                [maxx, maxy],
                [minx, maxy],
                [minx, miny],
            ]],
        },
        "geometry_basis": basis,
    }


def _geotiff_bounds(path: Path) -> tuple[list[float], str] | None:
    """Read a GeoTIFF's native bbox + CRS *without* touching pixels.

    ``rasterio.open`` reads only the header; ``src.bounds``/``src.crs`` avoid the
    expensive ``src.read()`` of a 4096x4096x4 raster. Returns ``None`` when
    rasterio is missing, the file is not georeferenced, or it isn't a raster."""
    try:
        import rasterio
    except Exception:  # noqa: BLE001 - optional geo dep
        return None
    try:
        with rasterio.open(path) as src:
            if src.crs is None:
                return None
            b = src.bounds
            return [float(b.left), float(b.bottom), float(b.right), float(b.top)], str(src.crs)
    except Exception:  # noqa: BLE001 - not a raster / unreadable
        return None


def _geotiff_footprint(path: Path) -> dict:
    try:
        import rasterio
    except Exception:  # noqa: BLE001
        return {}
    try:
        with rasterio.open(path) as src:
            if src.crs is None:
                return {}
            transform = src.transform
            corners = [
                transform * (0, 0),
                transform * (src.width, 0),
                transform * (src.width, src.height),
                transform * (0, src.height),
            ]
            return {
                "geo_crs": str(src.crs),
                **_footprint_fields(
                    corners,
                    str(src.crs),
                    basis="raster_affine_corners",
                    transform=list(transform)[:6],
                    width=src.width,
                    height=src.height,
                ),
            }
    except Exception:  # noqa: BLE001
        return {}


def _sidecar_bounds(path: Path, width: int, height: int) -> tuple[list[float], str] | None:
    """Derive a native bbox + CRS from a ``<name>.json`` georeferencing sidecar
    (a 6-coeff affine ``transform`` + optional ``crs``). Keeps the pre-existing
    sidecar ingest path working for non-GeoTIFF rasters."""
    import json

    for sidecar in (path.with_suffix(".json"), Path(str(path) + ".json")):
        if not sidecar.exists():
            continue
        try:
            meta = json.loads(sidecar.read_text())
        except (OSError, ValueError):
            return None
        t = meta.get("transform")
        if not (isinstance(t, list) and len(t) == 6):
            return None
        a, b, c, d, e, f = (float(v) for v in t)
        corners = [(0, 0), (width, 0), (0, height), (width, height)]
        xs = [a * col + b * row + c for col, row in corners]
        ys = [d * col + e * row + f for col, row in corners]
        return [min(xs), min(ys), max(xs), max(ys)], str(meta.get("crs", "EPSG:4326"))
    return None


def _sidecar_footprint(path: Path, width: int, height: int) -> dict:
    """Transform all four affine raster corners instead of reducing to a native bbox."""
    import json

    for sidecar in (path.with_suffix(".json"), Path(str(path) + ".json")):
        if not sidecar.exists():
            continue
        try:
            meta = json.loads(sidecar.read_text())
            transform = meta.get("transform")
            if not (isinstance(transform, list) and len(transform) == 6):
                return {}
            a, b, c, d, e, f = (float(value) for value in transform)
            pixel_corners = [(0, 0), (width, 0), (width, height), (0, height)]
            corners = [
                (a * col + b * row + c, d * col + e * row + f)
                for col, row in pixel_corners
            ]
            crs = str(meta.get("crs", "EPSG:4326"))
            return {
                "geo_crs": crs,
                **_footprint_fields(
                    corners,
                    crs,
                    basis="sidecar_affine_corners",
                    transform=list(transform),
                    width=width,
                    height=height,
                ),
            }
        except (OSError, TypeError, ValueError):
            return {}
    return {}


def geo_metadata(path: Path, width: int | None = None, height: int | None = None) -> dict:
    """Footprint payload for ``path`` in native + lon/lat (EPSG:4326) coordinates.

    Tries the GeoTIFF header first, then a ``.json`` sidecar (needs pixel
    ``width``/``height``). Returns ``{}`` when nothing is georeferenced or the
    optional geo deps are unavailable."""
    exact = _geotiff_footprint(path)
    if exact:
        return exact
    if width is not None and height is not None:
        exact = _sidecar_footprint(path, width, height)
        if exact:
            return exact
    native = _geotiff_bounds(path)
    if native is None and width is not None and height is not None:
        native = _sidecar_bounds(path, width, height)
    if native is None:
        return {}
    bbox_native, crs = native
    bbox = _reproject_bbox(bbox_native, crs)
    if bbox is None:
        return {}
    minx, miny, maxx, maxy = bbox
    return {
        "geo_crs": crs,
        "geo_bbox": [minx, miny, maxx, maxy],
        "geo_minx": minx,
        "geo_miny": miny,
        "geo_maxx": maxx,
        "geo_maxy": maxy,
        **_bbox_footprint_fields([minx, miny, maxx, maxy]),
    }


def catalog_sidecar(path: Path) -> dict:
    """Read a ``<stem>.catalog.json`` sidecar written by a dataset curator.

    Unlike the georeferencing ``.json`` sidecar (a bare affine transform), this
    carries ready-made catalog payload fields (modality/sensor/acquired/location/
    season/product/raster/...) that a dataset-specific stager computed from its
    own metadata. Returns ``{}`` when absent/unreadable so it layers cleanly."""
    import json

    sidecar = path.parent / (path.stem + ".catalog.json")
    if not sidecar.exists():
        return {}
    try:
        data = json.loads(sidecar.read_text())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def catalog_metadata(path: Path, width: int | None = None, height: int | None = None) -> dict:
    """Full enriched payload (name + time + geo + curator sidecar) for one image.

    Safe to call on any path: unavailable pieces are simply omitted, so this
    layers cleanly on top of the base ingest metadata. A ``<stem>.catalog.json``
    sidecar (dataset-specific fields like modality/sensor/acquired) is merged
    last so it overrides guessed name/time defaults."""
    meta: dict = {}
    meta.update(parse_name(path))
    meta.update(time_window(path))
    meta.update(geo_metadata(path, width, height))
    sidecar = catalog_sidecar(path)
    meta.update(sidecar)
    if "geo_bbox" in sidecar and "geo_footprint" not in sidecar:
        meta.update(_bbox_footprint_fields(sidecar["geo_bbox"], basis="curator_bbox"))
    return meta

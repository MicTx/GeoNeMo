# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native-grid S1 calibration; azimuth evaluator ported from detector revision dd9d2197.

Only checksum-bound SAFE metadata is used. No orbit, DEM, or runtime downloads.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from .runtime_contract import RuntimeContractError

NODATA_DB = -32768.0
PREPROCESSING = "native-grid-calibration-noise-v2"


def _name(element: ET.Element) -> str:
    return element.tag.rsplit("}", 1)[-1]


def _xml(path: Path) -> ET.Element:
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 64 * 1024**2:
        raise RuntimeContractError("S1 support XML is unavailable or exceeds 64 MiB")
    payload = path.read_bytes()
    if b"<!DOCTYPE" in payload.upper() or b"<!ENTITY" in payload.upper():
        raise RuntimeContractError("S1 support XML contains a DTD or entity declaration")
    try:
        return ET.fromstring(payload)
    except ET.ParseError as exc:
        raise RuntimeContractError("invalid S1 support XML") from exc


def _child(element: ET.Element, key: str) -> ET.Element:
    matches = [item for item in element if _name(item) == key]
    if len(matches) != 1 or not (matches[0].text or "").strip():
        raise RuntimeContractError(f"S1 support XML needs exactly one {key}")
    return matches[0]


def _values(element: ET.Element, key: str, converter=float):
    try:
        return [converter(item) for item in (_child(element, key).text or "").split()]
    except ValueError as exc:
        raise RuntimeContractError(f"S1 support XML has invalid {key}") from exc


def _range_vectors(path: Path, vector_name: str, value_name: str):
    import numpy as np

    result = []
    for vector in (item for item in _xml(path).iter() if _name(item) == vector_name):
        try:
            line = int((_child(vector, "line").text or "").strip())
        except ValueError as exc:
            raise RuntimeContractError("S1 LUT has an invalid line") from exc
        pixels = np.asarray(_values(vector, "pixel", int), dtype="int64")
        values = np.asarray(_values(vector, value_name), dtype="float32")
        if (
            line < 0
            or len(pixels) < 2
            or len(pixels) != len(values)
            or np.any(pixels < 0)
            or np.any(np.diff(pixels) <= 0)
        ):
            raise RuntimeContractError(f"invalid S1 {vector_name} grid")
        if np.any(~np.isfinite(values)) or np.any(values < 0):
            raise RuntimeContractError(f"invalid S1 {value_name} values")
        if value_name == "sigmaNought" and np.any(values == 0):
            raise RuntimeContractError("S1 calibration divisor must be positive")
        result.append((line, pixels, values))
    if len(result) < 2 or any(a[0] >= b[0] for a, b in zip(result, result[1:], strict=False)):
        raise RuntimeContractError(f"S1 {vector_name} vectors are incomplete or unsorted")
    return result


def _azimuth_vectors(path: Path):
    import numpy as np

    result = []
    for element in (item for item in _xml(path).iter() if _name(item) == "noiseAzimuthVector"):
        try:
            bounds = tuple(
                int((_child(element, name).text or "").strip())
                for name in (
                    "firstAzimuthLine",
                    "lastAzimuthLine",
                    "firstRangeSample",
                    "lastRangeSample",
                )
            )
        except ValueError as exc:
            raise RuntimeContractError("S1 noise azimuth bounds are invalid") from exc
        first_row, last_row, first_col, last_col = bounds
        lines = np.asarray(_values(element, "line", int), dtype="int64")
        values = np.asarray(_values(element, "noiseAzimuthLut"), dtype="float32")
        if (
            min(bounds) < 0
            or first_row > last_row
            or first_col > last_col
            or len(lines) < 2
            or len(lines) != len(values)
            or np.any(np.diff(lines) <= 0)
            or lines[0] > first_row
            or lines[-1] < last_row
            or np.any(~np.isfinite(values))
            or np.any(values < 0)
        ):
            raise RuntimeContractError("S1 noise azimuth grid is invalid")
        for old in result:
            if max(first_row, old[0]) <= min(last_row, old[1]) and max(first_col, old[2]) <= min(
                last_col, old[3]
            ):
                raise RuntimeContractError("S1 noise azimuth blocks overlap")
        result.append((*bounds, lines, values))
    # Older range-only products have no azimuth scaling. An empty declared modern
    # list is incomplete metadata, rather than evidence of a range-only product.
    root = _xml(path)
    if not result and any(_name(item) == "noiseAzimuthVectorList" for item in root.iter()):
        raise RuntimeContractError("S1 noise azimuth list is empty")
    return result


def _interpolate(vectors, rows, columns):
    import numpy as np

    line_grid = np.asarray([item[0] for item in vectors], dtype="float32")
    upper = np.clip(np.searchsorted(line_grid, rows, side="right"), 1, len(vectors) - 1)
    lower = upper - 1
    curves = {
        int(index): np.interp(columns, vectors[int(index)][1], vectors[int(index)][2]).astype(
            "float32"
        )
        for index in np.unique(np.concatenate((lower, upper)))
    }
    low = np.stack([curves[int(index)] for index in lower])
    high = np.stack([curves[int(index)] for index in upper])
    weight = ((rows - line_grid[lower]) / (line_grid[upper] - line_grid[lower]))[:, None]
    return low + (high - low) * weight


def _azimuth_factor(vectors, rows, columns):
    import numpy as np

    if not vectors:
        return np.ones((len(rows), len(columns)), dtype="float32"), np.ones(
            (len(rows), len(columns)), dtype=bool
        )
    factor = np.zeros((len(rows), len(columns)), dtype="float32")
    covered = np.zeros(factor.shape, dtype=bool)
    for first_row, last_row, first_col, last_col, lines, values in vectors:
        row_mask = (rows >= first_row) & (rows <= last_row)
        col_mask = (columns >= first_col) & (columns <= last_col)
        if row_mask.any() and col_mask.any():
            index = np.ix_(row_mask, col_mask)
            factor[index] = np.interp(rows[row_mask], lines, values)[:, None]
            covered[index] = True
    return factor, covered


def _metadata(path: Path) -> dict[str, Any]:
    by_name: dict[str, list[str]] = {}
    for element in _xml(path).iter():
        text = (element.text or "").strip()
        if text:
            by_name.setdefault(_name(element), []).append(text)
    try:
        noise = by_name["thermalNoiseCorrectionPerformed"]
        if len(noise) != 1 or noise[0].lower() not in {"true", "false"}:
            raise ValueError("invalid thermal correction state")
        metadata = {
            "width": int(by_name["numberOfSamples"][0]),
            "height": int(by_name["numberOfLines"][0]),
            "noise_applied": noise[0].lower() == "true",
            "pixel_value": by_name["pixelValue"][0].lower(),
        }
        if (
            metadata["width"] < 1
            or metadata["height"] < 1
            or metadata["width"] * metadata["height"] > 600_000_000
        ):
            raise ValueError("invalid dimensions")
        return metadata
    except (KeyError, ValueError) as exc:
        raise RuntimeContractError("S1 annotation lacks valid image metadata") from exc


def _header(path: Path) -> tuple[str, ...]:
    headers = [item for item in _xml(path).iter() if _name(item) == "adsHeader"]
    if len(headers) != 1:
        raise RuntimeContractError("S1 support metadata needs one product header")
    return tuple(
        (_child(headers[0], key).text or "").strip().upper()
        for key in ("missionId", "mode", "swath", "polarisation", "startTime", "stopTime")
    )


def validate_s1_inputs(selected: dict[str, Path]) -> dict[str, Any]:
    """Read-only manifest association, metadata, grid and LUT acceptance checks."""
    import numpy as np
    import rasterio

    from geonemo.knowledge.media_georeferencing import resolve_raster_georeferencing

    from ...sentinel.georeferencing import (
        Sentinel1GeoreferencingError,
        _content_links,
        _data_objects,
        _metadata_pointers,
        associate_s1_measurements,
    )

    root = selected["manifest"].parent
    try:
        measurements = [
            selected[f"measurement_{pol}"].relative_to(root).as_posix() for pol in ("vv", "vh")
        ]
        associations = associate_s1_measurements(root, measurements, require_safe_suffix=False)
        associations = {item.measurement_path: item for item in associations}
        manifest = _xml(selected["manifest"])
        objects, metadata, links = (
            _data_objects(manifest),
            _metadata_pointers(manifest),
            _content_links(manifest),
        )
        object_ids = {path: ident for ident, path in objects.items()}
        details = {}
        for pol in ("vv", "vh"):
            measurement = selected[f"measurement_{pol}"].relative_to(root).as_posix()
            association = associations[measurement]
            annotation = selected[f"annotation_{pol}"].relative_to(root).as_posix()
            if annotation != association.annotation_path:
                raise RuntimeContractError("S1 annotation is not linked to its measurement")
            linked_paths = {
                objects[data_id]
                for metadata_id in links[object_ids[measurement]]
                for data_id in metadata[metadata_id]
            }
            headers = {
                _header(selected[f"{role}_{pol}"])
                for role in ("annotation", "calibration", "noise")
            }
            if len(headers) != 1:
                raise RuntimeContractError("S1 support headers identify different product images")
            header = next(iter(headers))
            if (
                header[0] not in {"S1A", "S1B", "S1C"}
                or header[1] != "IW"
                or header[3] != pol.upper()
            ):
                raise RuntimeContractError("S1 detector requires Sentinel-1 IW VV/VH products")
            for role in ("calibration", "noise"):
                if selected[f"{role}_{pol}"].relative_to(root).as_posix() not in linked_paths:
                    raise RuntimeContractError("S1 calibration/noise is not manifest-linked")
            info = _metadata(selected[f"annotation_{pol}"])
            if info["pixel_value"] != "detected":
                raise RuntimeContractError("S1 GRD measurement must contain detected pixels")
            calibration = _range_vectors(
                selected[f"calibration_{pol}"], "calibrationVector", "sigmaNought"
            )
            noise = []
            azimuth = []
            if not info["noise_applied"]:
                noise = _range_vectors(
                    selected[f"noise_{pol}"], "noiseRangeVector", "noiseRangeLut"
                )
                azimuth = _azimuth_vectors(selected[f"noise_{pol}"])
            georef = resolve_raster_georeferencing(
                selected[f"measurement_{pol}"], annotation_path=selected[f"annotation_{pol}"]
            )
            if not georef.supported:
                raise RuntimeContractError("S1 measurement has no authoritative georeferencing")
            with rasterio.open(selected[f"measurement_{pol}"]) as src:
                if src.count != 1 or src.dtypes != ("uint16",):
                    raise RuntimeContractError("S1 measurement must be one uint16 band")
                if (src.width, src.height) != (info["width"], info["height"]):
                    raise RuntimeContractError("S1 measurement and annotation dimensions differ")
                if azimuth:
                    for _, window in src.block_windows(1):
                        rows = np.arange(window.row_off, window.row_off + window.height)
                        columns = np.arange(window.col_off, window.col_off + window.width)
                        _, covered = _azimuth_factor(azimuth, rows, columns)
                        if not covered.all():
                            pixels = src.read(1, window=window, masked=True).filled(0)
                            if np.any((pixels != 0) & ~covered):
                                raise RuntimeContractError(
                                    "S1 noise azimuth blocks do not cover valid pixels"
                                )
            for vectors in (calibration, noise):
                if vectors and (
                    vectors[0][0] > 0
                    or vectors[-1][0] < info["height"] - 1
                    or any(
                        pixels[0] > 0 or pixels[-1] < info["width"] - 1 for _, pixels, _ in vectors
                    )
                ):
                    raise RuntimeContractError("S1 range LUT does not cover the image")
            details[pol] = {
                **info,
                "georef": georef,
                "calibration": calibration,
                "noise": noise,
                "azimuth": azimuth,
                "header": header,
            }
        vv, vh = details["vv"], details["vh"]
        if (vv["width"], vv["height"], vv["header"][:3], vv["header"][4:]) != (
            vh["width"],
            vh["height"],
            vh["header"][:3],
            vh["header"][4:],
        ):
            raise RuntimeContractError("S1 polarization identities or dimensions differ")
        # Compare the authoritative grids themselves. A few transformed samples
        # cannot establish equality of two different nonlinear GCP grids.
        vv_grid, vh_grid = vv["georef"], vh["georef"]
        if vv_grid.transform is not None or vh_grid.transform is not None:
            matching_grid = (
                vv_grid.transform is not None
                and vh_grid.transform is not None
                and np.allclose(vv_grid.transform, vh_grid.transform, rtol=0, atol=1e-8)
            )
        else:
            def points(grid):
                return sorted((p.row, p.col, p.x, p.y, p.z) for p in grid.gcps)

            matching_grid = len(vv_grid.gcps) == len(vh_grid.gcps) and np.allclose(
                points(vv_grid), points(vh_grid), rtol=0, atol=1e-8
            )
        if vv_grid.crs != vh_grid.crs or not matching_grid:
            raise RuntimeContractError("S1 polarization geolocation grids differ")

        from geonemo.knowledge.media_georeferencing import _source_xy

        samples = [
            (0, 0),
            (0, vv["width"] - 1),
            (vv["height"] - 1, 0),
            (vv["height"] - 1, vv["width"] - 1),
            (vv["height"] // 2, vv["width"] // 2),
        ]
        if vv["georef"].crs != vh["georef"].crs or any(
            not np.allclose(
                _source_xy(vv["georef"], row, col),
                _source_xy(vh["georef"], row, col),
                rtol=0,
                atol=1e-8,
            )
            for row, col in samples
        ):
            raise RuntimeContractError("S1 polarization geolocation grids differ")
        return details
    except RuntimeContractError:
        raise
    except (OSError, ValueError, KeyError, Sentinel1GeoreferencingError) as exc:
        raise RuntimeContractError("S1 SAFE associations or metadata are invalid") from exc


def _calibrate(selected: dict[str, Path], polarization: str, destination: Path, info) -> None:
    import numpy as np
    import rasterio

    georef = info["georef"]
    with rasterio.open(selected[f"measurement_{polarization.lower()}"]) as source:
        profile = {
            "driver": "GTiff",
            "width": source.width,
            "height": source.height,
            "count": 1,
            "dtype": "float32",
            "nodata": NODATA_DB,
            "tiled": True,
            "blockxsize": 512,
            "blockysize": 512,
            "compress": "zstd",
            "predictor": 3,
            "BIGTIFF": "YES",
        }
        if georef.transform is not None:
            profile.update(crs=georef.crs, transform=georef.transform)
        with rasterio.open(destination, "w", **profile) as output:
            if georef.gcps:
                output.gcps = (georef.gcps, georef.crs)
            output.update_tags(
                radiometry="Sigma0 dB",
                orbit_refined="false",
                terrain_corrected="false",
                preprocessing_profile=PREPROCESSING,
            )
            for _, window in source.block_windows(1):
                raw = source.read(1, window=window, masked=True)
                dn = raw.astype("float32").filled(0)
                rows = np.arange(window.row_off, window.row_off + window.height, dtype="float32")
                columns = np.arange(window.col_off, window.col_off + window.width, dtype="float32")
                power = np.square(dn, dtype="float32")
                if not info["noise_applied"]:
                    factor, covered = _azimuth_factor(info["azimuth"], rows, columns)
                    if np.any((dn != 0) & ~covered):
                        raise RuntimeContractError("S1 noise azimuth blocks miss valid pixels")
                    power -= _interpolate(info["noise"], rows, columns) * factor
                sigma = np.maximum(power, 1e-10) / np.square(
                    _interpolate(info["calibration"], rows, columns)
                )
                values = (10 * np.log10(np.maximum(sigma, 1e-10))).astype("float32")
                values[(dn == 0) | np.ma.getmaskarray(raw)] = NODATA_DB
                output.write(values, 1, window=window)


def calibrate_grd(selected: dict[str, Path], output_root: Path) -> tuple[Path, Path]:
    info = validate_s1_inputs(selected)
    output_root.mkdir(parents=True, exist_ok=False)
    outputs = {name: output_root / f"{name}_dB.tif" for name in ("VH", "VV")}
    try:
        for polarization in ("VH", "VV"):
            _calibrate(selected, polarization, outputs[polarization], info[polarization.lower()])
    except Exception:
        for path in outputs.values():
            path.unlink(missing_ok=True)
        raise
    return outputs["VH"], outputs["VV"]

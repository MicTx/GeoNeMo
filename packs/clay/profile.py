# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Immutable model and preprocessing identity; no Torch import in Services."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import UTC, datetime

import numpy as np

SOURCE_REVISION = "f14e698f3c237cabf8d28dec669a362d66625381"
CHECKPOINT_SHA256 = "21432069250b9b3f9a65ffd0071c5ad56b793247285ab0604edf7f531d4798d0"
BANDS = ("B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12")
MEAN = (1105, 1355, 1552, 1887, 2422, 2630, 2743, 2785, 2388, 1835)
STD = (1809, 1757, 1888, 1870, 1732, 1697, 1742, 1648, 1470, 1379)
WAVES = (0.493, 0.56, 0.665, 0.704, 0.74, 0.783, 0.842, 0.865, 1.61, 2.19)
SIZE = 256
DIMENSION = 1024
MAX_BATCH = 4
MODEL_NAME = "clay_s2"
PROFILE = {
    "model": "clay-v1.5",
    "source_revision": SOURCE_REVISION,
    "checkpoint_sha256": CHECKPOINT_SHA256,
    "preprocessing_revision": "s2-l2a-safe-10band-v1",
    "bands": BANDS,
    "mean": MEAN,
    "std": STD,
    "wavelengths_micrometers": WAVES,
    "gsd_m": 10,
    "chip_size": SIZE,
    "resampling": "nearest",
    "radiometry": "10000-times-BOA-reflectance-unclipped",
    "time_encoding": "UTC-ISO-week-52-whole-hour-24-sincos",
    "location_encoding": "WGS84-chip-center-lat-lon-sincos",
    "precision": "fp32-no-tf32",
    "output": "raw-cls",
    "dimension": DIMENSION,
}
SPACE_ID = (
    "clay:"
    + hashlib.sha256(
        json.dumps(PROFILE, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
)


def encode_time(value: datetime) -> np.ndarray:
    if value.tzinfo is None:
        raise ValueError("acquisition time must include a timezone")
    value = value.astimezone(UTC)
    week = value.isocalendar().week * 2 * math.pi / 52
    hour = value.hour * 2 * math.pi / 24
    return np.asarray(
        (math.sin(week), math.cos(week), math.sin(hour), math.cos(hour)), dtype=np.float32
    )


def encode_location(latitude: float, longitude: float) -> np.ndarray:
    if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
        raise ValueError("chip center must be valid WGS84 latitude/longitude")
    lat, lon = math.radians(latitude), math.radians(longitude)
    return np.asarray(
        (math.sin(lat), math.cos(lat), math.sin(lon), math.cos(lon)), dtype=np.float32
    )


def validate_batch(pixels: np.ndarray, time: np.ndarray, latlon: np.ndarray) -> None:
    if pixels.ndim != 4 or pixels.shape[1:] != (len(BANDS), SIZE, SIZE):
        raise ValueError("PIXELS must have shape [B,10,256,256]")
    count = pixels.shape[0]
    if not 1 <= count <= MAX_BATCH:
        raise ValueError("Clay batch must contain one through four chips")
    if time.shape != (count, 4) or latlon.shape != (count, 4):
        raise ValueError("TIME and LATLON must have shape [B,4]")
    for array in (pixels, time, latlon):
        if array.dtype != np.float32 or not np.isfinite(array).all():
            raise ValueError("Clay inputs must be finite FP32 tensors")
    for array in (time, latlon):
        pairs = array.reshape(count, 2, 2)
        if not np.allclose(np.square(pairs).sum(axis=2), 1, atol=1e-5):
            raise ValueError("metadata must contain encoded sine/cosine pairs")

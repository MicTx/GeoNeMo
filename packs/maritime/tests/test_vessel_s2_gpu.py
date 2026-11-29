# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline contracts around the CUDA data path; no GPU or production access."""

from __future__ import annotations

import struct
import sys
from types import SimpleNamespace

import pytest

from geonemo.packs.maritime.vessel_detection import runtime_inference
from geonemo.packs.maritime.vessel_detection.runtime_contract import RuntimeContractError
from geonemo.packs.maritime.vessel_detection.runtime_s2_gpu import (
    UnsupportedGpuGrid,
    jpeg2000_codestream,
)


@pytest.mark.parametrize("length_mode", ["ordinary", "extended", "remainder"])
def test_codestream_extraction_keeps_payload_and_skips_metadata(tmp_path, length_mode):
    payload = b"\xff\x4f\xff\x51unchanged encoded pixels\xff\xd9"
    metadata = b"jp2c is text here, not a box"
    prefix = struct.pack(">I4s", len(metadata) + 8, b"xml ") + metadata
    if length_mode == "ordinary":
        header = struct.pack(">I4s", len(payload) + 8, b"jp2c")
    elif length_mode == "extended":
        header = struct.pack(">I4sQ", 1, b"jp2c", len(payload) + 16)
    else:
        header = struct.pack(">I4s", 0, b"jp2c")
    path = tmp_path / "source.jp2"
    content = prefix + header + payload
    path.write_bytes(content)
    assert jpeg2000_codestream(path) == payload
    assert path.read_bytes() == content


@pytest.mark.parametrize(
    "content",
    [
        b"",
        b"short",
        struct.pack(">I4s", 7, b"jp2c"),
        struct.pack(">I4s", 100, b"jp2c"),
        struct.pack(">I4s", 1, b"jp2c"),
        struct.pack(">I4sQ", 1, b"jp2c", 15),
        struct.pack(">I4s", 8, b"xml "),
    ],
)
def test_codestream_rejects_truncated_invalid_and_missing_boxes(tmp_path, content):
    path = tmp_path / "malformed.jp2"
    path.write_bytes(content)
    with pytest.raises(RuntimeContractError, match="codestream"):
        jpeg2000_codestream(path)


@pytest.mark.parametrize("fallback", [False, True])
def test_worker_routes_to_gpu_and_reuses_model_with_compatibility_fallback(
    tmp_path, monkeypatch, fallback
):
    counts = {"initializations": 0, "native": 0, "compatibility": 0, "prepares": 0}
    source = tmp_path / "source.tif"
    aligned = tmp_path / "aligned.tif"
    references = []

    class Model:
        def __init__(self):
            counts["initializations"] += 1

        def predict_native(self, request, assets):
            counts["native"] += 1
            if fallback:
                raise UnsupportedGpuGrid("different valid CRS")
            return []

        def predict(self, inputs):
            assert inputs == {"B02": aligned}
            counts["compatibility"] += 1
            return []

    def prepare(*args):
        counts["prepares"] += 1
        return {"B02": aligned}, {}

    class Reference:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    def open_reference(path):
        references.append(path)
        return Reference()

    monkeypatch.setitem(
        sys.modules,
        "geonemo.packs.maritime.vessel_detection.runtime_s2_model",
        SimpleNamespace(InitializedS2Model=Model),
    )
    monkeypatch.setattr(
        "geonemo.packs.maritime.vessel_detection.runtime_preprocessing.select_s2_assets",
        lambda *_: {"B02": source},
    )
    monkeypatch.setattr(runtime_inference, "prepare_s2_inputs", prepare)
    monkeypatch.setattr(runtime_inference, "wgs84_points", lambda *_: [])
    monkeypatch.setattr("rasterio.open", open_reference)
    runtime_inference._initialized_s2_model.cache_clear()
    try:
        for _ in range(2):
            assert runtime_inference._infer_s2(None, {}, tmp_path) == ([], [])
        assert counts == {
            "initializations": 1,
            "native": 2,
            "compatibility": 2 if fallback else 0,
            "prepares": 2 if fallback else 0,
        }
        assert references == [aligned if fallback else source] * 2
    finally:
        runtime_inference._initialized_s2_model.cache_clear()


def test_failed_gpu_decode_is_not_silently_retried_on_cpu(tmp_path, monkeypatch):
    class Model:
        def predict_native(self, *args):
            raise RuntimeContractError("CUDA JPEG2000 decoding failed")

    monkeypatch.setattr(runtime_inference, "_initialized_s2_model", lambda: Model())
    with pytest.raises(RuntimeContractError, match="decoding failed"):
        runtime_inference._infer_s2(None, {}, tmp_path)

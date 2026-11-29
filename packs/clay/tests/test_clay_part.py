# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the Clay pack registers with core (moved from core/tests/test_parts.py)."""

from __future__ import annotations

import pytest

from geonemo.core import parts


def test_the_clay_part_registers_its_adapter_and_retrieval_model(monkeypatch):
    monkeypatch.setenv(parts.PARTS_ENV, "geonemo.packs.clay.part")
    registry = parts.load_parts()
    assert set(registry.embedding_adapters) == {"clay-triton"}
    assert set(registry.retrieval_models) == {"clay"}


def test_clay_chips_need_the_sentinel_input_type(monkeypatch):
    from geonemo.packs.clay import preparation

    monkeypatch.setenv(parts.PARTS_ENV, "geonemo.packs.sentinel.part")
    assert set(parts.environment_parts().input_types) == {"sentinel2"}
    monkeypatch.setenv(parts.PARTS_ENV, "geonemo.packs.clay.part")
    with pytest.raises(ValueError, match="sentinel2 input type"):
        preparation.center_grid(object())


def test_clay_chips_use_the_runtime_parts_over_the_environment(monkeypatch):
    from geonemo.packs.clay import preparation

    monkeypatch.setenv(parts.PARTS_ENV, "geonemo.packs.clay.part")
    with_sentinel = parts.load_parts(("geonemo.packs.sentinel.part",))
    assert preparation._sentinel2(with_sentinel).center_grid


def test_the_clay_adapter_owns_its_availability_and_gpu_identity(monkeypatch):
    from types import SimpleNamespace

    from geonemo.packs.clay import part as clay_part
    from geonemo.packs.clay.adapter import ClayEmbeddingAdapter

    assert ClayEmbeddingAdapter.unavailable_reason(SimpleNamespace(clay_enabled=True)) is None
    assert "not enabled" in ClayEmbeddingAdapter.unavailable_reason(
        SimpleNamespace(clay_enabled=False)
    )
    runtime = SimpleNamespace(
        embedding_service=SimpleNamespace(),
        gpu_control=object(),
        settings=SimpleNamespace(clay_gpu_uuid="GPU-clay"),
    )
    clay_part.attach_gpu_identity(runtime)
    assert runtime.embedding_service.gpu_uuids == {"clay-triton": "GPU-clay"}

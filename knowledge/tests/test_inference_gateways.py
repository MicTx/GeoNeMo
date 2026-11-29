# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The operator's registered gateways and their protocol adapters."""

from __future__ import annotations

import pytest
import yaml

from geonemo.core.access.store import MemoryAccessStore
from geonemo.knowledge.inference_gateways import (
    InferenceGateways,
    OpenAICompatibleAdapter,
    TritonV2Adapter,
    load_adapters,
)


class _Access:
    store = MemoryAccessStore()


def test_protocol_adapters_are_the_toolkits_own_and_installed_plugins_are_ignored(
    tmp_path, monkeypatch
):
    # An installed package cannot add a gateway protocol: nothing is auto-loaded (R4).
    installed = tmp_path / "site" / "rogue-1.0.dist-info"
    installed.mkdir(parents=True)
    (installed / "METADATA").write_text("Metadata-Version: 2.1\nName: rogue\nVersion: 1.0\n")
    (installed / "entry_points.txt").write_text(
        "[geonemo_services.inference_adapters]\nrogue = rogue_adapter:factory\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path / "site"))
    adapters = load_adapters()
    assert set(adapters) == {"openai-compatible", "triton-v2"}
    assert isinstance(adapters["openai-compatible"], OpenAICompatibleAdapter)
    assert isinstance(adapters["triton-v2"], TritonV2Adapter)

    path = tmp_path / "gateways.yaml"
    gateway = {"id": "rogue", "name": "Rogue", "base_url": "https://rogue.test/v1"}
    path.write_text(yaml.safe_dump({"gateways": [gateway | {"protocol": "rogue"}]}))
    with pytest.raises(ValueError, match="not registered"):
        InferenceGateways.from_file(_Access(), path)

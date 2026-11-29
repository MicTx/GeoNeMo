# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The deployment's embedding profiles compose the Clay and Nemotron retrieval models.

deploy/configs/embedding-models.yaml needs the Clay, Nemotron and Sentinel packs (Clay's
profile embeds Sentinel-2 inputs); without one of them this check is skipped. Moved from the
toolkit's retrieval composition tests.
"""

from pathlib import Path
from types import SimpleNamespace

import pytest

from geonemo.knowledge.embedding_models import load_profiles
from geonemo.knowledge.embedding_retrieval.artifacts import FilesystemArtifacts
from geonemo.knowledge.embedding_retrieval.composition import create_model_host
from geonemo.knowledge.embedding_retrieval.exact import ExactIndex
from geonemo.knowledge.embedding_retrieval.pipeline import Budget
from geonemo.knowledge.embedding_retrieval.registry import MemoryRegistry
from geonemo.knowledge.embedding_service import EmbeddingService
from test_embedding_profiles import system as provider_system

for part in ("geonemo.packs.clay", "geonemo.packs.nemotron", "geonemo.packs.sentinel"):
    pytest.importorskip(part, reason="the deployment's embedding profiles need this pack")

system = provider_system


def test_multiple_clay_preparations_keep_existing_space_and_share_provider(system, tmp_path):
    profiles = load_profiles(
        Path(__file__).resolve().parents[2] / "deploy/configs/embedding-models.yaml"
    )
    runtime = SimpleNamespace(
        embedding_service=EmbeddingService(system.inference, profiles),
        repository=None,
        catalog_for_collection=lambda _: None,
    )
    original = [{"crs": "EPSG:32610", "transform": [10, 0, 750000, 0, -10, 4150000]}]
    batch = [
        {"crs": "EPSG:32610", "transform": [10, 0, 550000 + 2560 * i, 0, -10, 4150000]}
        for i in range(8)
    ]

    def host(grid_sets, budget=Budget()):
        return create_model_host(
            runtime,
            MemoryRegistry(),
            FilesystemArtifacts(tmp_path),
            ExactIndex(),
            authorize=lambda *_: None,
            catalog_allowed=lambda *_: False,
            gkb_allowed=lambda _: False,
            clay_profile_id="clay-s2",
            nemotron_profile_id="nemotron-vl",
            clay_grid_sets=grid_sets,
            budget=budget,
        )

    initial = host([original])
    with pytest.raises(ValueError, match="preparation budget"):
        host([original, batch])
    expanded = host([original, batch], Budget(prepared_bytes=32 * 1024 * 1024))
    assert set(initial.spaces) < set(expanded.spaces)
    assert len(expanded.spaces) == 3
    bindings = expanded.service.execution_grant.__self__
    assert set(bindings.profiles_by_space.values()) == {"clay-s2", "nemotron-vl"}
    assert sum(p == "clay-s2" for p in bindings.profiles_by_space.values()) == 2
    with pytest.raises(ValueError, match="duplicate"):
        host([original, original])

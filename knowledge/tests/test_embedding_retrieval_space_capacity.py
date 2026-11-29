# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Archival identity isolation does not increase the per-request search budget."""

from types import SimpleNamespace

import pytest

from geonemo.knowledge.embedding_retrieval.artifacts import FilesystemArtifacts
from geonemo.knowledge.embedding_retrieval.composition import create_model_host
from geonemo.knowledge.embedding_retrieval.deployment import ExternalSpaceConfig
from geonemo.knowledge.embedding_retrieval.exact import ExactIndex
from geonemo.knowledge.embedding_retrieval.registry import MemoryRegistry
from geonemo.knowledge.embedding_retrieval.retrieval import RetrievalProfile


@pytest.mark.parametrize("count", [9, 64, 65])
def test_isolated_archive_capacity_preserves_eight_channel_limit(tmp_path, count):
    external = [
        ExternalSpaceConfig(
            model="historical-producer",
            dataset_revision=f"{i:064x}",
            preparation_revision="sha256:" + "a" * 64,
            preparation_json='{"snapshot":' + str(i) + "}",
            dimension=2,
            output="stored-original",
        ).contracts()
        for i in range(count)
    ]

    def compose():
        return create_model_host(
            SimpleNamespace(
                embedding_service=SimpleNamespace(store=None),
                catalog_for_collection=lambda _: None,
                repository=None,
            ),
            MemoryRegistry(),
            FilesystemArtifacts(tmp_path / "originals"),
            ExactIndex(),
            authorize=lambda *_: None,
            catalog_allowed=lambda *_: False,
            gkb_allowed=lambda *_: False,
            external_contracts=external,
        )

    if count > 64:
        with pytest.raises(ValueError, match="one to 64"):
            compose()
        return
    host = compose()
    assert len(host.spaces) == len(host.service.profiles) == count
    assert all(len(profile.spaces) == 1 for profile in host.service.profiles.values())
    assert all(
        space.compatibility.startswith("producer-snapshot:") for space in host.spaces.values()
    )
    with pytest.raises(ValueError, match="one to eight"):
        RetrievalProfile(tuple(host.spaces))

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Model composition checks its arguments before it composes any model.

The model packs test their own composition; the deployment's tests compose the configured
profiles.
"""

from types import SimpleNamespace

import pytest

from geonemo.knowledge.embedding_retrieval.artifacts import FilesystemArtifacts
from geonemo.knowledge.embedding_retrieval.composition import create_model_host
from geonemo.knowledge.embedding_retrieval.exact import ExactIndex
from geonemo.knowledge.embedding_retrieval.registry import MemoryRegistry
from test_embedding_retrieval_deployment import fake_part as fake_part_fixture

fake_part = fake_part_fixture


def test_a_models_arguments_are_checked_before_composition(fake_part, tmp_path):
    # Each model's pack checks its own arguments (decision P133), here the fake pack's
    # (design section 2.7), before the composition reads a profile or enables a model.
    with pytest.raises(ValueError, match="a fake window requires an enabled fake profile"):
        create_model_host(
            SimpleNamespace(parts=fake_part, embedding_service=None),
            MemoryRegistry(),
            FilesystemArtifacts(tmp_path),
            ExactIndex(),
            authorize=lambda *_: None,
            catalog_allowed=lambda *_: False,
            gkb_allowed=lambda _: False,
            fake_window=64,
        )

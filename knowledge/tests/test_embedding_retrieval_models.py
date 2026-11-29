# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private admission feeds the shared lifecycle, with offline transports.

The model packs test their own codecs against the same lifecycle.
"""

from dataclasses import replace

import pytest

from geonemo.knowledge.embedding_retrieval.contracts import (
    EmbeddingSpace,
    Recipe,
    RetrievalError,
)
from geonemo.knowledge.embedding_retrieval.providers import ProviderBindings
from test_embedding_profiles import connection
from test_embedding_profiles import system as provider_system

# A model-neutral input recipe for the fixture model's profile.
FIXTURE_SCHEMA = "fixture-model-input-v1"

system = provider_system


def configured(system):
    recipe = Recipe(
        "fixture-inputs",
        "codec-v1",
        FIXTURE_SCHEMA,
        FIXTURE_SCHEMA,
        media_types=("text/plain", "image/png"),
    )
    space = EmbeddingSpace("canonical/model", "1", recipe.id, 3)
    bindings = ProviderBindings(system.embedding, {space.id: "demo"})
    connection_id = connection(system)
    setup = bindings.setups.save(
        system.alice,
        {"name": "Remote", "embedding": {"profile_id": "demo", "connection_id": connection_id}},
    )
    grant = bindings.grant(system.alice, setup["id"], space)
    return recipe, space, bindings, grant, connection_id


def test_revocation_stops_encoding_but_does_not_require_keys_for_indexing(system):
    _, space, bindings, grant, connection_id = configured(system)
    system.inference.rotate(system.alice, connection_id, "rotated")
    with pytest.raises(RetrievalError, match="renewed admission"):
        with bindings.admission(grant, space.id, "encode"):
            pytest.fail("revoked execution was admitted")
    with bindings.admission(grant, space.id, "index"):
        assert not system.secrets.reads
    with pytest.raises(RetrievalError, match="invocation admission"):
        bindings.bound(space)


def test_revoked_execution_grant_cannot_be_reenabled_by_resubmission(system):
    _, space, bindings, grant, _ = configured(system)
    row = bindings.store.get("retrieval_execution", grant)
    bindings.store.put("retrieval_execution", grant, row | {"enabled": False})
    assert bindings.grant(system.alice, row["setup_id"], space) == grant
    with pytest.raises(RetrievalError, match="unavailable"):
        with bindings.admission(grant, space.id, "index"):
            pytest.fail("revoked grant was admitted")


def test_equal_dimensions_do_not_authorize_a_different_model(system):
    _, space, bindings, grant, _ = configured(system)
    different = replace(space, model="different/model")
    bindings.profiles_by_space[different.id] = "demo"
    setup_id = bindings.store.get("retrieval_execution", grant)["setup_id"]
    with pytest.raises(RetrievalError, match="provider contract differs"):
        bindings.grant(system.alice, setup_id, different)
    assert not system.requests

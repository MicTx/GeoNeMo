# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hosted keys are explicit operator configuration, never remote-user fallbacks."""

import pytest
from fastapi import HTTPException

from test_embedding_profiles import connection, profile
from test_embedding_profiles import system as system


def hosted(system, monkeypatch):
    gateway = system.inference.gateways["local"]
    system.inference.gateways["local"] = gateway.model_copy(update={"authentication": "bearer"})
    system.embedding.profiles["hosted"] = profile(
        id="hosted", gateway_id="local", service_credential_env="GEONEMO_TEST_HOSTED_KEY"
    )
    monkeypatch.setenv("GEONEMO_TEST_HOSTED_KEY", "operator-owned-key")
    return system.embedding.resolve(system.alice, {"profile_id": "hosted"})


def test_hosted_model_needs_no_owned_connection_and_rereads_operator_key(system, monkeypatch):
    bound = hosted(system, monkeypatch)
    assert not system.secrets.reads
    bound.embed_text(["one"])
    assert system.requests[-1].headers["authorization"] == "Bearer operator-owned-key"
    monkeypatch.setenv("GEONEMO_TEST_HOSTED_KEY", "rotated-hosted-key")
    bound.embed_text(["two"])
    assert system.requests[-1].headers["authorization"] == "Bearer rotated-hosted-key"
    monkeypatch.delenv("GEONEMO_TEST_HOSTED_KEY")
    with pytest.raises(HTTPException, match="503"):
        bound.embed_text(["must not send"])
    assert len(system.requests) == 2 and not system.secrets.reads


def test_hosted_key_cannot_follow_a_changed_gateway_or_replace_private_admission(
    system, monkeypatch
):
    bound = hosted(system, monkeypatch)
    gateway = system.inference.gateways["local"]
    system.inference.gateways["local"] = gateway.model_copy(
        update={"base_url": "https://elsewhere.test"}
    )
    with pytest.raises(HTTPException, match="409"):
        bound.embed_text(["must not send"])
    assert not system.requests
    conn = connection(system)
    own = system.embedding.resolve(system.alice, {"profile_id": "hosted", "connection_id": conn})
    own.embed_text(["private destination"])
    assert system.requests[-1].headers["authorization"] == "Bearer owned-key"
    row = system.store.get("connection", conn)
    row["disabled"] = True
    system.store.put("connection", conn, row)
    with pytest.raises(HTTPException, match="409"):
        own.embed_text(["must not fall back"])
    assert len(system.requests) == 1

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared production canary validates originals and fails without hiding unavailable work."""

import hashlib
import importlib.util
import struct
from pathlib import Path
from types import SimpleNamespace as N

import pytest

from geonemo.client.errors import ServicesClientError
from geonemo.client.retrieval import RetrievalArtifact, RetrievalContracts, RetrievalSource
from geonemo.knowledge.embedding_retrieval.contracts import EmbeddingSpace, Recipe
from geonemo.knowledge.embedding_retrieval.service import RetrievalService

SPEC = importlib.util.spec_from_file_location(
    "clay_canary",
    Path(__file__).resolve().parents[3] / "packs/clay/scripts/canary-production-clay.py",
)
canary = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(canary)


@pytest.mark.parametrize(
    "fault", [None, "checkpoint", "dimension", "disabled", "grids", "ambiguous"]
)
def test_model_selection_uses_public_retrieval_contract(fault):
    recipe = Recipe(
        "clay-safe",
        "package",
        "safe",
        "tensor",
        parameters_json='{"grids": [{}]}' if fault == "grids" else '{"grids": []}',
    )
    space = EmbeddingSpace(
        "clay-v1.5",
        "wrong-checkpoint" if fault == "checkpoint" else canary.CHECKPOINT,
        recipe.id,
        512 if fault == "dimension" else 1024,
    )
    service = RetrievalService(
        None,
        N(sources={}),
        {recipe.id: recipe},
        {space.id: space},
        {},
        authorize=lambda *_: None,
        execution_grant=lambda *_: None,
        encoding_spaces=set() if fault == "disabled" else {space.id},
        execution_profiles={space.id: "clay-s2"},
    )
    # Serialize the real server contract through the SDK response model: a hand-
    # authored response could silently preserve an obsolete checkpoint field.
    contracts = RetrievalContracts.model_validate(service.contracts())
    if fault == "ambiguous":
        contracts.spaces.append(dict(contracts.spaces[0], id="another-space"))
    if fault is not None:
        with pytest.raises(RuntimeError, match="configured_clay_contract"):
            canary.model_space(contracts)
    else:
        assert canary.model_space(contracts)["id"] == space.id


def original():
    values = [0.1] * 1024
    return RetrievalArtifact(
        artifact_id="artifact",
        representation_id="representation",
        recipe_id="recipe",
        space_id="space",
        source=RetrievalSource(
            authority="catalog", source_id="scene", revision="revision", media_type="image/tiff"
        ),
        locator={},
        values=values,
        dtype="float32",
        vector_digest=hashlib.sha256(struct.pack("<1024f", *values)).hexdigest(),
    )


@pytest.mark.parametrize("fault", ["dimension", "finite", "checksum", "source"])
def test_canary_rejects_wrong_original_or_source(fault):
    value = original()
    source = value.source
    if fault == "dimension":
        value = value.model_copy(update={"values": value.values[:-1]})
    elif fault == "finite":
        value = value.model_copy(update={"values": [float("nan")] * 1024})
    elif fault == "checksum":
        value = value.model_copy(update={"vector_digest": "0" * 64})
    else:
        source = source.model_copy(update={"revision": "different"})
    with pytest.raises(RuntimeError):
        canary.validate_original(value, dimension=1024, source=source)


def test_canary_original_checksum_and_unchanged_source_pass():
    value = original()
    assert (
        canary.validate_original(value, dimension=1024, source=value.source) == value.vector_digest
    )


def test_completed_originals_keep_persisted_stage_without_claiming_index_completion():
    job = N(id="job", state="completed", stage="persisted", error=None, artifact_ids=["artifact"])
    assert canary.wait_originals(None, "corpus", job, 100).stage == "persisted"


@pytest.mark.parametrize("state", ["failed", "cancelled", "paused"])
def test_failure_is_not_hidden_by_a_retained_original(state):
    with pytest.raises(RuntimeError, match="model_job_failed"):
        canary.wait_originals(
            None, "corpus", N(state=state, error=None, artifact_ids=["artifact"]), 100
        )


@pytest.mark.parametrize("artifact_ids", [[], ["retained"]])
def test_timeout_pauses_shared_job_without_deleting_originals(monkeypatch, artifact_ids):
    calls = []
    client = N(retrieval=N(action=lambda *args: calls.append(args)))
    monkeypatch.setattr(canary.time, "monotonic", lambda: 101)
    with pytest.raises(RuntimeError, match="model_timeout_paused"):
        canary.wait_originals(
            client,
            "corpus",
            N(id="job", state="running", error=None, artifact_ids=artifact_ids),
            100,
        )
    assert calls[0][:2] == ("corpus", "job") and calls[0][2].action == "pause"


def test_provider_details_never_enter_failure_evidence():
    for exc in (
        RuntimeError("private-key-and-payload"),
        ServicesClientError("private-key-and-payload", status_code=502),
    ):
        report = canary.failure_report(exc)
        assert report["check"] == "unexpected_failure"
        assert "private-key" not in str(report)
    assert report["http_status"] == 502

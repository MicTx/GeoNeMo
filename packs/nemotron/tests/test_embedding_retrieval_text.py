# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact bounded text windows extend preparation without changing model transport."""

import hashlib
import json
from contextlib import nullcontext
from dataclasses import replace

import pytest

from geonemo.knowledge.embedding_retrieval.contracts import (
    EmbeddingSpace,
    RetrievalError,
    SourceRevision,
    canonical,
)
from geonemo.knowledge.embedding_retrieval.deployment import DeploymentConfig
from geonemo.knowledge.embedding_retrieval.query import QueryEncoder
from geonemo.packs.nemotron.retrieval import NEMOTRON_SCHEMA
from geonemo.packs.nemotron.text import NemotronTextChunks, text_chunk_recipe


def source(content, *, media_type="text/markdown", authority="gkb"):
    return SourceRevision(
        authority, "text-fixture", hashlib.sha256(content).hexdigest(), media_type
    )


@pytest.mark.parametrize("media_type", ["text/plain", "text/markdown"])
@pytest.mark.parametrize("text", ["  # Exact\n" * 19, "é🌊岸\n " * 40])
def test_text_chunks_reconstruct_source_and_both_offset_units(text, media_type):
    content, recipe = text.encode(), text_chunk_recipe(64)
    revision = source(content, media_type=media_type)
    preparer = NemotronTextChunks()
    inputs = list(preparer.prepare(revision, content, recipe))
    assert b"".join(item.value for item in inputs) == content
    assert inputs == list(preparer.prepare(revision, content, recipe))
    assert len(inputs) == (len(text) + 63) // 64
    for ordinal, item in enumerate(inputs):
        locator = json.loads(item.representation.locator_json)
        start, end = ordinal * 64, min((ordinal + 1) * 64, len(text))
        assert locator == {
            "modality": "text",
            "start": start,
            "end": end,
            "offset_unit": "unicode-code-point",
            "byte_start": len(text[:start].encode()),
            "byte_end": len(text[:end].encode()),
            "byte_encoding": "utf-8",
        }
        assert content[locator["byte_start"] : locator["byte_end"]] == item.value
        assert text[start:end].encode() == item.value
        assert item.representation.source == revision
        assert item.representation.recipe_id == recipe.id
        assert item.representation.schema == NEMOTRON_SCHEMA
        assert item.representation.content_digest == hashlib.sha256(item.value).hexdigest()


@pytest.mark.parametrize("content", [b"", b"\xff"])
def test_invalid_text_is_rejected(content):
    with pytest.raises((RetrievalError, UnicodeDecodeError)):
        list(NemotronTextChunks().prepare(source(content), content, text_chunk_recipe(64)))


@pytest.mark.parametrize("kind", ["members", "bytes"])
def test_limits_reject_before_yielding_any_partial_document(kind):
    content = ("🌊" * 129).encode()
    preparer = NemotronTextChunks(
        max_members=2 if kind == "members" else 256,
        max_bytes=len(content) - 1 if kind == "bytes" else len(content),
    )
    with pytest.raises(RetrievalError, match="budget"):
        next(preparer.prepare(source(content), content, text_chunk_recipe(64)))


def test_exact_member_and_byte_budget_is_accepted():
    content = ("🌊" * 128).encode()
    inputs = list(
        NemotronTextChunks(max_members=2, max_bytes=len(content)).prepare(
            source(content), content, text_chunk_recipe(64)
        )
    )
    assert len(inputs) == 2 and sum(len(item.value) for item in inputs) == len(content)


@pytest.mark.parametrize("chars", [None, True, 63, 16385, 64.0])
def test_invalid_chunk_configuration_is_rejected(chars):
    with pytest.raises(ValueError, match="Unicode"):
        text_chunk_recipe(chars)


def test_text_chunk_configuration_is_opt_in_and_requires_enabled_encoder(tmp_path):
    # Moved from knowledge's deployment tests, which configure a fake model (P141). An
    # import-only space stands in for another model, so this needs no other pack.
    settings = {
        "milvus_uri": "http://offline.invalid:19530",
        "artifact_root": tmp_path,
        "collections": ["imagery"],
        "external_spaces": [
            {
                "model": "producer",
                "weights_sha256": "b" * 64,
                "preparation_revision": "c" * 40,
                "preparation_json": "{}",
                "dimension": 8,
                "output": "pooled",
            }
        ],
    }
    assert DeploymentConfig(**settings).nemotron_text_chunk_chars is None
    with pytest.raises(ValueError, match="text chunks require"):
        DeploymentConfig(**settings, nemotron_text_chunk_chars=64)
    enabled = DeploymentConfig(
        **settings, nemotron_profile_id="nemotron-vl", nemotron_text_chunk_chars=64
    )
    assert enabled.model_arguments()["nemotron_text_chunk_chars"] == 64


@pytest.mark.parametrize("chars", [63, 16385, True, "64"])
def test_text_chunk_configuration_is_bounded_and_strict(tmp_path, chars):
    with pytest.raises(ValueError, match="nemotron_text_chunk_chars"):
        DeploymentConfig(
            milvus_uri="http://offline.invalid:19530",
            artifact_root=tmp_path,
            collections=["imagery"],
            nemotron_profile_id="nemotron-vl",
            nemotron_text_chunk_chars=chars,
        )


@pytest.mark.parametrize("change", ["policy", "schema", "package", "media"])
def test_unqualified_preparation_contract_is_rejected(change):
    content, recipe = b"real source bytes", text_chunk_recipe(64)
    revision = source(content)
    if change == "policy":
        recipe = replace(recipe, parameters_json=canonical({"max_chars": 64, "overlap": 1}))
    elif change == "schema":
        recipe = replace(recipe, output_schema="different-schema")
    elif change == "package":
        recipe = replace(recipe, package_digest="unqualified")
    else:
        revision = replace(revision, media_type="image/png")
    with pytest.raises(RetrievalError, match="contract"):
        list(NemotronTextChunks().prepare(revision, content, recipe))


def test_changed_window_size_changes_recipe_space_and_representation_identity():
    content = b"source text " * 20
    preparer = NemotronTextChunks()
    recipes = [text_chunk_recipe(size) for size in (64, 128)]
    spaces = [EmbeddingSpace("nemotron", "v2", recipe.id, 2048) for recipe in recipes]
    inputs = [list(preparer.prepare(source(content), content, recipe)) for recipe in recipes]
    assert recipes[0].id != recipes[1].id and spaces[0].id != spaces[1].id
    assert inputs[0][0].representation.id != inputs[1][0].representation.id


def test_query_encoder_preserves_one_whole_input_even_beyond_document_window():
    recipe = text_chunk_recipe(64)
    space = EmbeddingSpace("nemotron", "v2", recipe.id, 2048)
    encoder = QueryEncoder(
        {recipe.id: recipe},
        {recipe.preparer: NemotronTextChunks(max_members=1)},
        {},
        admit=lambda *args: nullcontext(),
    )
    # validate() requires a registered encoder, but preparation itself invokes none.
    encoder.encoders[space.id] = object()
    content = ("🌊 # whole query\n" * 20).encode()
    (item,) = encoder.prepare(content, space, "admitted-query")
    assert item.value == content
    locator = json.loads(item.representation.locator_json)
    assert locator["start"] == locator["byte_start"] == 0
    assert locator["end"] == len(content.decode()) and locator["byte_end"] == len(content)


def test_query_model_byte_limit_applies_before_yielding():
    content = b"q" * 65537
    with pytest.raises(RetrievalError, match="query"):
        next(
            NemotronTextChunks().prepare(
                source(content, authority="query"), content, text_chunk_recipe(64)
            )
        )

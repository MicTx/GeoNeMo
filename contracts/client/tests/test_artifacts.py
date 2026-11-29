# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from geonemo.client import (
    ArtifactDraft,
    EvidenceRef,
    KnowledgeArtifact,
    Measure,
    Source,
    UnsafeArtifactIdentifierError,
    content_hash,
    draft_from_dict,
    normalize_markdown,
    stable_artifact_id,
)
from geonemo.client.gkb import idempotency_key_for, validate_idempotency_key


def draft(**overrides) -> ArtifactDraft:
    values = {
        "artifact_id": "gkb_01J00000000000000000000000",
        "kind": "observation",
        "title": "Shoreline shifted inland",
        "summary": "The later shoreline is inland of the earlier observation.",
        "source": Source("shoreline-change", "1.0"),
        "confidence": 0.72,
        "finding": "The visible boundary shifted in the western AOI.",
        "evidence": [EvidenceRef("s3://imagery/a.tif", role="earlier")],
        "limitations": ["Tide state was not verified."],
        "project_id": "coast",
        "created_at": datetime(2026, 7, 24, 12, 0, tzinfo=UTC),
        "geometry": {
            "type": "Polygon",
            "coordinates": [[[0, 0], [2, 0], [2, 2], [0, 0]]],
        },
        "measures": {"retreat": Measure(18.4, "m", "transect_median")},
        "extensions": {"future.example/v1": {"unknown_field": [1, 2, 3]}},
    }
    values.update(overrides)
    return ArtifactDraft(**values)


def test_render_parse_preserves_canonical_identity_across_line_endings():
    artifact = KnowledgeArtifact.from_draft(draft())
    reparsed = KnowledgeArtifact.parse(artifact.markdown.replace("\n", "\r\n"))

    assert reparsed == artifact
    assert artifact.content_hash == content_hash(artifact.markdown)
    assert artifact.metadata["measures"]["retreat"] == {
        "value": 18.4,
        "unit": "m",
        "method": "transect_median",
    }
    assert artifact.metadata["extensions"]["future.example/v1"] == {"unknown_field": [1, 2, 3]}
    assert artifact.markdown.endswith("\n")


def test_normalize_markdown_changes_only_newlines_and_trailing_space_boundary():
    assert normalize_markdown("alpha\r\nbeta\r\n\r\n") == "alpha\nbeta\n"
    assert content_hash("alpha\r\n") == content_hash("alpha\n\n")


def test_stable_id_is_deterministic_safe_and_scope_sensitive():
    first = stable_artifact_id("coast:2026-07-24")
    assert first == stable_artifact_id("coast:2026-07-24")
    assert first != stable_artifact_id("coast:2026-07-25")
    assert first.startswith("gkb_")
    assert len(first) == 30


def test_draft_from_dict_accepts_api_shorthand_and_validates_at_render():
    parsed = draft_from_dict(
        {
            "artifact_id": "gkb_01J00000000000000000000001",
            "kind": "inference",
            "title": "A finding",
            "summary": "A summary",
            "source": "portable-skill",
            "confidence": 0.5,
            "finding": "A result",
            "evidence": ["https://example.test/source"],
            "created_at": "2026-07-24T12:00:00Z",
        }
    )

    artifact = parsed.to_artifact()
    assert artifact.metadata["source"] == {"name": "portable-skill"}
    assert artifact.metadata["evidence"] == [{"uri": "https://example.test/source"}]


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"finding": ""}, "finding must be non-empty"),
        ({"confidence": 1.1}, "confidence must be between 0 and 1"),
        ({"title": "two\nlines"}, "title must be a single line"),
        ({"project_id": "../escape"}, "filename-safe identifier"),
        (
            {"valid_time": {"from": "2026-07-25T00:00:00Z", "to": "2026-07-24T00:00:00Z"}},
            "must not precede",
        ),
    ],
)
def test_draft_rejects_invalid_canonical_contract(override, message):
    with pytest.raises((ValueError, UnsafeArtifactIdentifierError), match=message):
        KnowledgeArtifact.from_draft(draft(**override))


def test_raw_artifact_rejects_identity_and_required_body_failures():
    artifact = KnowledgeArtifact.from_draft(draft())

    with pytest.raises(ValueError, match="body title must match"):
        KnowledgeArtifact.parse(artifact.markdown.replace("# Shoreline", "# Different", 1))
    with pytest.raises(ValueError, match="artifact body missing"):
        KnowledgeArtifact.parse(artifact.markdown.replace("## Evidence", "## Sources"))


def test_content_hash_drives_default_idempotency_key():
    artifact = KnowledgeArtifact.from_draft(draft())
    assert idempotency_key_for(artifact) == f"gkb-artifact:{artifact.content_hash}"
    assert idempotency_key_for(artifact, supplied="skill-run:42") == "skill-run:42"


@pytest.mark.parametrize(
    "value",
    ["", " leading", "trailing ", "contains space", "line\nbreak", "x" * 257],
)
def test_idempotency_keys_are_bounded_visible_ascii(value):
    with pytest.raises(ValueError, match="visible ASCII"):
        validate_idempotency_key(value)

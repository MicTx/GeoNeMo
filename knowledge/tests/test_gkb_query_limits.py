# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Authoritative lexical ranking stays bounded and hydrates only selected canonical bytes."""

from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from geonemo.knowledge.gkb.query import ArtifactQuery, PostgresArtifactQuery
from test_gkb_browse import artifact


class Catalog:
    def __init__(self, rows):
        self.rows, self.calls = rows, []
        self.verify_schema = Mock()

    def _connect(self, **_kwargs):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        pass

    def execute(self, sql, params=(), **kwargs):
        self.calls.append((sql, params, kwargs))
        self.result = self.rows if "SELECT artifact_id, content_hash" in sql else []
        return self

    def fetchall(self):
        return self.result


def reader(catalog, artifacts):
    repository = SimpleNamespace(
        get=Mock(side_effect={a.artifact_id: a for a in artifacts}.get),
        locate=Mock(return_value=None),
    )
    return PostgresArtifactQuery(catalog, repository), repository


def row(a, score):
    return a.artifact_id, a.content_hash, a.metadata, score


def test_lexical_ranking_needs_no_model_or_vector_backend():
    a = artifact()
    catalog = Catalog([row(a, 0.4)])
    query, repository = reader(catalog, [a])
    hits = query.search(ArtifactQuery(text="evidence"))
    assert hits[0].markdown == a.markdown and hits[0].score == 0.4
    repository.get.assert_called_once_with(a.artifact_id)
    statement = next(
        sql for sql, _, _ in catalog.calls if "SELECT artifact_id, content_hash" in sql
    )
    assert "gkb_artifact_search" in statement and "websearch_to_tsquery" in statement


def test_lexical_query_preserves_bound_parameters_and_canonical_hydration():
    a = artifact("gkb_a")
    catalog = Catalog([row(a, 0.4)])
    query, repository = reader(catalog, [a])
    begin, end = datetime(2026, 10, 1, tzinfo=UTC), datetime(2026, 10, 2, tzinfo=UTC)
    hits = query.search(
        ArtifactQuery(
            text="evidence",
            project_id="test",
            bbox=(-1, -1, 1, 1),
            created_from=begin,
            created_to=end,
            when_from=begin,
            when_to=end,
            limit=1,
        )
    )
    assert [hit.artifact_id for hit in hits] == ["gkb_a"]
    repository.get.assert_called_once_with("gkb_a")
    sql, params, _ = next(
        call for call in catalog.calls if "SELECT artifact_id, content_hash" in call[0]
    )
    assert "websearch_to_tsquery" in sql and "LIMIT %s" in sql
    assert params == ("evidence", "evidence", "test", -1, -1, 1, 1, begin, end, begin, end, 1)
    assert any("statement_timeout" in sql for sql, _, _ in catalog.calls)


def test_changed_canonical_hash_is_reported_without_substituting_projection_bytes():
    a = artifact()
    catalog = Catalog([(a.artifact_id, "stale", a.metadata, 0.4)])
    query, _ = reader(catalog, [a])
    hit = query.search(ArtifactQuery(text="evidence"))[0]
    assert hit.markdown == a.markdown and "stale" in " ".join(hit.warnings)


def test_semantic_queries_require_the_explicit_shared_retrieval_contract():
    with pytest.raises(ValueError, match="unsupported GKB ranking"):
        ArtifactQuery(text="evidence", ranking="hybrid")

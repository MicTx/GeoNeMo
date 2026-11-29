# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Authoritative selection pages stay bounded and independent of model execution."""

import hashlib
from types import SimpleNamespace

import pytest

from geonemo.knowledge.embedding_retrieval.contracts import RetrievalError
from geonemo.knowledge.embedding_retrieval.retrieval import Filter
from geonemo.knowledge.embedding_retrieval.selection import SourceSelection
from geonemo.knowledge.embedding_retrieval.sources import CatalogSources, GkbSources
from geonemo.knowledge.spatial_catalog.types import SearchHit


def test_catalog_scan_filters_verified_revisions_and_advances_hidden_pages():
    rows = {
        "a": SearchHit("a", 0.0, {"source_checksum": "a" * 64, "sensor": "outside"}),
        "b": SearchHit("b", 0.0, {"sensor": "selected"}),
        "c": SearchHit("c", 0.0, {"source_checksum": "c" * 64, "sensor": "selected"}),
    }
    reads = []

    def scan(*, after_id, limit):
        reads.append((after_id, limit))
        return [row for key, row in sorted(rows.items()) if key > (after_id or "")][:limit]

    adapter = CatalogSources(
        lambda scope: SimpleNamespace(workflow_records=scan),
        scopes=("imagery",),
        allowed=lambda *args: True,
        read_content=lambda *a, **k: pytest.fail("selection read payload bytes"),
    )
    selection = SourceSelection(
        "catalog", "imagery", (Filter("metadata.sensor", "eq", "selected"),)
    )
    first = adapter.scan(selection, limit=2)
    assert first == {"sources": (), "next_after": "b", "unavailable": 1}
    second = adapter.scan(selection, after=first["next_after"], limit=2)
    assert len(second["sources"]) == 1 and second["next_after"] is None
    assert second["sources"][0].revision == "c" * 64
    assert reads == [(None, 2), ("b", 2)]
    assert not selection.matches(adapter._revision("other", rows["c"]))
    adapter.catalogs = lambda *a: pytest.fail("unadmitted scan contacted catalog")
    with pytest.raises(RetrievalError, match="not enabled"):
        adapter.scan(SourceSelection("catalog", "outside"))
    with pytest.raises(ValueError, match="budget"):
        adapter.scan(selection, limit=257)


def test_gkb_scan_requires_canonical_authority_and_does_not_trust_projection_metadata():
    content = "# Canonical\n"
    artifact = SimpleNamespace(
        artifact_id="c",
        content_hash=hashlib.sha256(content.encode()).hexdigest(),
        markdown=content,
        metadata={"project_id": "coast", "kind": "observation"},
    )
    rows = {"c": artifact}
    reads = []

    def page(project, *, after, limit):
        reads.append((project, after, limit))
        return [key for key in ("a", "b", "c") if key > after][:limit]

    adapter = GkbSources(
        SimpleNamespace(get=rows.get),
        allowed=lambda row: True,
        scopes=("coast",),
        catalog=SimpleNamespace(source_page=page),
    )
    selection = SourceSelection("gkb", "coast")
    first = adapter.scan(selection, limit=2)
    assert first == {"sources": (), "next_after": "b", "unavailable": 2}
    second = adapter.scan(selection, after="b", limit=2)
    assert [source.source_id for source in second["sources"]] == ["c"]
    assert second["next_after"] is None
    assert reads == [("coast", "", 2), ("coast", "b", 2)]
    artifact.metadata["project_id"] = "outside"
    assert not adapter.scan(selection)["sources"]
    adapter.allowed = lambda row: False
    assert adapter.scan(selection)["unavailable"] == 3
    with pytest.raises(RetrievalError, match="not enabled"):
        adapter.scan(SourceSelection("gkb", "outside"))
    with pytest.raises(ValueError, match="budget"):
        adapter.scan(selection, limit=0)


@pytest.mark.parametrize(
    "authority,scope", [("dataset", "release"), ("catalog", "../root"), ("gkb", "*")]
)
def test_selection_rejects_unadmitted_authorities_and_unbounded_names(authority, scope):
    with pytest.raises(ValueError, match="selection"):
        SourceSelection(authority, scope)


def test_gkb_watermark_reflects_registration_and_rejects_unknown_or_pending_state(tmp_path):
    revision = ["1"]
    state = tmp_path / "GKB_STATE.yaml"
    state.write_text("catalog_reconciliation_required: false\nunregistered_artifact_count: 0\n")
    adapter = GkbSources(
        SimpleNamespace(root=tmp_path),
        allowed=lambda artifact: True,
        scopes=("coast",),
        catalog=SimpleNamespace(source_watermark=lambda scope: revision[0]),
    )
    first = adapter.watermark("coast")
    revision[0] = "2"
    assert adapter.watermark("coast") != first
    with pytest.raises(RetrievalError, match="not enabled"):
        adapter.watermark("outside")
    state.write_text("catalog_reconciliation_required: true\n")
    with pytest.raises(RetrievalError, match="pending"):
        adapter.watermark("coast")
    state.write_text("[invalid]\n")
    with pytest.raises(RetrievalError, match="unavailable"):
        adapter.watermark("coast")
    state.write_bytes(b"x" * 65537)
    with pytest.raises(RetrievalError, match="unavailable"):
        adapter.watermark("coast")
    state.unlink()
    with pytest.raises(RetrievalError, match="unavailable"):
        adapter.watermark("coast")


def test_catalog_watermark_changes_without_reading_payloads_or_broadening_scope():
    revision = ["1"]
    adapter = CatalogSources(
        lambda scope: SimpleNamespace(source_watermark=lambda: revision[0]),
        scopes=("imagery",),
        allowed=lambda *args: True,
        read_content=lambda *a, **k: pytest.fail("watermark read payload bytes"),
    )
    first = adapter.watermark("imagery")
    revision[0] = "2"
    assert adapter.watermark("imagery") != first
    adapter.catalogs = lambda *a: pytest.fail("outside scope contacted catalog")
    with pytest.raises(RetrievalError, match="not enabled"):
        adapter.watermark("outside")

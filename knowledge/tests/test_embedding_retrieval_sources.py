# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Canonical authority adapters never rewrite sources or expose backing locators."""

import hashlib
from dataclasses import replace
from types import SimpleNamespace

import pytest

from geonemo.knowledge.embedding_retrieval.contracts import RetrievalError
from geonemo.knowledge.embedding_retrieval.sources import CatalogSources, GkbSources
from geonemo.knowledge.spatial_catalog.types import SearchHit


def test_gkb_canonical_bytes_policy_and_immutable_revision():
    content = b"# Canonical observation\n"
    artifact = SimpleNamespace(
        artifact_id="gkb_fixture",
        markdown=content.decode(),
        content_hash=hashlib.sha256(content).hexdigest(),
        metadata={"project_id": "coast", "title": "Observation", "private_path": "/private/root"},
    )
    rows, allowed = {artifact.artifact_id: artifact}, [True]
    source = GkbSources(SimpleNamespace(get=rows.get), allowed=lambda artifact: allowed[0])
    revision = source.source(artifact.artifact_id)
    assert "private" not in revision.metadata_json
    assert source.read(revision, max_bytes=100) == content
    assert source.eligible([revision], historical=False) == {revision.id}
    with pytest.raises(RetrievalError, match="budget"):
        source.read(revision, max_bytes=2)
    artifact.markdown = "corrupt canonical bytes"
    with pytest.raises(RetrievalError, match="checksum"):
        source.read(revision, max_bytes=100)
    artifact.content_hash = "0" * 64
    assert source.eligible([revision], historical=True) == set()
    allowed[0] = False
    with pytest.raises(RetrievalError, match="unavailable"):
        source.source(artifact.artifact_id)


@pytest.fixture
def catalog():
    content = b"fixture raster bytes"
    record = SearchHit(
        "scene",
        0.0,
        {
            "source_checksum": hashlib.sha256(content).hexdigest(),
            "sensor": "fixture",
            "source_locator": "/private/scene.tif",
            "provider_token": "private",
        },
    )
    records, allowed, reads, batches = {record.id: record}, [True], [], []

    def get_records(ids):
        batches.append(ids)
        return [records[key] for key in ids if key in records]

    def read_content(collection, row, *, max_bytes):
        reads.append(row.id)
        return content

    adapter = CatalogSources(
        lambda collection: SimpleNamespace(get_records=get_records),
        allowed=lambda collection, row: allowed[0],
        read_content=read_content,
    )
    return adapter, record, records, allowed, reads, batches


def test_catalog_hides_private_payload_and_verifies_content(catalog):
    adapter, record, _, _, reads, _ = catalog
    source = adapter.source("imagery", "scene")
    assert "private" not in source.metadata_json and "provider" not in source.metadata_json
    assert adapter.read(source, max_bytes=100) == b"fixture raster bytes"
    assert reads == ["scene"]
    record.payload["source_checksum"] = "0" * 64
    with pytest.raises(RetrievalError, match="revision"):
        adapter.read(source, max_bytes=100)
    changed = adapter.source("imagery", "scene")
    with pytest.raises(RetrievalError, match="checksum"):
        adapter.read(changed, max_bytes=100)
    record.payload.pop("source_checksum")
    with pytest.raises(RetrievalError, match="SHA-256"):
        adapter.source("imagery", "scene")


def test_catalog_batches_authority_and_revocation_applies_to_history(catalog):
    adapter, record, records, allowed, _, batches = catalog
    source = adapter.source("imagery", "scene")
    batches.clear()
    assert adapter.eligible([source, source], historical=False) == {source.id}
    assert batches == [["scene"]]
    record.payload["source_checksum"] = "0" * 64
    assert adapter.eligible([source], historical=False) == set()
    assert adapter.eligible([source], historical=True) == {source.id}
    allowed[0] = False
    assert adapter.eligible([source], historical=True) == set()
    records.clear()
    assert adapter.eligible([source], historical=True) == set()
    with pytest.raises(ValueError, match="collection and record"):
        adapter.read(replace(source, source_id='["imagery"]'), max_bytes=100)

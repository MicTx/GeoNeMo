# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared retrieval resolves catalog SAFE products through the Sentinel pack's resolver.

The fixture is the toolkit's catalog product (knowledge/tests); the pack registers the
product resolver that verifies the SAFE members.
"""

import hashlib

import pytest

from geonemo.knowledge.collection_metadata import MEDIA_ASSETS_FIELD
from geonemo.knowledge.embedding_retrieval.catalog import SAFE_MEDIA_TYPE
from geonemo.knowledge.embedding_retrieval.contracts import RetrievalError
from test_embedding_retrieval_catalog import catalog_product as product_fixture

catalog_product = product_fixture


def test_safe_receipt_resolves_verified_members_without_exposing_paths(catalog_product):
    adapter, record, path, _ = catalog_product
    source = adapter.source("imagery", record.id)
    receipt = adapter.read(source, max_bytes=4096)
    assert source.media_type == SAFE_MEDIA_TYPE
    assert hashlib.sha256(receipt).hexdigest() == source.revision
    assert b"private-root" not in receipt and "private-root" not in source.metadata_json
    resolved = adapter.resolve_safe(source, receipt)
    assert resolved.assets[0].path == path
    assert resolved.assets[0].sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    # Changing physical location alone does not invalidate scientific identity.
    record.payload[MEDIA_ASSETS_FIELD]["product_root"] = "relocated/product"
    assert adapter.source("imagery", record.id) == source


def test_safe_changes_and_budget_fail_before_preparation(catalog_product):
    adapter, record, path, allowed = catalog_product
    source = adapter.source("imagery", record.id)
    receipt = adapter.read(source, max_bytes=4096)
    with pytest.raises(RetrievalError, match="receipt differs"):
        adapter.resolve_safe(source, b"caller-authored receipt")
    path.write_bytes(b"x" * path.stat().st_size)
    with pytest.raises(RetrievalError, match="members could not be verified"):
        adapter.resolve_safe(source, receipt)
    with pytest.raises(RetrievalError, match="receipt exceeds"):
        adapter.read(source, max_bytes=1)
    adapter.max_product_bytes = 1
    with pytest.raises(RetrievalError, match="product budget"):
        adapter.source("imagery", record.id)
    allowed[0] = False
    assert adapter.eligible([source], historical=True) == set()


def test_safe_rechecks_catalog_authority_after_resolution(catalog_product, monkeypatch):
    adapter, record, _, allowed = catalog_product
    source = adapter.source("imagery", record.id)
    receipt = adapter.read(source, max_bytes=4096)
    resolve = adapter.resolver.resolve

    def revoke(*args):
        result = resolve(*args)
        allowed[0] = False
        return result

    monkeypatch.setattr(adapter.resolver, "resolve", revoke)
    with pytest.raises(RetrievalError, match="unavailable"):
        adapter.resolve_safe(source, receipt)

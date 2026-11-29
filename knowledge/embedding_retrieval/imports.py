# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded externally produced vectors enter the same durable artifact/index lifecycle."""

from __future__ import annotations

import hashlib
import json
import struct

from .contracts import (
    ImportedRepresentation,
    Representation,
    RetrievalError,
    SourceRevision,
    canonical,
    identity,
)


def import_vectors(service, principal, corpus_id, body):
    space = service.spaces.get(body.space_id)
    if space is None or "document" not in space.roles:
        raise RetrievalError("INCOMPATIBLE_SPACE", "import space is not enabled")
    if service.artifacts is None:
        raise RetrievalError("DISABLED_CAPABILITY", "original-vector storage is unavailable")
    with service.lifecycle.registry.transaction(corpus_id) as tx:
        member = tx.get(corpus_id, "source", body.source_key)
    if member is None or not member["eligible"]:
        raise RetrievalError("STALE_SOURCE", "source is not current corpus membership")
    source = SourceRevision(**member["source"])
    adapter = service.reader.sources.get(source.authority)

    def current():
        if adapter is None or source.id not in adapter.eligible([source], historical=False):
            raise RetrievalError("STALE_SOURCE", "import source is inaccessible or changed")

    current()
    recipe = service.recipes[space.preparation_id]
    if recipe.preparer == "external-vectors" and body.producer_revision != recipe.package_digest:
        raise RetrievalError("INCOMPATIBLE_SPACE", "producer revision differs from the space")
    if space.weights_digest is None and (
        source.authority != "dataset"
        or space.compatibility != "producer-snapshot:" + body.dataset_revision
    ):
        raise RetrievalError("INCOMPATIBLE_SPACE", "import differs from the isolated dataset space")
    if source.authority == "dataset":
        metadata = json.loads(source.metadata_json)
        if body.dataset_revision != metadata.get("dataset_revision") or len(
            body.items
        ) != metadata.get("vector_count"):
            raise ValueError("dataset snapshot or vector count differs from its source")
    # Hash the complete immutable intent, including every original vector checksum.
    # A retry after an ambiguous response commits exactly the same shard and job.
    intent = identity(
        "vector_import", [corpus_id, source.id, service.actor(principal), body.model_dump()]
    )
    with service.lifecycle.registry.transaction(corpus_id) as tx:
        previous = tx.get(corpus_id, "job", identity("request", [corpus_id, body.idempotency_key]))
    if previous is not None:
        if previous["request"].get("intent") != intent:
            raise RetrievalError("CONFLICT", "idempotency key has different intent")
        return previous
    receipt = canonical(
        {
            "kind": "external-vectors",
            "producer": body.producer,
            "producer_revision": body.producer_revision,
            "dataset_revision": body.dataset_revision,
            "space_id": space.id,
            "attestation": "producer-supplied; not GeoNeMo inference",
        }
    )
    inputs, vectors, locators = [], [], set()
    fmt = "<" + ("f" if space.dtype == "float32" else "d") * space.dimension
    for item in body.items:
        locator = canonical(json.loads(item.locator_json))
        if not isinstance(json.loads(locator), dict) or locator in locators:
            raise ValueError("import locators must be unique JSON objects")
        locators.add(locator)
        vector = space.vector(item.values)
        if hashlib.sha256(struct.pack(fmt, *vector)).hexdigest() != item.vector_digest:
            raise ValueError("supplied vector checksum differs from its declared encoding")
        inputs.append(
            ImportedRepresentation(
                Representation(
                    source, recipe.id, locator, item.content_digest, recipe.output_schema
                ),
                receipt,
            )
        )
        vectors.append(vector)
    refs = service.artifacts.write_imported(inputs, vectors, space, attempt_id=intent)
    current()
    return service.lifecycle.import_artifacts(
        corpus_id,
        source,
        space,
        refs,
        owner_id=service.actor(principal),
        intent=intent,
        key=body.idempotency_key,
    )


def production(ref):
    """Expose only import attribution, never private execution/transport receipts."""
    receipt = json.loads(ref.execution_json)
    if receipt.get("kind") != "external-vectors":
        return {"origin": "geonemo", "producer": None}
    return {
        "origin": "external",
        "producer": {
            key: receipt[key] for key in ("producer", "producer_revision", "dataset_revision")
        },
    }

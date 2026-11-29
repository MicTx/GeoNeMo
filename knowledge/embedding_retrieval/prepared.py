# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Producer-attested prepared bytes enter the admitted encoder and normal job lifecycle."""

from __future__ import annotations

import base64
import json
import struct
from dataclasses import asdict

from .contracts import (
    PreparedInput,
    Representation,
    RetrievalError,
    SourceRevision,
    canonical,
    identity,
)


def pack(inputs, intent, *, max_members, max_bytes):
    if not 1 <= len(inputs) <= max_members or len(
        {item.representation.id for item in inputs}
    ) != len(inputs):
        raise ValueError("invalid prepared shard membership")
    header = canonical(
        {
            "format": "geonemo-prepared/v1",
            "intent": intent,
            "members": [
                {
                    "representation": asdict(item.representation),
                    "execution_json": item.execution_json,
                    "bytes": len(item.value),
                }
                for item in inputs
            ],
        }
    ).encode()
    if 4 + len(header) + sum(len(item.value) for item in inputs) > max_bytes:
        raise ValueError("prepared shard exceeds byte budget")
    return struct.pack("<I", len(header)) + header + b"".join(item.value for item in inputs)


def unpack(data, intent, source, recipe, *, max_members, max_bytes):
    if len(data) < 4:
        raise ValueError("invalid prepared shard header")
    size = struct.unpack("<I", data[:4])[0]
    if size > len(data) - 4:
        raise ValueError("invalid prepared shard header")
    header = json.loads(data[4 : 4 + size])
    if header["format"] != "geonemo-prepared/v1" or header["intent"] != intent:
        raise ValueError("prepared shard intent differs")
    members = header["members"]
    if not isinstance(members, list) or not 1 <= len(members) <= max_members:
        raise ValueError("prepared shard exceeds member budget")
    inputs, offset, total = [], 4 + size, 0
    for row in members:
        count = row["bytes"]
        if type(count) is not int or count <= 0 or offset + count > len(data):
            raise ValueError("invalid prepared member length")
        total += count
        if total > max_bytes:
            raise ValueError("prepared inputs exceed byte budget")
        raw = row["representation"]
        representation = Representation(**(raw | {"source": SourceRevision(**raw["source"])}))
        if (
            representation.source != source
            or representation.recipe_id != recipe.id
            or representation.schema != recipe.output_schema
        ):
            raise ValueError("prepared member ancestry or schema differs")
        inputs.append(
            PreparedInput(representation, data[offset : offset + count], row["execution_json"])
        )
        offset += count
    if offset != len(data) or len({item.representation.id for item in inputs}) != len(inputs):
        raise ValueError("prepared shard payload or membership differs")
    return inputs


def submit(service, principal, corpus_id, body):
    space = service.spaces.get(body.space_id)
    if space is None or "document" not in space.roles or body.recipe_id != space.preparation_id:
        raise RetrievalError("INCOMPATIBLE_SPACE", "prepared recipe and space differ")
    if space.id not in service.encoding_spaces:
        raise RetrievalError("DISABLED_CAPABILITY", "space accepts precomputed vectors only")
    recipe = service.recipes[space.preparation_id]
    with service.lifecycle.registry.transaction(corpus_id) as tx:
        row = tx.get(corpus_id, "source", body.source_key)
    if row is None or not row["eligible"]:
        raise RetrievalError("STALE_SOURCE", "source is not current corpus membership")
    source = SourceRevision(**row["source"])
    adapter = service.reader.sources.get(source.authority)

    def current():
        if adapter is None or source.id not in adapter.eligible([source], historical=False):
            raise RetrievalError("STALE_SOURCE", "prepared source changed or became inaccessible")

    current()
    if source.media_type not in recipe.media_types:
        raise RetrievalError("INCOMPATIBLE_RECIPE", "source media type differs from recipe")
    receipt = canonical(
        {
            "kind": "producer-prepared",
            "producer": body.producer,
            "producer_revision": body.producer_revision,
            "attestation": "producer-supplied preparation; not GeoNeMo scientific validation",
        }
    )
    inputs = []
    for item in body.items:
        if item.schema_id != recipe.output_schema:
            raise RetrievalError("INCOMPATIBLE_RECIPE", "prepared member schema differs")
        inputs.append(
            PreparedInput(
                Representation(
                    source, recipe.id, item.locator_json, item.content_digest, item.schema_id
                ),
                base64.b64decode(item.content_base64, validate=True),
                receipt,
            )
        )
    if len({item.representation.locator_json for item in inputs}) != len(inputs):
        raise ValueError("prepared locators must be unique")
    # Keep default-target replay compatible with pre-target prepared imports.
    public_intent = body.model_dump(exclude={"target"} if body.target == "searchable" else set())
    intent = identity(
        "prepared_import", [corpus_id, source.id, service.actor(principal), public_intent]
    )
    with service.lifecycle.registry.transaction(corpus_id) as tx:
        previous = tx.get(corpus_id, "job", identity("request", [corpus_id, body.idempotency_key]))
    if previous is not None:
        if previous["request"].get("prepared", {}).get("intent") != intent:
            raise RetrievalError("CONFLICT", "idempotency key has different intent")
        return previous
    grant = service.execution_grant(principal, body.execution_setup_id, space)
    ref = service.artifacts.write_prepared(inputs, intent=intent)
    current()
    return service.lifecycle.submit(
        corpus_id,
        source=source,
        recipe_id=recipe.id,
        space_id=space.id,
        grant_id=grant,
        owner_id=service.actor(principal),
        idempotency_key=body.idempotency_key,
        prepared=ref,
        target=body.target,
    )

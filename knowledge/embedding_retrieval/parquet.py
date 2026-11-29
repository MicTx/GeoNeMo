# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Streaming reference importer for manifest-pinned cuGeo Parquet batches.

PyArrow is loaded lazily by dataset ingestion and source-backed query/readback.
Original vectors enter the same lifecycle as API uploads; dataset queries retain
the producer files as their original-vector store.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
from pathlib import PurePath

from geonemo.client.retrieval import CorpusCreate, RetrievalSource, VectorImportCreate

from .contracts import RetrievalError, canonical, identity


def _fragment_items(authority, dataset_id, name, recipe, space, *, rows, vectors):
    """Share source/locator validation while decoding vectors only for original reads."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    source = authority.source(dataset_id, name)
    path, digest = authority.fragment(dataset_id, name)
    manifest = authority.manifest(dataset_id)
    expected = json.loads(recipe.parameters_json).get("embedding_contract")
    if (
        recipe.preparer != "external-vectors"
        or not expected
        or expected != manifest.get("embedding_contract")
        or manifest.get("vector_dim") != space.dimension
    ):
        raise ValueError("dataset producer contract differs from the registered import space")
    parquet = pq.ParquetFile(path)
    if (
        sum(
            parquet.metadata.row_group(i).total_byte_size
            for i in range(parquet.metadata.num_row_groups)
        )
        > 64 * 1024 * 1024
    ):
        raise ValueError("fragment exceeds the decoded batch budget")
    vector_type = parquet.schema_arrow.field("vector").type
    if (
        not pa.types.is_fixed_size_list(vector_type)
        or vector_type.list_size != space.dimension
        or vector_type.value_type != pa.float32()
    ):
        raise ValueError("Parquet vectors must have the declared fixed-size FP32 encoding")
    selected = [
        key
        for key in (
            "vector",
            "chip_id",
            "center_lat",
            "center_lon",
            "chip_row",
            "chip_col",
            "chip_size",
            "gsd",
            "view",
            "sensing_time",
            "preprocessing",
            "precision",
            "embedding_contract",
            "metadata_json",
        )
        if key in parquet.schema_arrow.names and (vectors or key != "vector")
    ]
    table = parquet.read(columns=selected)
    if len(table) != json.loads(source.metadata_json)["vector_count"]:
        raise ValueError("fragment row count changed during import")
    ordinals = list(range(len(table))) if rows is None else list(rows)
    if (
        not ordinals
        or any(type(row) is not int or not 0 <= row < len(table) for row in ordinals)
        or len(set(ordinals)) != len(ordinals)
    ):
        raise RetrievalError("NOT_FOUND", "dataset row does not exist")
    if rows is not None:
        # Decode and validate vector components only for requested candidates.
        # The source checksum still covers the entire original fragment.
        table = table.take(pa.array(ordinals, type=pa.int64()))
    items = []
    for ordinal, row in zip(ordinals, table.to_pylist(), strict=True):
        contract = row.get("embedding_contract")
        if isinstance(contract, str):
            contract = json.loads(contract)
        if contract != expected:
            raise ValueError("row producer contract differs from the frozen dataset contract")
        locator = {
            key: row[key]
            for key in (
                "center_lat",
                "center_lon",
                "chip_row",
                "chip_col",
                "chip_size",
                "gsd",
                "view",
                "sensing_time",
                "preprocessing",
                "precision",
            )
            if row.get(key) is not None
        }
        original_id = row.get("chip_id")
        if not isinstance(original_id, str) or not original_id:
            raise ValueError("dataset rows require a stable chip identity")
        # Producer source_id and arbitrary metadata may contain private host paths.
        # Preserve ancestry via dataset/fragment digest and ordinal instead.
        locator.update(
            kind="producer-row",
            fragment_sha256=digest,
            row=ordinal,
            chip_id=identity("producer_chip", original_id),
        )
        metadata = json.loads(row.get("metadata_json") or "{}")
        product = metadata.get("product_uri")
        if isinstance(product, str):
            locator["product_name"] = PurePath(product).name
        encoded = canonical(locator)
        if len(encoded) > 16384:
            raise ValueError("dataset locator exceeds its metadata budget")
        item = {
            "locator_json": encoded,
            "content_digest": hashlib.sha256(encoded.encode()).hexdigest(),
        }
        if vectors:
            values = space.vector(row["vector"])
            if (
                "normalized" in space.output
                and abs(math.sqrt(sum(v * v for v in values)) - 1) > 2e-6
            ):
                raise ValueError("normalized import space received a non-unit vector")
            item.update(
                values=list(values),
                vector_digest=hashlib.sha256(
                    struct.pack(f"<{space.dimension}f", *values)
                ).hexdigest(),
            )
        items.append(item)
    if authority.source(dataset_id, name) != source:
        raise RetrievalError("STALE_SOURCE", "dataset fragment changed during import")
    return source, items, ordinals


def fragment_metadata(authority, dataset_id, name, recipe, space, *, rows):
    """Resolve returned candidates without reading or hashing their original vectors.

    The fragment checksum and import receipt cover those vector bytes. Query-vector
    and explicit checksum reads continue through ``fragment_import``.
    """
    source, items, _ = _fragment_items(
        authority, dataset_id, name, recipe, space, rows=rows, vectors=False
    )
    return source, items


def fragment_import(authority, dataset_id, name, recipe, space, *, producer, rows=None):
    source, items, ordinals = _fragment_items(
        authority, dataset_id, name, recipe, space, rows=rows, vectors=True
    )
    body = VectorImportCreate(
        source_key=source.key,
        space_id=space.id,
        idempotency_key=identity(
            "parquet_import",
            [dataset_id, source.id, space.id] + ([] if rows is None else [ordinals]),
        ),
        producer=producer,
        producer_revision=recipe.package_digest,
        dataset_revision=authority.configs[dataset_id].manifest_sha256,
        items=items,
    )
    return source, body


def import_dataset(
    host,
    principal,
    dataset_id,
    space_id,
    *,
    corpus_prefix,
    producer,
    start=0,
    limit=32,
    sources_per_corpus=32,
):
    """Yield one committed batch at a time; retries reuse shard/job identities.

    Reference corpora partition the immutable dataset into bounded search units.
    This does not claim that the bounded reference planner searches CONUS at once.
    """
    authority = host.service.reader.sources.get("dataset")
    if authority is None or space_id not in host.spaces:
        raise ValueError("dataset or import space is not configured")
    if not 0 <= start or not 1 <= limit <= 1000000 or not 1 <= sources_per_corpus <= 32:
        raise ValueError("invalid dataset import page")
    names = authority.manifest(dataset_id)["fragments"]
    space = host.spaces[space_id]
    recipe = host.service.recipes[space.preparation_id]
    captured_group = None
    for ordinal in range(start, min(start + limit, len(names))):
        group = ordinal // sources_per_corpus
        corpus_id = f"{corpus_prefix}-{group:06d}"
        if captured_group != group:
            first = group * sources_per_corpus
            sources = [
                authority.source(dataset_id, name)
                for name in names[first : min(first + sources_per_corpus, len(names))]
            ]
            try:
                corpus = host.lifecycle.corpus(corpus_id)
            except RetrievalError as exc:
                if exc.code != "NOT_FOUND":
                    raise
                host.service.create_corpus(
                    principal,
                    CorpusCreate(
                        id=corpus_id,
                        sources=[RetrievalSource(**s.__dict__) for s in sources],
                    ),
                )
            else:
                with host.lifecycle.registry.transaction(corpus_id) as tx:
                    captured = tx.page(corpus_id, "source", limit=1000)
                if corpus["maintained"] or {key: row["revision_id"] for key, row in captured} != {
                    s.key: s.id for s in sources
                }:
                    raise RetrievalError(
                        "CONFLICT", "existing corpus captures different dataset members"
                    )
            captured_group = group
        _, body = fragment_import(
            authority, dataset_id, names[ordinal], recipe, space, producer=producer
        )
        job = host.service.import_vectors(principal, corpus_id, body)
        yield {
            "corpus_id": corpus_id,
            "job_id": job["id"],
            "fragment": names[ordinal],
            "vectors": len(body.items),
            "next_fragment": ordinal + 1,
        }

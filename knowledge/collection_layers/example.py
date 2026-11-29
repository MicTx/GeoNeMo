# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline reference: arbitrary layers, reviewed concepts and #20's actual pipeline.

Run with ``python -m geonemo.knowledge.collection_layers.example``. All values and
vectors are synthetic fixtures; this is not an imagery/scientific quality test.
"""

from __future__ import annotations

import hashlib
import json
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

from geonemo.client.layers import (
    CollectionLayer,
    LayerCorpusBinding,
    LayerRecord,
    OntologyConcept,
    OntologyDocument,
    PropertyMapping,
    SemanticQuery,
)

from ..embedding_retrieval.artifacts import FilesystemArtifacts
from ..embedding_retrieval.contracts import (
    EmbeddingSpace,
    PreparedInput,
    Recipe,
    Representation,
    canonical,
)
from ..embedding_retrieval.exact import ExactIndex
from ..embedding_retrieval.lifecycle import Lifecycle
from ..embedding_retrieval.pipeline import Pipeline, artifact_ref
from ..embedding_retrieval.reference import FixtureEncoder
from ..embedding_retrieval.registry import MemoryRegistry
from ..embedding_retrieval.retrieval import RetrievalProfile, Retriever
from ..embedding_retrieval.service import RetrievalService
from .adapters import LayerService, MemoryLayerAdapter
from .bindings import LayerRetrievalBridge
from .contracts import LayerError
from .embedding import source_for_record
from .ontology import OntologyService
from .planning import SemanticPlanner


class InstrumentAdapter(MemoryLayerAdapter):
    """An additional unfamiliar source, entirely outside core store/planner code."""


class RecordJSON:
    def prepare(self, source, content, recipe):
        json.loads(content)
        yield PreparedInput(
            Representation(
                source=source,
                recipe_id=recipe.id,
                locator_json=canonical({"member": "record"}),
                content_digest=hashlib.sha256(content).hexdigest(),
                schema=recipe.output_schema,
            ),
            content,
        )


def run_example(root: Path):
    registry = MemoryRegistry()
    adapters, descriptors, rows = {}, [], []
    for name, kind in (
        ("images", "image"),
        ("boundaries", "gis-features"),
        ("instrument", "user-defined-spectrometer"),
    ):
        descriptor = CollectionLayer(
            collection_id="existing-collection",
            id=name,
            name=name,
            data_kind=kind,
            schema_version="v1",
            data_schema={
                "type": "object",
                "properties": {"label": {"type": "string"}, "value": {"type": "number"}},
            },
            authority="offline-fixture",
            policy_ref="demo-read",
            capabilities=["enumerate", "exact_read", "attribute_query"],
        )
        row = LayerRecord(
            collection_id=descriptor.collection_id,
            layer_id=descriptor.id,
            id="r1",
            layer_version=descriptor.version_id,
            source_id=name + "/r1",
            source_revision="v1",
            properties={"label": name, "value": 4},
        )
        adapters[name] = (
            InstrumentAdapter([row]) if name == "instrument" else MemoryLayerAdapter([row])
        )
        descriptors.append(descriptor)
        rows.append(row)

    def authorize(principal, *args):
        if principal != "demo":
            raise LayerError("FORBIDDEN", "fixture policy denies access")

    layers = LayerService(
        registry,
        adapters,
        collection_exists=lambda c: c == "existing-collection",
        authorize=authorize,
    )
    for layer in descriptors:
        layers.register("demo", layer, layer.id)
    document = OntologyDocument(
        name="Offline example",
        concepts=[OntologyConcept(id="sample", name="Sample")],
        mappings=[
            PropertyMapping(
                concept_id="sample",
                property_id="magnitude",
                collection_id=layer.collection_id,
                layer_id=layer.id,
                layer_version=layer.version_id,
                field="value",
            )
            for layer in descriptors
        ],
        provenance={"fixture": True},
    )
    ontology = OntologyService(registry, layers, authorize=authorize)
    ontology.propose("demo", document)
    ontology.publish("demo", document.version_id)
    semantic = SemanticPlanner(layers, ontology).search(
        "demo", SemanticQuery(ontology_version=document.version_id, concept="Sample")
    )

    # Only the unfamiliar layer is embedded. Other layers remain fully readable.
    source = source_for_record(rows[-1])
    sources = {}
    lifecycle = Lifecycle(registry)
    recipe = Recipe("record-json", "fixture-package-v1", "application/json", "record-json-v1")
    spaces = {
        s.id: s
        for s in (
            EmbeddingSpace("synthetic-offline-fixture", "fixture-v1", recipe.id, dimension)
            for dimension in (8, 16)
        )
    }
    artifacts, index = FilesystemArtifacts(root), ExactIndex()
    reader = Retriever(lifecycle, sources, spaces, index)
    profile = RetrievalProfile(tuple(spaces))
    retrieval_service = RetrievalService(
        lifecycle,
        reader,
        {recipe.id: recipe},
        spaces,
        {profile.id: profile},
        authorize=authorize,
        execution_grant=lambda *args: "synthetic-offline",
    )
    bridge = LayerRetrievalBridge(layers, retrieval_service)
    bridge.bind(
        "demo",
        LayerCorpusBinding(
            corpus_id="example",
            collection_id="existing-collection",
            layer_id="instrument",
            profile_id=profile.id,
        ),
    )
    pipeline = Pipeline(
        lifecycle,
        sources,
        {recipe.preparer: RecordJSON()},
        {key: FixtureEncoder() for key in spaces},
        artifacts,
        index,
        admit=lambda job, stage: nullcontext(),
    )
    queries = {}
    for key, space in spaces.items():
        job = lifecycle.submit(
            "example",
            source=source,
            recipe_id=recipe.id,
            space_id=key,
            grant_id="synthetic-offline",
            idempotency_key=key,
        )
        complete = bridge.run("demo", pipeline, "example", job["id"], recipe, space)
        ref = artifact_ref(complete["receipts"]["artifacts"][0])
        queries[key] = artifacts.read(ref, space)
    with bridge.source.context("demo"):
        snapshot_id = reader.snapshot("example", profile)
        retrieval = reader.search("example", profile, queries, snapshot_id=snapshot_id)
    return {
        "semantic_evidence": len(semantic.evidence),
        "partial": semantic.partial,
        "new_data_kind": descriptors[-1].data_kind,
        "embedding_spaces": len(spaces),
        "vector_matches": len(retrieval["items"][0]["matches"]),
        "snapshot_id": snapshot_id,
        "ontology_version": document.version_id,
    }


if __name__ == "__main__":
    with TemporaryDirectory(prefix="geonemo-layer-example-") as directory:
        print(json.dumps(run_example(Path(directory)), indent=2))

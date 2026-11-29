# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
from contextlib import nullcontext

import pytest

from geonemo.client.layers import (
    LayerContentSelection,
    LayerCorpusBinding,
    LayerRasterWindow,
    LayerRecordBatch,
    LayerSelection,
    LayerSnapshotRequest,
    LayerVectorQuery,
)
from geonemo.core.access.security import Principal
from geonemo.knowledge.collection_layers.bindings import LayerRetrievalBridge
from geonemo.knowledge.collection_layers.contracts import LayerError
from geonemo.knowledge.collection_layers.embedding import AUTHORITY, source_for_record
from geonemo.knowledge.collection_layers.snapshots import LayerSnapshots
from geonemo.knowledge.embedding_retrieval.artifacts import FilesystemArtifacts
from geonemo.knowledge.embedding_retrieval.contracts import (
    EmbeddingSpace,
    PreparedInput,
    Recipe,
    Representation,
    RetrievalError,
    canonical,
)
from geonemo.knowledge.embedding_retrieval.exact import ExactIndex
from geonemo.knowledge.embedding_retrieval.lifecycle import Lifecycle
from geonemo.knowledge.embedding_retrieval.pipeline import Pipeline, artifact_ref
from geonemo.knowledge.embedding_retrieval.reference import FixtureEncoder
from geonemo.knowledge.embedding_retrieval.retrieval import RetrievalProfile, Retriever
from geonemo.knowledge.embedding_retrieval.service import RetrievalService
from test_collection_layer_assets import asset_setup
from test_collection_layer_storage import ALICE, BOB

OUTSIDE = Principal("bob", BOB.scopes, "deployment", {"collections": ["other"]})


class NativeBytes:
    def prepare(self, source, content, recipe):
        assert content[:4] in (b"II*\x00", b"MM\x00*")
        yield PreparedInput(
            Representation(
                source,
                recipe.id,
                canonical({"asset": "native"}),
                hashlib.sha256(content).hexdigest(),
                recipe.output_schema,
            ),
            content,
        )


def bound(tmp_path):
    storage, layers, layer, record, assets, upload = asset_setup(tmp_path / "native")
    layer = layer.model_copy(
        update={
            "data_schema": {
                "type": "object",
                "properties": {"value": {"type": "number"}, "text": {"type": "string"}},
            }
        }
    )
    layers.register(ALICE, layer, "collection-import")
    record = record.model_copy(
        update={
            "layer_version": layer.version_id,
            "properties": record.properties | {"text": "Exact native evidence"},
        }
    )
    storage.write(ALICE, layer, LayerRecordBatch(items=[record]))
    layers.assets = assets
    layers.snapshots = LayerSnapshots(layers)
    assets.put(ALICE, "mixed", "custom", "r1", "native", upload)
    lifecycle = Lifecycle(layers.registry)
    recipe = Recipe("native-bytes", "fixture-v1", "image/tiff", "native-v1")
    spaces = {
        s.id: s
        for s in (EmbeddingSpace("synthetic-offline-fixture", "v1", recipe.id, n) for n in (8, 16))
    }
    profile = RetrievalProfile(tuple(spaces))
    artifacts, index = FilesystemArtifacts(tmp_path / "vectors"), ExactIndex()
    reader = Retriever(lifecycle, {}, spaces, index)
    retrieval = RetrievalService(
        lifecycle,
        reader,
        {recipe.id: recipe},
        spaces,
        {profile.id: profile},
        authorize=lambda principal, *args: principal.require("services:read"),
        execution_grant=lambda *args: "fixture",
    )
    bridge = LayerRetrievalBridge(layers, retrieval)
    layers.retrieval_bridge = bridge
    binding = LayerCorpusBinding(
        corpus_id="native",
        collection_id="mixed",
        layer_id="custom",
        profile_id=profile.id,
        selection=LayerContentSelection(kind="asset", asset_id="native"),
    )
    pipeline = Pipeline(
        lifecycle,
        {AUTHORITY: bridge.source},
        {recipe.preparer: NativeBytes()},
        {s: FixtureEncoder() for s in spaces},
        artifacts,
        index,
        admit=lambda *args: nullcontext(),
    )
    return (
        storage,
        layers,
        layer,
        record,
        bridge,
        binding,
        pipeline,
        recipe,
        spaces,
        profile,
        artifacts,
    )


def test_native_image_two_spaces_no_credentials_coverage_snapshots_and_revocation(tmp_path):
    storage, layers, layer, row, bridge, binding, pipeline, recipe, spaces, profile, artifacts = (
        bound(tmp_path)
    )
    view = bridge.bind(ALICE, binding)
    assert len(view.source_ids) == 1
    assert bridge.coverage(ALICE, "native")["missing_source_spaces"] == 2
    with pytest.raises(LayerError, match="context"):
        bridge.source.eligible([], historical=False)
    # Collections are public, so only a workload outside its granted
    # collections is denied the layer's vector sources.
    with bridge.source.context(OUTSIDE):
        assert (
            bridge.source.eligible(
                [source_for_record(row, selection=binding.selection)], historical=False
            )
            == set()
        )
    source = source_for_record(row, selection=binding.selection)
    queries = {}
    for space in spaces.values():
        job = pipeline.lifecycle.submit(
            "native",
            source=source,
            recipe_id=recipe.id,
            space_id=space.id,
            grant_id="synthetic-fixture",
            idempotency_key=space.id,
            owner_id=ALICE.user_id,
        )
        done = bridge.run(ALICE, pipeline, "native", job["id"], recipe, space)
        ref = artifact_ref(done["receipts"]["artifacts"][0])
        assert ref.representation.content_digest == row.assets[0].content_digest
        queries[space.id] = artifacts.read(ref, space)
    assert bridge.coverage(ALICE, "native")["searchable_vectors"] == 2
    query = LayerVectorQuery(corpus_id="native", profile_id=profile.id, queries=queries)
    found = bridge.search(ALICE, query)
    assert not found["partial"] and len(found["items"][0]["matches"]) == 2
    source_snapshot = layers.snapshots.publish(
        ALICE,
        LayerSnapshotRequest(layers=[LayerSelection(collection_id="mixed", layer_id="custom")]),
    )
    with bridge.source.context(ALICE):
        vector_snapshot = bridge.retrieval.reader.snapshot("native", profile)
    historical = query.model_copy(update={"snapshot_id": vector_snapshot})
    paired = bridge.search(ALICE, historical, source_snapshot_id=source_snapshot.id)
    assert not paired["historical"] and not paired["partial"]
    storage.write(
        ALICE, layer, LayerRecordBatch(items=[row.model_copy(update={"source_revision": "v2"})])
    )
    assert bridge.search(ALICE, query)["items"] == []
    with pytest.raises(LayerError, match="revisions"):
        bridge.search(ALICE, historical, source_snapshot_id=source_snapshot.id)
    # Source history survives; current vector certificates deliberately do not.
    assert layers.snapshots.get(ALICE, source_snapshot.id)[0].id == source_snapshot.id
    storage.revoke("mixed", "custom", "r1")
    with pytest.raises(LayerError, match="revoked"):
        bridge.search(ALICE, historical, source_snapshot_id=source_snapshot.id)


def test_text_and_window_selections_are_exact_and_not_metadata_surrogates(tmp_path):
    _, layers, _, row, bridge, _, _, _, _, _, _ = bound(tmp_path)
    with bridge.source.context(ALICE):
        native = LayerContentSelection(
            kind="raster_window",
            asset_id="native",
            window=LayerRasterWindow(row=0, column=0, width=1, height=1),
        )
        source = source_for_record(row, selection=native)
        result = bridge.source.read(source, max_bytes=4096)
        assert b'"width":1' in result and b'"transform":' in result
    assert source.id != source_for_record(row).id
    text = source_for_record(row, selection=LayerContentSelection(kind="text", field="text"))
    with bridge.source.context(ALICE):
        assert bridge.source.read(text, max_bytes=128) == b"Exact native evidence"
    assert text.id != source.id


def test_vector_semantic_plan_reuses_shared_retrieval_and_reports_missing_branches(tmp_path):
    from geonemo.client.layers import (
        OntologyConcept,
        OntologyDocument,
        PropertyMapping,
        SemanticQuery,
    )
    from geonemo.knowledge.collection_layers.ontology import OntologyService
    from geonemo.knowledge.collection_layers.planning import SemanticPlanner

    _, layers, layer, row, bridge, binding, pipeline, recipe, spaces, profile, artifacts = bound(
        tmp_path
    )
    bridge.bind(ALICE, binding)
    source = source_for_record(row, selection=binding.selection)
    queries = {}
    for space in spaces.values():
        job = pipeline.lifecycle.submit(
            "native",
            source=source,
            recipe_id=recipe.id,
            space_id=space.id,
            grant_id="synthetic-fixture",
            idempotency_key=space.id,
            owner_id=ALICE.user_id,
        )
        done = bridge.run(ALICE, pipeline, "native", job["id"], recipe, space)
        ref = artifact_ref(done["receipts"]["artifacts"][0])
        queries[space.id] = artifacts.read(ref, space)
    ontology = OntologyService(layers.registry, layers, authorize=lambda *args: None)
    document = OntologyDocument(
        name="Native scenes",
        concepts=[OntologyConcept(id="scene", name="Scene")],
        mappings=[
            PropertyMapping(
                concept_id="scene",
                property_id="value",
                collection_id="mixed",
                layer_id="custom",
                layer_version=layer.version_id,
                field="value",
            )
        ],
    )
    ontology.propose(ALICE, document)
    ontology.publish(ALICE, document.version_id)
    planner = SemanticPlanner(layers, ontology)
    query = SemanticQuery(
        ontology_version=document.version_id,
        concept="Scene",
        vector=LayerVectorQuery(corpus_id="native", profile_id=profile.id, queries=queries),
    )
    result = planner.search(ALICE, query)
    assert result.evidence == [row] and not result.partial
    assert result.channel_scores[row.revision_id]["vector_rrf"] > 0
    # Querying the wrong profile space is explicit, never a silent empty result.
    from geonemo.knowledge.embedding_retrieval.contracts import RetrievalError

    with pytest.raises(RetrievalError, match="every profile space"):
        planner.search(
            ALICE,
            query.model_copy(
                update={
                    "vector": query.vector.model_copy(
                        update={"queries": {next(iter(queries)): [1] * 8}}
                    )
                }
            ),
        )


def test_shared_worker_resolves_each_job_owner_before_initial_source_eligibility(tmp_path):
    from geonemo.knowledge.embedding_retrieval.worker import Worker

    _, _, _, row, bridge, binding, pipeline, recipe, spaces, _, _ = bound(tmp_path)
    bridge.bind(ALICE, binding)
    source = source_for_record(row, selection=binding.selection)
    job = pipeline.lifecycle.submit(
        "native",
        source=source,
        recipe_id=recipe.id,
        space_id=next(iter(spaces)),
        grant_id="synthetic-fixture",
        idempotency_key="worker",
        owner_id=ALICE.user_id,
    )
    denied = bridge.worker_pipeline(pipeline, resolve_principal=lambda _: BOB)
    with pytest.raises(RetrievalError, match="admitted owner"):
        denied.run("native", job["id"], recipe, next(iter(spaces.values())))
    calls = []

    def admitted(current):
        calls.append(current["request"]["grant_id"])
        return ALICE

    worker = Worker(
        bridge.worker_pipeline(pipeline, resolve_principal=admitted), {recipe.id: recipe}, spaces
    )
    assert worker.run_once()[0]["state"] == "completed"
    assert calls == ["synthetic-fixture"]


def test_worker_pauses_a_job_whose_execution_grant_is_denied(tmp_path):
    from geonemo.knowledge.embedding_retrieval.worker import Worker

    _, _, _, row, bridge, binding, pipeline, recipe, spaces, _, _ = bound(tmp_path)
    bridge.bind(ALICE, binding)
    job = pipeline.lifecycle.submit(
        "native",
        source=source_for_record(row, selection=binding.selection),
        recipe_id=recipe.id,
        space_id=next(iter(spaces)),
        grant_id="synthetic-fixture",
        idempotency_key="denied",
        owner_id=ALICE.user_id,
    )

    def revoked(_):
        raise LayerError("FORBIDDEN", "layer execution grant is unavailable")

    worker = Worker(
        bridge.worker_pipeline(pipeline, resolve_principal=revoked), {recipe.id: recipe}, spaces
    )
    assert worker.run_once() == [{"job_id": job["id"], "error": "DISABLED_CAPABILITY"}]
    stored = pipeline.lifecycle.job("native", job["id"])
    assert (stored["state"], stored["error"]) == ("paused", "DISABLED_CAPABILITY")
    # A paused job leaves the runnable queue instead of sorting first forever.
    assert worker.run_once() == []


def test_completed_retrieval_compact_certificates_and_public_visibility(tmp_path):
    from fastapi import HTTPException

    from geonemo.client.retrieval import (
        MaintenanceBinding,
        MaintenanceConfigure,
        MaintenanceSelection,
    )
    from geonemo.knowledge.embedding_retrieval.contracts import RetrievalError

    storage, layers, layer, row, bridge, binding, pipeline, recipe, spaces, profile, _ = bound(
        tmp_path
    )
    bridge.bind(ALICE, binding)
    # Exercise production certificate admission instead of the fixture fallback.
    bridge.retrieval.reader.index.offline = False
    for space in spaces.values():
        source = source_for_record(row, selection=binding.selection)
        job = pipeline.lifecycle.submit(
            "native",
            source=source,
            recipe_id=recipe.id,
            space_id=space.id,
            grant_id="synthetic-fixture",
            idempotency_key=space.id,
            owner_id=ALICE.user_id,
        )
        bridge.run(ALICE, pipeline, "native", job["id"], recipe, space)
    with bridge.source.context(ALICE):
        captured = bridge.retrieval.reader._capture("native", profile)
        assert "sources" not in captured and "coverage" not in captured
        snapshot = bridge.retrieval.reader.snapshot("native", profile)
    assert bridge.coverage(ALICE, "native")["eligible_sources"] == 1
    bridge.retrieval.authorize(BOB, "native", "read")
    with pytest.raises(HTTPException) as denied:
        bridge.retrieval.authorize(OUTSIDE, "native", "read")
    assert denied.value.status_code == 403
    assert bridge.retrieval.corpora(OUTSIDE)["items"] == []
    from geonemo.client.retrieval import CorpusCreate, RetrievalSource

    # Copying caller-authored layer provenance to an ordinary corpus must never
    # strip the layer-scope visibility ledger installed by the binding path.
    with pytest.raises(RetrievalError, match="dedicated binding"):
        bridge.retrieval.create_corpus(
            ALICE,
            CorpusCreate(
                id="copy",
                sources=[RetrievalSource(**source.__dict__)],
            ),
        )
    # Automatic catalog maintenance cannot overwrite a complete layer inventory.
    with pytest.raises(RetrievalError, match="explicit reconciliation"):
        bridge.retrieval.maintenance_policies.configure(
            ALICE,
            "native",
            MaintenanceConfigure(
                selection=MaintenanceSelection(authority="catalog", scope="mixed"),
                bindings=[MaintenanceBinding(space_id=next(iter(spaces)), execution_setup_id="x")],
            ),
        )
    storage.write(
        ALICE, layer, LayerRecordBatch(items=[row.model_copy(update={"source_revision": "v2"})])
    )
    assert bridge.coverage(ALICE, "native")["eligible_sources"] is None
    with bridge.source.context(ALICE):
        with pytest.raises(RetrievalError, match="certificate"):
            bridge.retrieval.reader.search(
                "native",
                profile,
                {key: [1.0] * space.dimension for key, space in spaces.items()},
                snapshot_id=snapshot,
            )


def test_configured_worker_recovers_only_a_live_matching_execution_grant(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from geonemo.knowledge.collection_layers.composition import attach

    _, layers, _, row, bridge, binding, pipeline, recipe, spaces, _, _ = bound(tmp_path)
    bridge.bind(ALICE, binding)
    pipeline.sources = bridge.retrieval.reader.sources
    grant = {"enabled": True, "owner_id": ALICE.user_id, "space_id": next(iter(spaces))}
    runtime = SimpleNamespace(
        settings=SimpleNamespace(
            resolve_catalog_database_url=lambda: "offline-fixture",
            collection_assets_root=tmp_path / "native",
        ),
        retrieval_service=bridge.retrieval,
        retrieval_host=SimpleNamespace(worker=SimpleNamespace(pipeline=pipeline)),
        embedding_service=SimpleNamespace(store=SimpleNamespace(get=lambda *args: grant)),
    )
    monkeypatch.setattr(
        "geonemo.knowledge.collection_layers.composition.PostgresLayerRegistry",
        lambda dsn: layers.registry,
    )
    attach(runtime)
    space = spaces[grant["space_id"]]
    source = source_for_record(row, selection=binding.selection)
    job = pipeline.lifecycle.submit(
        "native",
        source=source,
        recipe_id=recipe.id,
        space_id=space.id,
        grant_id="synthetic-fixture",
        idempotency_key=space.id,
        owner_id=ALICE.user_id,
    )
    wrapped = runtime.retrieval_host.worker.pipeline
    grant["enabled"] = False
    with pytest.raises(RetrievalError, match="grant"):
        wrapped.run("native", job["id"], recipe, space)
    grant["enabled"] = True
    assert wrapped.run("native", job["id"], recipe, space)["state"] == "completed"
    with pytest.raises(LayerError, match="context"):
        runtime.layer_service.retrieval_bridge.source.eligible([], historical=False)


def test_rebinding_commits_tombstones_and_new_members_within_shared_page_bounds(tmp_path):
    from geonemo.knowledge.collection_layers.adapters import LayerService, MemoryLayerAdapter
    from geonemo.knowledge.embedding_retrieval.registry import MemoryRegistry
    from test_collection_layer_storage import imported

    _, _, layer, _, previous, binding, *_ = bound(tmp_path)
    layer = layer.model_copy(
        update={
            "authority": "offline-fixture",
            "capabilities": sorted(MemoryLayerAdapter.capabilities),
        }
    )
    adapter = MemoryLayerAdapter([imported(layer, key=f"old-{i:04}") for i in range(501)])
    # Separate source and vector registries, as in production. The source fixture
    # changes its authoritative inventory without 1,000 artificial write snapshots.
    layers = LayerService(
        MemoryRegistry(),
        {"offline": adapter},
        collection_exists=lambda key: True,
        authorize=lambda principal, *args: principal.require("services:read"),
    )
    layers.register(ALICE, layer, "offline")
    retrieval = previous.retrieval
    retrieval.lifecycle = Lifecycle(MemoryRegistry())
    retrieval.reader.lifecycle = retrieval.lifecycle
    bridge = LayerRetrievalBridge(layers, retrieval)
    binding = binding.model_copy(update={"selection": LayerContentSelection()})
    bridge.bind(ALICE, binding)
    adapter.records = {
        row.id: row.model_dump(mode="json")
        for row in [imported(layer, key=f"new-{i:04}") for i in range(500)]
    }
    # 501 tombstones plus 500 new members exceed one shared reconciliation page.
    rebound = bridge.bind(ALICE, binding)
    assert len(rebound.source_ids) == 500
    assert bridge.coverage(ALICE, "native")["eligible_sources"] == 500
    assert retrieval.lifecycle.corpus("native")["counts"]["sources"] == 500
    # 501 retained tombstones plus 500 members exceed one page, yet only current
    # members count toward the budget, so an identical bind still succeeds.
    again = bridge.bind(ALICE, binding)
    assert again.source_ids == rebound.source_ids
    assert bridge.coverage(ALICE, "native")["eligible_sources"] == 500
    assert retrieval.lifecycle.corpus("native")["counts"]["sources"] == 500


def test_bind_interrupted_before_its_binding_record_is_repaired_by_rebinding(tmp_path):
    from fastapi import HTTPException

    _, layers, _, _, bridge, binding, *_ = bound(tmp_path)
    registry = layers.registry
    put = registry.put

    def failing(corpus_id, kind, key, value):
        if (corpus_id, kind) == (bridge.scope, "binding"):
            raise RuntimeError("binding store unavailable")
        return put(corpus_id, kind, key, value)

    registry.put = failing
    with pytest.raises(RuntimeError, match="binding store unavailable"):
        bridge.bind(ALICE, binding)
    registry.put = put
    # Membership committed in the retrieval registry, the binding did not, and a
    # durable pending claim records the interrupted bind. Reads fail closed.
    assert bridge.retrieval.lifecycle.corpus("native")["counts"]["sources"] == 1
    with pytest.raises(HTTPException) as denied:
        bridge.get(ALICE, "native")
    assert denied.value.status_code == 403
    with registry.transaction(bridge.scope) as tx:
        assert tx.get(bridge.scope, "pending", "native") is not None
    # Another selector cannot take over the claimed corpus.
    other = binding.model_copy(update={"selection": LayerContentSelection()})
    with pytest.raises(LayerError, match="another source selector"):
        bridge.bind(ALICE, other)
    # The identical bind adopts the corpus instead of failing as already existing.
    view = bridge.bind(ALICE, binding)
    assert bridge.get(ALICE, "native") == view and len(view.source_ids) == 1
    assert bridge.retrieval.lifecycle.corpus("native")["counts"]["sources"] == 1
    with registry.transaction(bridge.scope) as tx:
        assert tx.get(bridge.scope, "pending", "native") is None


def test_failed_corpus_creation_releases_its_pending_claim(tmp_path):
    _, layers, _, _, bridge, binding, *_ = bound(tmp_path)
    bridge.retrieval.lifecycle.create_corpus("native", maintained=True)
    with pytest.raises(RetrievalError, match="already exists"):
        bridge.bind(ALICE, binding)
    with layers.registry.transaction(bridge.scope) as tx:
        assert tx.get(bridge.scope, "pending", "native") is None


def enforce_layer_delete_policy(registry):
    """Apply PostgresLayerRegistry's runtime delete policy to the offline registry."""
    from geonemo.knowledge.collection_layers.registry import require_deletable

    delete = registry.delete

    def guarded(scope, kind, key):
        require_deletable(scope, kind)
        return delete(scope, kind, key)

    registry.delete = guarded


def test_postgres_layer_registry_deletes_only_binding_coordination_markers():
    from geonemo.knowledge.collection_layers.registry import BINDING_SCOPE, PostgresLayerRegistry

    executed = []

    class Connection:
        def execute(self, statement, parameters):
            executed.append((statement, parameters))

    registry = PostgresLayerRegistry("postgresql://offline.invalid/catalog")
    registry._connection = lambda scope: Connection()
    for scope, kind in (
        (BINDING_SCOPE, "binding"),
        (BINDING_SCOPE, "generation"),
        ("collection-layer-snapshots", "snapshot"),
        ("collection-derived-outputs", "output"),
        ("mixed", "pending"),
    ):
        with pytest.raises(RuntimeError, match="source-authority administration"):
            registry.delete(scope, kind, "native")
    assert executed == []
    registry.delete(BINDING_SCOPE, "pending", "native")
    assert executed == [
        (
            "DELETE FROM catalog.layer_registry WHERE corpus_id=%s AND kind=%s AND key=%s",
            (BINDING_SCOPE, "pending", "native"),
        )
    ]


def test_bind_and_repair_succeed_under_the_production_delete_policy(tmp_path):
    _, layers, _, _, bridge, binding, *_ = bound(tmp_path)
    enforce_layer_delete_policy(layers.registry)
    registry = layers.registry
    put = registry.put

    def failing(corpus_id, kind, key, value):
        if (corpus_id, kind) == (bridge.scope, "binding"):
            raise RuntimeError("binding store unavailable")
        return put(corpus_id, kind, key, value)

    registry.put = failing
    with pytest.raises(RuntimeError, match="binding store unavailable"):
        bridge.bind(ALICE, binding)
    registry.put = put
    view = bridge.bind(ALICE, binding)
    assert bridge.get(ALICE, "native") == view
    assert bridge.bind(ALICE, binding) == view
    with registry.transaction(bridge.scope) as tx:
        assert tx.get(bridge.scope, "pending", "native") is None


def test_failed_corpus_creation_releases_its_claim_under_the_production_delete_policy(tmp_path):
    _, layers, _, _, bridge, binding, *_ = bound(tmp_path)
    enforce_layer_delete_policy(layers.registry)
    bridge.retrieval.lifecycle.create_corpus("native", maintained=True)
    with pytest.raises(RetrievalError, match="already exists"):
        bridge.bind(ALICE, binding)
    with layers.registry.transaction(bridge.scope) as tx:
        assert tx.get(bridge.scope, "pending", "native") is None


def test_an_older_rebind_cannot_overwrite_a_newer_committed_binding(tmp_path):
    from contextlib import contextmanager

    storage, layers, layer, row, bridge, binding, *_ = bound(tmp_path)
    binding = binding.model_copy(update={"selection": LayerContentSelection()})
    bridge.bind(ALICE, binding)
    registry = layers.registry
    transaction = registry.transaction
    calls, newer = [], []

    @contextmanager
    def interleaved(scope):
        if scope == bridge.scope and not newer:
            calls.append(scope)
            # The older bind's claim check is its first binding-scope transaction
            # and its publication the second, after its membership commit.
            if len(calls) == 2:
                storage.write(
                    ALICE,
                    layer,
                    LayerRecordBatch(items=[row.model_copy(update={"source_revision": "v2"})]),
                )
                newer.append(bridge.bind(ALICE, binding))
        with transaction(scope) as tx:
            yield tx

    registry.transaction = interleaved
    with pytest.raises(LayerError, match="newer bind superseded"):
        bridge.bind(ALICE, binding)
    registry.transaction = transaction
    # The published binding matches the membership committed last.
    assert bridge.get(ALICE, "native") == newer[0]
    with registry.transaction("native") as tx:
        members = {
            member["revision_id"] for _, member in tx.page("native", "source") if member["eligible"]
        }
    assert members == set(newer[0].source_ids)


def test_text_selection_excludes_members_without_a_string_property(tmp_path):
    _, _, _, row, bridge, binding, *_ = bound(tmp_path)
    for field in ("missing", "value"):
        selection = LayerContentSelection(kind="text", field=field)
        with bridge.source.context(ALICE):
            assert (
                bridge.source.eligible(
                    [source_for_record(row, selection=selection)], historical=False
                )
                == set()
            )
        with pytest.raises(LayerError, match="inaccessible or changed"):
            bridge.bind(ALICE, binding.model_copy(update={"selection": selection}))
    present = LayerContentSelection(kind="text", field="text")
    source = source_for_record(row, selection=present)
    with bridge.source.context(ALICE):
        assert bridge.source.eligible([source], historical=False) == {source.id}

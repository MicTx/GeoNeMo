# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Optional layer membership/space bindings delegated to #20's shared lifecycle."""

from dataclasses import asdict

from geonemo.client.layers import LayerBindingView, content_id
from geonemo.client.retrieval import RetrievalSearch, VectorQuery

from ..embedding_retrieval.contracts import RetrievalError
from .adapters import read_pins
from .contracts import LayerError
from .embedding import AUTHORITY, LayerEmbeddingSource, source_for_record
from .provenance import pin_record
from .registry import BINDING_SCOPE

# The shared lifecycle's reconciliation and registry page bound.
MEMBER_PAGE = 1000


class LayerRetrievalBridge:
    scope = BINDING_SCOPE

    def __init__(self, layers, retrieval):
        self.layers, self.retrieval = layers, retrieval
        self.source = LayerEmbeddingSource(layers)
        if retrieval is not None:
            retrieval.reader.sources[AUTHORITY] = self.source

    def enabled(self):
        if self.retrieval is None:
            raise LayerError("DISABLED_CAPABILITY", "shared retrieval service is not configured")
        return self.retrieval

    def bind(self, principal, binding):
        retrieval = self.enabled()
        retrieval.authorize(principal, binding.corpus_id, "create")
        layer = self.layers.descriptor(principal, binding.collection_id, binding.layer_id)
        self.layers.authorize(principal, layer, "ingest")
        profile = retrieval.profiles.get(binding.profile_id)
        if profile is None or not set(profile.spaces) <= retrieval._visible_spaces(principal):
            raise LayerError("DISABLED_CAPABILITY", "retrieval profile is not enabled")
        if any(s not in retrieval.spaces for s in profile.spaces):
            raise LayerError("INCOMPATIBLE_SPACE", "profile has an unavailable space")
        if binding.source_snapshot_id:
            snapshot, rows = self.layers.snapshots.get(
                principal, binding.source_snapshot_id, require_current=True
            )
            captured = next(
                (
                    x
                    for x in snapshot.manifest.layers
                    if (x.collection_id, x.layer_id) == (layer.collection_id, layer.id)
                ),
                None,
            )
            if captured is None:
                raise LayerError("INVALID_SOURCE", "binding layer is absent from the snapshot")
            rows = [
                r for r in rows if (r.collection_id, r.layer_id) == (layer.collection_id, layer.id)
            ]
            watermark = captured.watermark
        else:
            rows, cursor, watermark = [], "", None
            while True:
                page = self.layers.page(
                    principal,
                    layer.collection_id,
                    layer.id,
                    after=cursor,
                    limit=min(100, binding.max_records - len(rows) + 1),
                )
                if watermark is not None and page.source_watermark != watermark:
                    raise LayerError("CONFLICT", "layer changed during membership capture")
                watermark = page.source_watermark
                rows.extend(page.items)
                if len(rows) > binding.max_records:
                    raise LayerError("BUDGET_EXHAUSTED", "layer binding exceeds source budget")
                if page.next_cursor is None:
                    break
                cursor = page.next_cursor
        if watermark is None or len(rows) > binding.max_records:
            raise LayerError("INVALID_SOURCE", "binding requires bounded, watermarked membership")
        sources = [source_for_record(r, selection=binding.selection) for r in rows]
        with self.source.context(principal):
            allowed = self.source.eligible(sources, historical=False)
        if len(allowed) != len(sources):
            raise LayerError("STALE_SOURCE", "binding source is inaccessible or changed")
        read_pins(self.layers, principal, [pin_record(r) for r in rows])
        if self.layers.watermark(principal, layer) != watermark:
            raise LayerError("CONFLICT", "layer changed during membership capture")
        view = LayerBindingView(
            binding=binding,
            layer_version=layer.version_id,
            source_ids=[s.id for s in sources],
            watermark=watermark,
        )
        certificate = content_id(
            "layer-inventory",
            [
                layer.version_id,
                watermark,
                binding.selection.model_dump(mode="json"),
                sorted(source.id for source in sources),
            ],
        )
        # Each binding owns a dedicated corpus. Source changes are reconciled only
        # through an explicit tools-authorized bind request, never a read query.
        #
        # The binding record and the corpus membership live in different
        # registries, so no single transaction covers both. A pending marker is
        # committed before the corpus is created or changed and is cleared only
        # when the binding record commits. A bind interrupted between the two
        # commits therefore leaves a durable claim that the next identical bind
        # adopts and repairs idempotently, instead of an orphaned corpus that
        # would otherwise be rejected as already existing.
        selector = (binding.collection_id, binding.layer_id, binding.selection)
        with self.layers.registry.transaction(self.scope) as tx:
            previous = tx.get(self.scope, "binding", binding.corpus_id)
            pending = tx.get(self.scope, "pending", binding.corpus_id)
            for claim in (previous, pending):
                if claim is None:
                    continue
                old = LayerBindingView.model_validate(claim).binding
                if (old.collection_id, old.layer_id, old.selection) != selector:
                    raise LayerError(
                        "CONFLICT", "corpus is already bound to another source selector"
                    )
            if previous is None and pending is None:
                tx.put(self.scope, "pending", binding.corpus_id, view.model_dump(mode="json"))
        adopting = previous is None and pending is not None
        if previous is None and (pending is None or not self._corpus_exists(binding.corpus_id)):
            try:
                retrieval.lifecycle.create_corpus(binding.corpus_id, maintained=True)
            except BaseException:
                if pending is None:
                    # This call's own claim; never leave it on a corpus it did not create.
                    with self.layers.registry.transaction(self.scope) as tx:
                        tx.delete(self.scope, "pending", binding.corpus_id)
                raise
        selected_keys = {source.key for source in sources}
        own_inventory = {"authority": AUTHORITY, "scope": binding.corpus_id}
        # Full bounded inventory and its certificate commit with membership.
        # This is server-owned state, never accepted as caller provenance.
        with retrieval.lifecycle.registry.transaction(binding.corpus_id) as members_tx:
            if members_tx.get(binding.corpus_id, "maintenance", "policy"):
                raise LayerError("CONFLICT", "layer bindings require explicit reconciliation")
            current = members_tx.get(binding.corpus_id, "corpus", binding.corpus_id)
            visibility = members_tx.get(binding.corpus_id, "dataset", "visibility")
            if (
                adopting
                and visibility.get("source_inventory") != own_inventory
                and current["revision"]
            ):
                raise LayerError("CONFLICT", "corpus is not an interrupted layer binding")
            # Revoked members are retained as tombstones, so only current members
            # count toward the one-page tombstone budget. Retained rows are read in
            # bounded batches rather than limiting their lifetime total.
            if current["counts"]["sources"] > MEMBER_PAGE:
                raise LayerError("BUDGET_EXHAUSTED", "existing binding membership exceeds bounds")
            revoked, eligible, after = [], 0, ""
            while True:
                batch = members_tx.page(binding.corpus_id, "source", after=after, limit=MEMBER_PAGE)
                for key, member in batch:
                    if member["eligible"]:
                        eligible += 1
                        if key not in selected_keys:
                            revoked.append(key)
                if eligible > MEMBER_PAGE:
                    raise LayerError(
                        "BUDGET_EXHAUSTED", "existing binding membership exceeds bounds"
                    )
                if len(batch) < MEMBER_PAGE:
                    break
                after = batch[-1][0]
            # The delivered lifecycle bounds updates plus tombstones per
            # page. Keep both bounded pages in this single transaction.
            if revoked:
                retrieval.lifecycle._reconcile(members_tx, binding.corpus_id, [], revoked=revoked)
            corpus = retrieval.lifecycle._reconcile(
                members_tx, binding.corpus_id, sources, watermark=certificate
            )
            visibility = members_tx.get(binding.corpus_id, "dataset", "visibility")
            members_tx.put(
                binding.corpus_id,
                "dataset",
                "visibility",
                visibility | {"source_inventory": own_inventory},
            )
            # Membership commits are serialized per corpus. Each one takes the
            # next bind generation, even when membership itself is unchanged, so
            # the generation orders every bind's membership commit.
            inventory = members_tx.get(binding.corpus_id, "inventory", "bounded") or {}
            generation = inventory.get("generation", 0) + 1
            members_tx.put(
                binding.corpus_id,
                "inventory",
                "bounded",
                {
                    "selection": own_inventory,
                    "revision": corpus["revision"],
                    "watermark": certificate,
                    "generation": generation,
                },
            )
        # Publication is a compare-and-set on that generation: a bind whose
        # membership was superseded by a later commit must not overwrite the
        # binding view the later bind publishes (or has already published).
        with self.layers.registry.transaction(self.scope) as tx:
            fence = tx.get(self.scope, "generation", binding.corpus_id) or {"generation": 0}
            if fence["generation"] >= generation:
                raise LayerError("CONFLICT", "a newer bind superseded this corpus membership")
            tx.put(self.scope, "binding", binding.corpus_id, view.model_dump(mode="json"))
            tx.put(self.scope, "generation", binding.corpus_id, {"generation": generation})
            tx.delete(self.scope, "pending", binding.corpus_id)
        return view

    def _corpus_exists(self, corpus_id):
        try:
            self.retrieval.lifecycle.corpus(corpus_id)
        except RetrievalError as exc:
            if exc.code != "NOT_FOUND":
                raise
            return False
        return True

    def get(self, principal, corpus_id):
        retrieval = self.enabled()
        retrieval.authorize(principal, corpus_id, "read")
        with self.layers.registry.transaction(self.scope) as tx:
            raw = tx.get(self.scope, "binding", corpus_id)
        if raw is None:
            raise LayerError("NOT_FOUND", "layer corpus binding does not exist")
        view = LayerBindingView.model_validate(raw)
        self.layers.descriptor(principal, view.binding.collection_id, view.binding.layer_id)
        return view

    def search(self, principal, condition, *, source_snapshot_id=None, require_current=False):
        retrieval = self.enabled()
        binding = self.get(principal, condition.corpus_id)
        if condition.profile_id != binding.binding.profile_id:
            raise LayerError("INCOMPATIBLE_SPACE", "query profile differs from the layer binding")
        if bool(source_snapshot_id) != bool(condition.snapshot_id):
            raise LayerError(
                "INCOMPLETE_SNAPSHOT", "vector and layer snapshots must be supplied together"
            )
        if source_snapshot_id:
            snapshot, _ = self.layers.snapshots.get(
                principal, source_snapshot_id, require_current=True
            )
            pins = {
                p.record_revision
                for p in snapshot.manifest.sources
                if (p.collection_id, p.layer_id)
                == (binding.binding.collection_id, binding.binding.layer_id)
            }
            # Vector certificates cover current membership, never retained history.
            with retrieval.lifecycle.registry.transaction(condition.corpus_id) as tx:
                members = tx.page(condition.corpus_id, "source", limit=1000)
                overflow = members and tx.page(
                    condition.corpus_id, "source", after=members[-1][0], limit=1
                )
            if overflow:
                raise LayerError("BUDGET_EXHAUSTED", "paired inventory exceeds source budget")
            import json

            vector_pins = {
                json.loads(row["source"]["metadata_json"])["pin"]["record_revision"]
                for _, row in members
                if row["eligible"] and row["source"]["authority"] == AUTHORITY
            }
            if vector_pins != pins:
                raise LayerError("INCOMPLETE_SNAPSHOT", "paired snapshots differ in membership")
        body = RetrievalSearch(
            corpus_id=condition.corpus_id,
            profile_id=condition.profile_id,
            queries={key: VectorQuery(values=values) for key, values in condition.queries.items()},
            limit=condition.max_candidates,
            snapshot_id=condition.snapshot_id,
            require_current=require_current,
        )
        with self.source.context(principal):
            return retrieval.search(principal, body)

    def run(self, principal, pipeline, *args, **kwargs):
        """Worker entry: caller must already be admitted by the execution grant."""
        if pipeline.sources.get(AUTHORITY) is not self.source:
            raise LayerError("INVALID_SOURCE", "worker must use the bound source adapter")
        with self.source.context(principal):
            return pipeline.run(*args, **kwargs)

    def worker_pipeline(self, pipeline, *, resolve_principal):
        """Adapt #20's worker with a private per-job grant/owner resolver.

        No identity is inferred merely from a stored owner ID. The operator's
        resolver must re-admit the grant; Pipeline.admit still gates each stage.
        """
        bridge = self

        class ScopedPipeline:
            lifecycle = pipeline.lifecycle

            def run(self, corpus_id, job_id, *args, **kwargs):
                job = pipeline.lifecycle.job(corpus_id, job_id)
                if job["request"]["source"]["authority"] != AUTHORITY:
                    return pipeline.run(corpus_id, job_id, *args, **kwargs)
                try:
                    principal = resolve_principal(job)
                    if (
                        principal is None
                        or bridge.retrieval.actor(principal) != job["request"]["owner_id"]
                    ):
                        raise LayerError(
                            "FORBIDDEN", "worker source caller does not match admitted owner"
                        )
                    if "services:read" not in principal.scopes:
                        raise LayerError("FORBIDDEN", "worker source caller cannot read layers")
                except Exception as exc:
                    worker, budget = kwargs.get("worker"), kwargs.get("budget")
                    if worker and budget is not None:
                        # Claim first, as Worker does for a disabled contract, so
                        # worker_error records the outcome. An unclaimed job would
                        # stay queued and sort first on every pass, starving the
                        # queue. A denied grant pauses; other faults back off.
                        pipeline.lifecycle.claim(
                            corpus_id, job_id, worker, seconds=budget.lease_seconds
                        )
                    if isinstance(exc, LayerError):
                        raise RetrievalError("DISABLED_CAPABILITY", str(exc)) from None
                    raise
                return bridge.run(principal, pipeline, corpus_id, job_id, *args, **kwargs)

        return ScopedPipeline()

    def coverage(self, principal, corpus_id):
        view = self.get(principal, corpus_id)
        retrieval = self.enabled()
        profile = retrieval.profiles[view.binding.profile_id]
        # This is the same serving manifest used by #20, not a layer-owned index.
        captured = retrieval.reader._capture(corpus_id, profile)
        with self.source.context(principal):
            _, current = retrieval.reader._watermark(captured, strict=False)
        jobs = retrieval.corpus_page(principal, corpus_id, "job", limit=100)
        count = captured["source_count"]
        return {
            "binding": view.model_dump(mode="json"),
            "spaces": list(profile.spaces),
            "source_count": count,
            "eligible_sources": count if current else None,
            "missing_source_spaces": retrieval.reader._missing(captured),
            "searchable_vectors": sum(e["vectors"] for e in captured["spaces"].values()),
            "excluded_sources": 0 if current else None,
            "source_lag": not current,
            "membership_revision": captured["membership_revision"],
            "source_watermark": captured["source_watermark"],
            "jobs": jobs["items"],
            "jobs_truncated": jobs["next_after"] is not None,
            "contracts": {"profile": asdict(profile)},
        }

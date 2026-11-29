# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded typed semantic execution over reviewed mappings and exact source evidence."""

from __future__ import annotations

import json
import time

from geonemo.client.layers import SemanticJoin, SemanticResult, SourcePin, content_id

from . import predicates
from .adapters import read_pins
from .contracts import LayerError
from .fields import MISSING, value_at
from .provenance import pin_record


class SemanticPlanner:
    def __init__(self, layers, ontology):
        self.layers, self.ontology = layers, ontology

    def _snapshot(self, principal, query):
        if query.source_snapshot_id is None:
            return None, None
        snapshots = getattr(self.layers, "snapshots", None)
        if snapshots is None:
            raise LayerError("DISABLED_CAPABILITY", "source snapshots are unavailable")
        return snapshots.get(
            principal, query.source_snapshot_id, require_current=query.require_current
        )

    def _operations(self, principal, document, concept_id, condition, versions):
        mappings = [m for m in document.mappings if m.concept_id == concept_id]
        targets = sorted({(m.collection_id, m.layer_id) for m in mappings})
        if not targets or len(targets) > 8:
            raise LayerError("DISABLED_CAPABILITY", "concept requires one to eight mapped layers")
        self.ontology.validate(principal, document, mappings=mappings, versions=versions)
        operations = []
        for collection_id, layer_id in targets:
            version = versions.get((collection_id, layer_id)) if versions is not None else None
            layer = self.layers.descriptor(principal, collection_id, layer_id, version=version)
            selected = {
                m.property_id: m
                for m in mappings
                if (m.collection_id, m.layer_id) == (collection_id, layer_id)
            }
            caps = {"enumerate", "exact_read"}
            if condition.predicates:
                caps.add("attribute_query")
            for predicate in condition.predicates:
                mapping = selected.get(predicate.property_id)
                if mapping is None:
                    raise LayerError(
                        "INVALID_MAPPING", "required property is not mapped in every layer"
                    )
                if predicate.unit is not None and predicate.unit != mapping.unit:
                    raise LayerError(
                        "INCOMPATIBLE_UNITS", "unit conversion requires an explicit operation"
                    )
                predicates.attribute(MISSING, predicate.op, predicate.value)
            for name, capability in (
                ("spatial", "spatial_query"),
                ("temporal", "temporal_query"),
                ("lexical", "lexical_query"),
            ):
                predicate = getattr(condition, name)
                if predicate is None:
                    continue
                mapping = selected.get(predicate.property_id)
                if mapping is None:
                    raise LayerError("INVALID_MAPPING", "condition property is not mapped")
                caps.add(capability)
                if name == "spatial":
                    if mapping.crs is None or predicate.crs != mapping.crs:
                        raise LayerError(
                            "INCOMPATIBLE_CRS", "spatial predicates require the reviewed CRS"
                        )
                    predicates.geometry(predicate.geometry, predicate.crs)
                if name == "temporal" and (
                    mapping.time_basis is None or predicate.time_basis != mapping.time_basis
                ):
                    raise LayerError(
                        "INCOMPATIBLE_TIME", "temporal predicates require the reviewed time basis"
                    )
            for capability in sorted(caps):
                self.layers.authorize(principal, layer, capability)
                self.layers.adapter(layer, capability)
            operations.append(
                {
                    "collection_id": collection_id,
                    "layer_id": layer_id,
                    "layer_version": layer.version_id,
                    "mappings": {
                        key: value.model_dump(mode="json") for key, value in selected.items()
                    },
                }
            )
        return operations

    def plan(self, principal, query, *, snapshot=None):
        if snapshot is None and query.source_snapshot_id:
            snapshot, _ = self._snapshot(principal, query)
        versions = (
            {(x.collection_id, x.layer_id): x.layer_version for x in snapshot.manifest.layers}
            if snapshot
            else None
        )
        document = self.ontology.get(principal, query.ontology_version, published=True).document
        matches = [
            c
            for c in document.concepts
            if query.concept.casefold()
            in {c.id.casefold(), c.name.casefold(), *(s.casefold() for s in c.synonyms)}
        ]
        if len(matches) != 1:
            raise LayerError("AMBIGUOUS_CONCEPT", "term requires an explicit reviewed concept")
        concept = matches[0]
        operations = self._operations(principal, document, concept.id, query, versions)
        relations = []
        for condition in query.related:
            relationship = next(
                (r for r in document.relationships if r.id == condition.relationship_id), None
            )
            if relationship is None or relationship.source_concept != concept.id:
                raise LayerError("INVALID_RELATION", "relationship must leave the selected concept")
            if not relationship.source_property or not relationship.target_property:
                raise LayerError(
                    "DISABLED_CAPABILITY", "relationship has no reviewed executable properties"
                )
            targets = self._operations(
                principal, document, relationship.target_concept, condition, versions
            )
            for left in operations:
                for right in targets:
                    source = left["mappings"].get(relationship.source_property)
                    target = right["mappings"].get(relationship.target_property)
                    if source is None or target is None:
                        raise LayerError("INVALID_RELATION", "join properties are not mapped")
                    if relationship.predicate == "eq":
                        if source["unit"] != target["unit"]:
                            raise LayerError("INCOMPATIBLE_UNITS", "relationship units must agree")
                    elif source["crs"] is None or source["crs"] != target["crs"]:
                        raise LayerError("INCOMPATIBLE_CRS", "spatial relationship CRS must agree")
            relations.append(
                {"relationship": relationship.model_dump(mode="json"), "operations": targets}
            )
        return {
            "ontology_version": query.ontology_version,
            "operations": operations,
            "relations": relations,
            "query": query.model_dump(mode="json"),
        }

    @classmethod
    def _matches(cls, row, operation, condition, state):
        try:
            return cls._evaluate(row, operation, condition, state)
        except LayerError as exc:
            if exc.code not in predicates.SOURCE_VALUE_ERRORS:
                raise
            state["warnings"].add("INVALID_SOURCE_VALUES_EXCLUDED")
            return False, 0.0

    @staticmethod
    def _evaluate(row, operation, condition, state):
        mappings = operation["mappings"]

        def value(property_id):
            result = value_at(row.properties, mappings[property_id]["field"])
            if result is MISSING or result is None:
                state["missing_values"] += 1
            return result

        for predicate in condition.predicates:
            if not predicates.attribute(
                value(predicate.property_id), predicate.op, predicate.value
            ):
                return False, 0.0
        if condition.spatial is not None and not predicates.spatial(
            value(condition.spatial.property_id), condition.spatial, condition.spatial.crs
        ):
            return False, 0.0
        if condition.temporal is not None and not predicates.temporal(
            value(condition.temporal.property_id), condition.temporal
        ):
            return False, 0.0
        if condition.lexical is not None:
            return predicates.lexical(value(condition.lexical.property_id), condition.lexical)
        return True, 0.0

    def _eligible(self, principal, row, state, snapshot_records):
        # Exclude stale derived outputs before matching or joining, so an ineligible
        # join target can never displace an eligible alternative for the same source.
        dependencies = getattr(self.layers, "derived_outputs", None)
        if dependencies is None or snapshot_records is not None:
            return True
        if dependencies.eligible(principal, row):
            return True
        state["ineligible"].add(row.revision_id)
        state["warnings"].add("STALE_DERIVED_OUTPUT_EXCLUDED")
        return False

    def _scan(self, principal, operations, condition, query, state, snapshot_records):
        selected = []
        for operation in operations:
            collection_id, layer_id = operation["collection_id"], operation["layer_id"]
            after = ""
            while True:
                if time.monotonic() > state["deadline"]:
                    raise LayerError("BUDGET_EXHAUSTED", "semantic execution deadline exceeded")
                remaining = query.max_records - state["scanned"]
                if remaining <= 0:
                    state["warnings"].add("SCAN_BUDGET_EXHAUSTED")
                    state["partial"] = True
                    break
                if snapshot_records is not None:
                    rows = [
                        r
                        for r in snapshot_records
                        if (r.collection_id, r.layer_id) == (collection_id, layer_id)
                    ]
                    if len(rows) > remaining:
                        state["warnings"].add("SCAN_BUDGET_EXHAUSTED")
                        state["partial"] = True
                    rows = rows[:remaining]
                    next_cursor = None
                else:
                    page = self.layers.page(
                        principal, collection_id, layer_id, after=after, limit=min(100, remaining)
                    )
                    rows, next_cursor = page.items, page.next_cursor
                    key = (collection_id, layer_id)
                    previous = state["watermarks"].setdefault(key, page.source_watermark)
                    if previous != page.source_watermark:
                        raise LayerError("CONFLICT", "source membership changed during query")
                    if page.source_watermark is None:
                        state["partial"] = True
                        state["warnings"].add("MEMBERSHIP_WATERMARK_UNAVAILABLE")
                state["scanned"] += len(rows)
                state["observed"].extend(rows)
                for row in rows:
                    if row.layer_version != operation["layer_version"]:
                        raise LayerError("STALE_MAPPING", "layer changed during semantic execution")
                    if not self._eligible(principal, row, state, snapshot_records):
                        continue
                    matches, score = self._matches(row, operation, condition, state)
                    if matches:
                        selected.append((row, operation))
                        if condition.lexical is not None:
                            state["scores"][row.revision_id] = {"lexical_term_matches": score}
                if next_cursor is None:
                    break
                after = next_cursor
        return selected

    def _join(self, left, right, relationship, state, query):
        pairs = []
        kept = []
        for source, source_operation in left:
            for target, target_operation in right:
                if time.monotonic() > state["deadline"]:
                    raise LayerError("BUDGET_EXHAUSTED", "semantic execution deadline exceeded")
                state["join_pairs"] += 1
                if state["join_pairs"] > query.max_join_pairs:
                    state["partial"] = True
                    state["warnings"].add("JOIN_BUDGET_EXHAUSTED")
                    return kept, pairs
                a = source_operation["mappings"][relationship["source_property"]]
                b = target_operation["mappings"][relationship["target_property"]]
                av, bv = (
                    value_at(source.properties, a["field"]),
                    value_at(target.properties, b["field"]),
                )
                if av is MISSING or av is None or bv is MISSING or bv is None:
                    continue
                if relationship["predicate"] == "eq":
                    match = predicates.attribute(av, "eq", bv)
                else:
                    try:
                        match = bool(
                            getattr(predicates.geometry(av, a["crs"]), relationship["predicate"])(
                                predicates.geometry(bv, b["crs"])
                            )
                        )
                    except LayerError as exc:
                        if exc.code not in predicates.SOURCE_VALUE_ERRORS:
                            raise
                        state["warnings"].add("INVALID_SOURCE_VALUES_EXCLUDED")
                        continue
                if match:
                    kept.append((source, source_operation))
                    pairs.append((relationship["id"], source, target))
                    break
        return kept, pairs

    def search(self, principal, query):
        snapshot, snapshot_records = self._snapshot(principal, query)
        started = time.monotonic()
        plan = self.plan(principal, query, snapshot=snapshot)
        state = {
            "scanned": 0,
            "partial": False,
            "warnings": set(),
            "observed": [],
            "watermarks": {},
            "scores": {},
            "missing_values": 0,
            "join_pairs": 0,
            "ineligible": set(),
            "deadline": started + query.max_seconds,
        }
        selected = self._scan(principal, plan["operations"], query, query, state, snapshot_records)
        joins = []
        for condition, relation in zip(query.related, plan["relations"], strict=True):
            targets = self._scan(
                principal, relation["operations"], condition, query, state, snapshot_records
            )
            selected, pairs = self._join(selected, targets, relation["relationship"], state, query)
            joins.extend(pairs)
        if query.vector is not None:
            bridge = getattr(self.layers, "retrieval_bridge", None)
            if bridge is None:
                raise LayerError("DISABLED_CAPABILITY", "shared layer retrieval is unavailable")
            binding = bridge.get(principal, query.vector.corpus_id)
            mapped = {(o["collection_id"], o["layer_id"]) for o in plan["operations"]}
            if (binding.binding.collection_id, binding.binding.layer_id) not in mapped:
                raise LayerError(
                    "INVALID_MAPPING", "vector binding is outside the selected concept"
                )
            retrieval = bridge.search(
                principal,
                query.vector,
                source_snapshot_id=query.source_snapshot_id,
                require_current=query.require_current,
            )
            ranks = {}
            for rank, item in enumerate(retrieval["items"], 1):
                for match in item["matches"]:
                    pin = SourcePin.model_validate(
                        json.loads(match["source"]["metadata_json"])["pin"]
                    )
                    ranks.setdefault(pin.record_revision, (rank, item["score"]))
            selected = [(r, o) for r, o in selected if r.revision_id in ranks]
            for row, _ in selected:
                state["scores"].setdefault(row.revision_id, {})["vector_rrf"] = ranks[
                    row.revision_id
                ][1]
            # Lexical and vector scores have different units. Fuse only their ranks.
            lexical_rank = {
                r.revision_id: i
                for i, (r, _) in enumerate(
                    sorted(
                        selected,
                        key=lambda pair: (
                            -state["scores"]
                            .get(pair[0].revision_id, {})
                            .get("lexical_term_matches", 0),
                            pair[0].revision_id,
                        ),
                    ),
                    1,
                )
            }
            for row, _ in selected:
                score = 1 / (60 + ranks[row.revision_id][0])
                if query.lexical:
                    score += 1 / (60 + lexical_rank[row.revision_id])
                state["scores"][row.revision_id]["fused_rank_score"] = score
            selected.sort(
                key=lambda pair: (
                    -state["scores"][pair[0].revision_id]["fused_rank_score"],
                    pair[0].revision_id,
                )
            )
            state["partial"] |= retrieval["partial"] or retrieval["truncated"]
            if len(retrieval["items"]) == query.vector.max_candidates:
                state["partial"] = True
                state["warnings"].add("VECTOR_CANDIDATE_BUDGET_REACHED")
            if retrieval["partial"]:
                state["warnings"].add("VECTOR_COVERAGE_INCOMPLETE")
            if retrieval["truncated"]:
                state["warnings"].add("VECTOR_CANDIDATES_TRUNCATED")
        # Validate ALL observed rows, including nonmatches: changing a rejected
        # source into a match during execution must not produce false completeness.
        observed = {r.revision_id: r for r in state["observed"]}
        historical = bool(snapshot) and not query.require_current and query.vector is None
        valid = set(observed)
        try:
            read_pins(
                self.layers,
                principal,
                [pin_record(r) for r in observed.values()],
                historical=historical,
            )
        except LayerError as exc:
            if exc.code not in {"STALE_SOURCE", "NOT_FOUND"}:
                raise
            if snapshot:
                raise LayerError("INCOMPLETE_SNAPSHOT", "snapshot changed during query") from None
            state["partial"] = True
            state["warnings"].add("SOURCE_CHANGED")
            valid = set()
            for row in observed.values():
                try:
                    read_pins(self.layers, principal, [pin_record(row)])
                except LayerError as changed:
                    if changed.code not in {"STALE_SOURCE", "NOT_FOUND"}:
                        raise
                else:
                    valid.add(row.revision_id)
        for (collection_id, layer_id), watermark in state["watermarks"].items():
            current = self.layers.descriptor(principal, collection_id, layer_id)
            if self.layers.watermark(principal, current) != watermark:
                state["partial"] = True
                state["warnings"].add("SOURCE_CHANGED")
        if self.plan(principal, query, snapshot=snapshot) != plan:
            raise LayerError("STALE_MAPPING", "semantic plan changed during execution")
        if snapshot:
            self._snapshot(principal, query)  # recheck assets and revocation after work
        dependencies = getattr(self.layers, "derived_outputs", None)
        if dependencies is not None and snapshot is None:
            valid -= state["ineligible"]
            for row in observed.values():
                if row.revision_id in valid and not dependencies.eligible(principal, row):
                    # Became stale after it was matched or joined: results may be lost.
                    valid.discard(row.revision_id)
                    state["partial"] = True
                    state["warnings"].update({"STALE_DERIVED_OUTPUT_EXCLUDED", "SOURCE_CHANGED"})
        selected = [(r, o) for r, o in selected if r.revision_id in valid]
        for condition in query.related:
            supported = {
                a.revision_id
                for name, a, b in joins
                if name == condition.relationship_id and b.revision_id in valid
            }
            selected = [(r, o) for r, o in selected if r.revision_id in supported]
        if time.monotonic() > state["deadline"]:
            raise LayerError("BUDGET_EXHAUSTED", "semantic execution deadline exceeded")
        if query.require_complete and state["partial"]:
            raise LayerError("INCOMPLETE_QUERY", "required source coverage is incomplete")
        evidence = [r for r, _ in selected[: query.limit]]
        returned = {r.revision_id for r in evidence}
        # Every related condition is existential, with one exact supporting pair
        # per returned root. This does not claim to enumerate all related records.
        relevant = [
            (name, a, b)
            for name, a, b in joins
            if a.revision_id in returned and b.revision_id in valid
        ]
        related = {b.revision_id: b for _, _, b in relevant}
        result = SemanticResult(
            ontology_version=query.ontology_version,
            plan_id=content_id("semantic-plan", plan),
            evidence=evidence,
            source_pins=[pin_record(r) for r in evidence],
            scanned=state["scanned"],
            partial=state["partial"],
            truncated=len(selected) > query.limit,
            warnings=sorted(state["warnings"]),
            source_snapshot_id=query.source_snapshot_id,
            historical=historical,
            related_evidence=list(related.values()),
            joins=[
                SemanticJoin(relationship_id=name, source=pin_record(a), target=pin_record(b))
                for name, a, b in relevant
            ],
            channel_scores={
                key: value for key, value in state["scores"].items() if key in returned
            },
            coverage={
                "observed_sources": len(observed),
                "valid_sources": len(valid),
                "missing_predicate_values": state["missing_values"],
                "join_pairs": state["join_pairs"],
            },
        )
        if len(result.model_dump_json().encode()) > 2 * 1024 * 1024:
            raise LayerError("BUDGET_EXHAUSTED", "semantic response exceeds the byte budget")
        return result

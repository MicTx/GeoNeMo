# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared-space AiSAQ projection with bounded cross-source construction batches.

PyMilvus is an optional host integration, imported only by explicit provisioning.
Original vectors always come from the artifact store, never Milvus vector reads.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass

from .contracts import Candidate, Generation, RetrievalError, canonical, identity
from .filtering import METADATA_FIELDS, predicate, projected_metadata
from .pipeline import artifact_ref
from .serving import begin_barrier, finish_barrier, selection_key


@dataclass(frozen=True)
class AisaqPolicy:
    # Only dimensions exercised by the checked-in feasibility probe.
    dimensions: tuple[int, ...] = (32, 1024, 2048)
    min_batch: int = 1024
    max_batch: int = 8192
    lease_seconds: int = 600

    def __post_init__(self):
        object.__setattr__(self, "dimensions", tuple(self.dimensions))
        if not self.dimensions or set(self.dimensions) - {32, 1024, 2048}:
            raise ValueError("this qualified candidate supports dimensions 32, 1024 and 2048")
        if not 1024 <= self.min_batch <= self.max_batch <= 8192:
            raise ValueError("AiSAQ construction requires bounded batches of 1024..8192 vectors")
        if not 60 <= self.lease_seconds <= 3600:
            raise ValueError("invalid construction lease")


class MilvusBatchIndex:
    name = "milvus-aisaq-v2.6.25-active-v1"
    candidate_limit = 240

    def __init__(
        self, client, registry, store, *, admit, verify_build, policy=AisaqPolicy(), clock=time.time
    ):
        self.client, self.registry, self.store = client, registry, store
        self.admit, self.verify_build, self.policy, self.clock = admit, verify_build, policy, clock

    def _scope(self, space):
        if (
            space.dimension not in self.policy.dimensions
            or space.dtype != "float32"
            or space.metric != "squared_l2"
        ):
            raise RetrievalError(
                "INCOMPATIBLE_SPACE", "space is outside the qualified AiSAQ contract"
            )
        key = identity("projection", [space.id, self.name])
        return key, "geonemo_space_" + key.split("_")[-1]

    def provision(self, space):
        """Explicit host-local setup, never performed by a public request."""
        from pymilvus import DataType

        scope, collection = self._scope(space)
        with self.registry.transaction(scope) as tx:
            if tx.get(scope, "configuration", "space"):
                return collection
            if self.client.has_collection(collection):
                raise RetrievalError("CONFLICT", "unowned physical collection already exists")
            schema = self.client.create_schema(auto_id=False, enable_dynamic_field=False)
            schema.add_field("id", DataType.VARCHAR, is_primary=True, max_length=128)
            schema.add_field("generation", DataType.VARCHAR, max_length=128)
            schema.add_field("artifact", DataType.VARCHAR, max_length=128)
            schema.add_field("vector", DataType.FLOAT_VECTOR, dim=space.dimension)
            schema.add_field("corpus", DataType.VARCHAR, max_length=128)
            schema.add_field("active", DataType.BOOL)
            schema.add_field("authority", DataType.VARCHAR, max_length=128)
            schema.add_field("source_id", DataType.VARCHAR, max_length=4096)
            schema.add_field("media_type", DataType.VARCHAR, max_length=256)
            schema.add_field("metadata", DataType.JSON)
            schema.add_field("metadata_types", DataType.JSON)
            schema.add_field(
                "metadata_keys",
                DataType.ARRAY,
                element_type=DataType.VARCHAR,
                max_capacity=len(METADATA_FIELDS),
                max_length=128,
            )
            self.client.create_collection(collection, schema=schema, consistency_level="Strong")
            self.client.alter_collection_properties(
                collection, {"collection.autocompaction.enabled": "false"}
            )
            params = self.client.prepare_index_params()
            params.add_index(
                field_name="vector",
                index_type="AISAQ",
                metric_type="L2",
                params={
                    "max_degree": 32,
                    "search_list_size": 64,
                    "inline_pq": 0,
                    "pq_cache_size": 1024**3,
                    "rearrange": False,
                    "num_entry_points": 16,
                    "disk_pq_code_budget_gb_ratio": 0.0,
                },
            )
            for field in (
                "corpus",
                "active",
                "authority",
                "source_id",
                "media_type",
                "metadata_keys",
            ):
                params.add_index(field_name=field, index_type="INVERTED")
            for field in ("metadata", "metadata_types"):
                params.add_index(
                    field_name=field,
                    index_type="INVERTED",
                    index_name=field + "_public",
                    params={"json_path": field, "json_cast_type": "JSON"},
                )
            self.client.create_index(collection, params, timeout=60)
            tx.put(scope, "configuration", "space", asdict(space))
        return collection

    @staticmethod
    def _enqueue(tx, scope, generation_id, row, *, pending=True):
        """FIFO admission prevents retirements starving behind new generations."""
        sequence = tx.get(scope, "queue", "sequence") or {"next": 0}
        sequence["next"] += 1
        pending_key = f"{sequence['next']:020d}:{generation_id}"
        row["pending_key"] = pending_key
        tx.put(scope, "generation", generation_id, row)
        if pending:
            tx.put(scope, "pending", pending_key, {"generation_id": generation_id})
        tx.put(scope, "queue", "sequence", sequence)

    def build(self, corpus_id, revision, space, artifacts, store, *, job_id=None):
        """Stage immutable receipts. A separate bounded flush constructs the index."""
        scope, _ = self._scope(space)
        if not 1 <= len(artifacts) <= 256 or len({a.id for a in artifacts}) != len(artifacts):
            raise ValueError("invalid projection member batch")
        if any(a.space_id != space.id for a in artifacts):
            raise ValueError("projection member space differs")
        member_ids = tuple(a.id for a in artifacts)
        generation_id = identity(
            "generation", [corpus_id, space.id, revision, member_ids, self.name, job_id]
        )
        generation = Generation(generation_id, corpus_id, space.id, revision, member_ids, self.name)
        source = artifacts[0].representation.source
        if any(a.representation.source != source for a in artifacts):
            raise ValueError("one generation must belong to one source revision")
        with self.registry.transaction(scope) as tx:
            if canonical(tx.get(scope, "configuration", "space")) != canonical(asdict(space)):
                raise RetrievalError("DISABLED_CAPABILITY", "space projection is not provisioned")
            if job_id:
                retained = tx.get(scope, "job_generation", job_id)
                if retained:
                    generation_id = retained["generation_id"]
            existing = tx.get(scope, "generation", generation_id)
            if existing:
                raw = existing["generation"]
                if tuple(raw["artifact_ids"]) != member_ids or raw["corpus_id"] != corpus_id:
                    raise RetrievalError("CONFLICT", "retained construction intent differs")
                generation = Generation(**(raw | {"artifact_ids": tuple(raw["artifact_ids"])}))
                if existing["state"] != "staged":
                    return generation
            else:
                existing = {
                    "generation": asdict(generation),
                    "state": "staged",
                    "artifacts": [asdict(a) for a in artifacts],
                    "closures": [],
                    "job_id": job_id,
                }
                # Reserve FIFO order before selecting, but do not expose an
                # incompletely selected intent to a concurrent flusher.
                self._enqueue(tx, scope, generation_id, existing, pending=False)
                if job_id:
                    tx.put(scope, "job_generation", job_id, {"generation_id": generation_id})
        with self.registry.transaction(corpus_id) as tx:
            key = selection_key(source.key, space.id)
            selected = tx.get(corpus_id, "serving_selection", key)
            if selected is None or selected["pending_key"] <= existing["pending_key"]:
                previous = (tx.get(corpus_id, "serving_source", source.key) or {}).get(space.id)
                if previous and previous["generation_id"] != generation_id:
                    existing["closures"] = [
                        {"generation": previous["generation_id"], "artifact": raw}
                        for raw in previous["artifacts"]
                    ]
                tx.put(
                    corpus_id,
                    "serving_selection",
                    key,
                    {"generation_id": generation_id, "pending_key": existing["pending_key"]},
                )
        with self.registry.transaction(scope) as tx:
            staged = tx.get(scope, "generation", generation_id)
            if staged["state"] == "staged":
                staged["state"] = "pending"
                staged["closures"] = existing["closures"]
                tx.put(scope, "generation", generation_id, staged)
                tx.put(scope, "pending", staged["pending_key"], {"generation_id": generation_id})
        return generation

    def flush(self, space):
        """One admitted, fenced construction batch; interrupted upserts are replayable.

        verify_build must return operator-trusted evidence correlated to this batch,
        including a nonempty segment set and actual GPU construction. Index type
        alone is insufficient. Calls are outside registry transactions.
        """
        scope, collection = self._scope(space)
        with self.admit(space, "index"):
            self.recover(space)
            with self.registry.transaction(scope) as tx:
                lease = tx.get(scope, "build", "lease") or {"epoch": 0, "until": 0}
                if lease["until"] > self.clock():
                    raise RetrievalError("LEASE_HELD", "space construction is already leased")
                active = tx.get(scope, "build", "active")
                rows, count, after = [], 0, ""
                if active:
                    # Finish the captured batch before admitting newly staged generations.
                    for key in active["generation_ids"]:
                        row = tx.get(scope, "generation", key)
                        if not row or row["state"] not in {"pending", "ready", "superseded"}:
                            raise RetrievalError("CONFLICT", "construction membership changed")
                        rows.append((key, row))
                        count += (
                            len(row["artifacts"])
                            + len(row.get("closures", []))
                            + len(row.get("restores", []))
                        )
                else:
                    while count < self.policy.max_batch:
                        page = tx.page(scope, "pending", after=after, limit=256)
                        full = False
                        for _, pending in page:
                            key = pending["generation_id"]
                            row = tx.get(scope, "generation", key)
                            if (
                                count
                                + len(row["artifacts"])
                                + len(row.get("closures", []))
                                + len(row.get("restores", []))
                                > self.policy.max_batch
                            ):
                                full = True
                                break
                            rows.append((key, row))
                            count += (
                                len(row["artifacts"])
                                + len(row.get("closures", []))
                                + len(row.get("restores", []))
                            )
                        if full or len(page) < 256:
                            break
                        after = page[-1][0]
                # Count distinct replacement keys: a retire intent and a newer
                # source job can close the same obsolete rows in one batch.
                count = len(
                    {
                        identity("index_row", [generation_id, artifact_id])
                        for key, row in rows
                        for generation_id, artifact_id in (
                            [(key, raw["id"]) for raw in row["artifacts"]]
                            + [
                                (item["generation"], item["artifact"]["id"])
                                for item in row.get("closures", []) + row.get("restores", [])
                            ]
                        )
                    }
                )
                if count < self.policy.min_batch:
                    return {"state": "waiting", "vectors": count, "minimum": self.policy.min_batch}
                if active is None:
                    active = {
                        "batch_id": identity("index_batch", [key for key, _ in rows]),
                        "generation_ids": [key for key, _ in rows],
                        "flushed": False,
                    }
                    tx.put(scope, "build", "active", active)
                epoch = lease["epoch"] + 1
                tx.put(
                    scope,
                    "build",
                    "lease",
                    {"epoch": epoch, "until": self.clock() + self.policy.lease_seconds},
                )
            batch_id = active["batch_id"]
            if "activation" not in active:
                # Freeze eligibility before the first physical write. Replays
                # retain this exact decision even if a later job supersedes it.
                activation = {}
                for key, row in rows:
                    if row.get("retirement"):
                        continue
                    corpus_id = row["generation"]["corpus_id"]
                    source = artifact_ref(row["artifacts"][0]).representation.source
                    with self.registry.transaction(corpus_id) as tx:
                        selected = tx.get(
                            corpus_id, "serving_selection", selection_key(source.key, space.id)
                        )
                        job = tx.get(corpus_id, "job", row["job_id"]) if row.get("job_id") else None
                        activation[key] = selected is not None and selected["generation_id"] == key
                        if job and job["state"] in {"cancelled", "failed"}:
                            activation[key] = False
                active["activation"] = activation
                restorations, restoration_eligibility = {}, {}
                for key, row in rows:
                    eligible = []
                    for item in row.get("restores", []):
                        source = artifact_ref(item["artifact"]).representation.source
                        corpus_id = row["generation"]["corpus_id"]
                        cache_key = (
                            corpus_id,
                            source.key,
                            item["generation"],
                            row["resolves"]["generation_id"],
                        )
                        if cache_key not in restoration_eligibility:
                            with self.registry.transaction(corpus_id) as tx:
                                entry = (tx.get(corpus_id, "serving_source", source.key) or {}).get(
                                    space.id
                                )
                                selected = tx.get(
                                    corpus_id,
                                    "serving_selection",
                                    selection_key(source.key, space.id),
                                )
                            restore = bool(
                                entry
                                and entry.get("counted")
                                and entry["generation_id"] == item["generation"]
                            )
                            # A different ready replacement has already closed
                            # this predecessor. Its publication/cleanup barrier
                            # owns the transition; do not resurrect an old row.
                            if (
                                restore
                                and selected
                                and selected["generation_id"] != row["resolves"]["generation_id"]
                            ):
                                with self.registry.transaction(scope) as tx:
                                    newer = tx.get(scope, "generation", selected["generation_id"])
                                if newer and newer["state"] == "ready":
                                    restore = False
                            restoration_eligibility[cache_key] = restore
                        if restoration_eligibility[cache_key]:
                            eligible.append(item["artifact"]["id"])
                    restorations[key] = eligible
                active["restorations"] = restorations
                with self.registry.transaction(scope) as tx:
                    self._require_lease(tx, scope, epoch)
                    tx.put(scope, "build", "active", active)
            # An inactive replacement must not retire the published projection
            # it originally captured. There is no replacement publication to
            # restore that source's counted coverage. Count only actual writes.
            count = len(
                {
                    identity("index_row", [generation_id, artifact_id])
                    for key, row in rows
                    for generation_id, artifact_id in (
                        [(key, raw["id"]) for raw in row["artifacts"]]
                        + [
                            (item["generation"], item["artifact"]["id"])
                            for item in row.get("restores", [])
                            if item["artifact"]["id"] in active["restorations"].get(key, [])
                        ]
                        + (
                            [
                                (item["generation"], item["artifact"]["id"])
                                for item in row.get("closures", [])
                            ]
                            if row.get("retirement") or active["activation"].get(key)
                            else []
                        )
                    )
                }
            )
            if count < self.policy.min_batch:
                if active.get("barriers_started") or active["flushed"]:
                    raise RetrievalError("CONFLICT", "frozen construction membership differs")
                # Nothing physical has begun, so admit later genuine work on
                # the next pass instead of freezing a subminimum FIFO prefix.
                with self.registry.transaction(scope) as tx:
                    self._require_lease(tx, scope, epoch)
                    tx.delete(scope, "build", "active")
                    tx.put(scope, "build", "lease", {"epoch": epoch, "until": 0})
                return {"state": "waiting", "vectors": count, "minimum": self.policy.min_batch}
            # Admission and constructible membership precede the serving barrier.
            corpora = {}
            for key, row in rows:
                corpora.setdefault(row["generation"]["corpus_id"], []).append(key)
            if not active.get("barriers_started"):
                for corpus_id in sorted(corpora):
                    with self.registry.transaction(corpus_id) as tx:
                        begin_barrier(tx, corpus_id, batch_id, corpora[corpus_id])
                # Persist before physical writes. A completed worker may publish
                # before this frozen build's final cleanup transaction; replay
                # must not recreate its already-resolved publication barrier.
                active["barriers_started"] = True
                with self.registry.transaction(scope) as tx:
                    self._require_lease(tx, scope, epoch)
                    tx.put(scope, "build", "active", active)
            if not active["flushed"]:
                # A newer replacement's closure wins over recovery restoration
                # when both touch the same predecessor in one bounded batch.
                plan = {}
                for phase in ("restores", "artifacts", "closures"):
                    for key, row in rows:
                        if phase == "artifacts":
                            members = [
                                (key, raw, active["activation"].get(key, False))
                                for raw in row[phase]
                            ]
                        else:
                            members = [
                                (item["generation"], item["artifact"], phase == "restores")
                                for item in row.get(phase, [])
                                if (
                                    item["artifact"]["id"] in active["restorations"].get(key, [])
                                    if phase == "restores"
                                    else row.get("retirement") or active["activation"].get(key)
                                )
                            ]
                        for generation_id, raw, active_row in members:
                            plan[identity("index_row", [generation_id, raw["id"]])] = (
                                row["generation"]["corpus_id"],
                                generation_id,
                                artifact_ref(raw),
                                active_row,
                            )
                members = list(plan.values())
                for offset in range(0, len(members), 256):
                    batch = members[offset : offset + 256]
                    vectors = self.store.read_many(tuple(item[2] for item in batch), space)
                    records = []
                    for (corpus_id, generation_id, ref, active_row), vector in zip(
                        batch, vectors, strict=True
                    ):
                        source = ref.representation.source
                        records.append(
                            {
                                "id": identity("index_row", [generation_id, ref.id]),
                                "generation": generation_id,
                                "artifact": ref.id,
                                "corpus": corpus_id,
                                "active": active_row,
                                "authority": source.authority,
                                "source_id": source.source_id,
                                "media_type": source.media_type,
                                **projected_metadata(source),
                                "vector": vector,
                            }
                        )
                    self.client.upsert(collection, records)
                    records.clear()
                self.client.flush(collection, timeout=120)
                active.update(
                    flushed=True,
                    expected_rows=int(self.client.get_collection_stats(collection)["row_count"]),
                )
                with self.registry.transaction(scope) as tx:
                    self._require_lease(tx, scope, epoch)
                    tx.put(scope, "build", "active", active)
            expected_rows = active["expected_rows"]
            deadline = time.monotonic() + min(300, self.policy.lease_seconds)
            while True:
                description = self.client.describe_index(collection, "vector")
                scalar_names = set(self.client.list_indexes(collection)) - {"vector"}
                required_scalars = {
                    "corpus",
                    "active",
                    "authority",
                    "source_id",
                    "media_type",
                    "metadata_keys",
                    "metadata_public",
                    "metadata_types_public",
                }
                scalar_descriptions = [
                    self.client.describe_index(collection, name) for name in sorted(scalar_names)
                ]
                if (
                    description.get("state") == "Finished"
                    and int(description.get("pending_index_rows", 1)) == 0
                    and int(description.get("indexed_rows", 0)) >= max(count, expected_rows)
                    and scalar_names == required_scalars
                    and all(
                        item.get("state") == "Finished"
                        and int(item.get("pending_index_rows", 1)) == 0
                        and int(item.get("indexed_rows", 0)) >= expected_rows
                        for item in scalar_descriptions
                    )
                ):
                    break
                if time.monotonic() >= deadline:
                    raise RetrievalError("GENERATION_UNAVAILABLE", "AiSAQ construction timed out")
                time.sleep(0.25)
            with self.registry.transaction(scope) as tx:
                self._require_lease(tx, scope, epoch)
                active["index_description"] = description
                tx.put(scope, "build", "active", active)
            evidence = self.verify_build(collection, batch_id, description)
            if not isinstance(evidence, dict) or not (
                evidence.get("batch_id") == batch_id
                and evidence.get("collection") == collection
                and evidence.get("gpu_constructed") is True
                and isinstance(evidence.get("segment_ids"), list)
                and 1 <= len(evidence["segment_ids"]) <= 8192
                and all(type(segment) is int and segment > 0 for segment in evidence["segment_ids"])
                and len(set(evidence["segment_ids"])) == len(evidence["segment_ids"])
                and evidence.get("bundle_digest")
            ):
                raise RetrievalError(
                    "UNQUALIFIED_BUILD", "correlated GPU construction receipt missing"
                )
            self._load_attested(collection, evidence["segment_ids"])
            with self.registry.transaction(scope) as tx:
                self._require_lease(tx, scope, epoch)
                for key, row in rows:
                    row.update(
                        state="ready"
                        if row.get("retirement") or active["activation"].get(key)
                        else "superseded",
                        batch_id=batch_id,
                    )
                    tx.put(scope, "generation", key, row)
                    tx.delete(scope, "pending", row["pending_key"])
                    if not row.get("retirement") and row["state"] == "ready":
                        tx.put(scope, "publication", key, {"generation_id": key})
                tx.put(scope, "receipt", batch_id, evidence)

            # Trusted immutable staged receipts survive worker cancellation;
            # they are not proof of serving eligibility.
            for corpus_id in sorted(corpora):
                with self.registry.transaction(corpus_id) as tx:
                    for _key, row in rows:
                        if row["generation"]["corpus_id"] != corpus_id:
                            continue
                        for raw in row["artifacts"]:
                            existing = tx.get(corpus_id, "artifact", raw["id"])
                            if existing is not None and canonical(existing) != canonical(raw):
                                raise RetrievalError("CONFLICT", "staged artifact receipt differs")
                            tx.put(corpus_id, "artifact", raw["id"], raw)
                    retired = [
                        key
                        for key, row in rows
                        if (row.get("retirement") or row["state"] == "superseded")
                        and row["generation"]["corpus_id"] == corpus_id
                    ]
                    if retired:
                        finish_barrier(tx, corpus_id, batch_id, retired)
                    for _key, row in rows:
                        if row["generation"]["corpus_id"] == corpus_id and row.get("resolves"):
                            finish_barrier(
                                tx,
                                corpus_id,
                                row["resolves"]["batch_id"],
                                [row["resolves"]["generation_id"]],
                            )
            with self.registry.transaction(scope) as tx:
                self._require_lease(tx, scope, epoch)
                tx.delete(scope, "build", "active")
                tx.put(scope, "build", "lease", {"epoch": epoch, "until": 0})
            return {"state": "ready", "vectors": count, "batch_id": batch_id}

    def _load_attested(self, collection, segment_ids):
        """Background-only gate on the pinned server's actual query target."""
        # The pinned coordinator rejects refresh on a never-loaded collection.
        # First establish the load, then refresh an existing target explicitly.
        self.client.load_collection(collection, timeout=120)
        self.client.load_collection(collection, timeout=120, refresh=True)
        deadline = time.monotonic() + 120
        required_segments = set(segment_ids)
        while True:
            loaded = self.client._get_connection().get_query_segment_info(collection, timeout=30)
            if required_segments <= {int(segment.segmentID) for segment in loaded}:
                return
            if time.monotonic() >= deadline:
                raise RetrievalError(
                    "GENERATION_UNAVAILABLE", "attested segments have not entered serving view"
                )
            time.sleep(0.25)

    def _require_lease(self, tx, scope, epoch):
        lease = tx.get(scope, "build", "lease")
        if lease["epoch"] != epoch or lease["until"] <= self.clock():
            raise RetrievalError("LEASE_LOST", "space construction lease was lost")

    def _record(self, generation):
        scope = identity("projection", [generation.space_id, self.name])
        with self.registry.transaction(scope) as tx:
            return tx.get(scope, "generation", generation.id)

    def ready(self, generation):
        row = self._record(generation)
        if row and not row.get("retirement"):
            source = artifact_ref(row["artifacts"][0]).representation.source
            with self.registry.transaction(generation.corpus_id) as tx:
                selected = tx.get(
                    generation.corpus_id,
                    "serving_selection",
                    selection_key(source.key, generation.space_id),
                )
            if row["state"] == "superseded" or (
                selected and selected["generation_id"] != generation.id
            ):
                raise RetrievalError(
                    "SUPERSEDED_GENERATION", "a newer source projection was selected"
                )
        return bool(
            row
            and row["state"] == "ready"
            and canonical(row["generation"]) == canonical(asdict(generation))
        )

    def retire(self, corpus_id, space, source_key, *, keep_revision=None):
        """Stage a bounded obsolete source/space projection for admitted retirement."""
        with self.registry.transaction(corpus_id) as tx:
            entry = (tx.get(corpus_id, "serving_source", source_key) or {}).get(space.id)
        if not entry or entry["source_id"] == keep_revision:
            return
        scope, _ = self._scope(space)
        key = identity("retirement", [corpus_id, space.id, entry["generation_id"]])
        with self.registry.transaction(scope) as tx:
            if tx.get(scope, "generation", key):
                return
            generation = Generation(key, corpus_id, space.id, 0, (), self.name)
            self._enqueue(
                tx,
                scope,
                key,
                {
                    "generation": asdict(generation),
                    "state": "pending",
                    "artifacts": [],
                    "retirement": True,
                    "closures": [
                        {"generation": entry["generation_id"], "artifact": raw}
                        for raw in entry["artifacts"]
                    ],
                },
            )

    def search_corpus(self, corpus_id, space, vector, *, limit, filters=()):
        """One ANN call, then bounded trusted-receipt hydration. No vector reads."""
        if not 1 <= limit <= self.candidate_limit:
            raise RetrievalError(
                "BUDGET_EXHAUSTED", "AiSAQ supports at most 240 candidates per space"
            )
        _, collection = self._scope(space)
        expression = "corpus == " + json.dumps(corpus_id) + " and active == true"
        extra = predicate(filters)
        if extra:
            expression += " and " + extra
        hits = self.client.search(
            collection,
            data=[list(space.vector(vector))],
            anns_field="vector",
            limit=limit,
            filter=expression,
            output_fields=["artifact", "generation", "corpus", "active"],
            consistency_level="Strong",
            ignore_growing=True,
            search_params={
                "metric_type": "L2",
                "params": {"search_list_size": max(128, limit), "beamwidth": 8},
            },
        )[0]
        if len(hits) > limit:
            raise RetrievalError("INVALID_BACKEND_RESULT", "AiSAQ exceeded candidate budget")
        candidates = []
        with self.registry.transaction(corpus_id) as tx:
            for hit in hits:
                entity, distance = hit["entity"], hit["distance"]
                if (
                    entity.get("corpus") != corpus_id
                    or entity.get("active") is not True
                    or not math.isfinite(distance)
                    or distance < 0
                ):
                    raise RetrievalError("INVALID_BACKEND_RESULT", "AiSAQ serving row differs")
                raw = tx.get(corpus_id, "artifact", entity["artifact"])
                if raw is None or hit["id"] != identity(
                    "index_row", [entity["generation"], entity["artifact"]]
                ):
                    raise RetrievalError(
                        "INVALID_BACKEND_RESULT", "AiSAQ receipt or row identity differs"
                    )
                ref = artifact_ref(raw)
                entry = (
                    tx.get(corpus_id, "serving_source", ref.representation.source.key) or {}
                ).get(space.id)
                # Obsolete members may still be physically present while a small
                # retirement waits for a constructible batch. Candidate eligibility
                # handles them; never label their presence as complete filtered recall.
                if (
                    entry
                    and entry.get("counted")
                    and entry["generation_id"] != entity["generation"]
                ):
                    raise RetrievalError(
                        "INVALID_BACKEND_RESULT", "AiSAQ generation differs from serving receipt"
                    )
                candidates.append(Candidate(ref, -float(distance)))
        return candidates

    def recover(self, space, *, limit=256):
        """Stage cancelled/superseded ready work for admitted GPU retirement.

        This performs bounded metadata work only. The original barrier remains
        closed until a real constructible cleanup batch finishes. No lease expiry
        or elapsed time can make an unfinished publication searchable.
        """
        if not 1 <= limit <= 256:
            raise ValueError("recovery page exceeds budget")
        scope, _ = self._scope(space)
        with self.registry.transaction(scope) as tx:
            cursor = tx.get(scope, "recovery", "cursor") or {"after": ""}
            page = tx.page(scope, "publication", after=cursor["after"], limit=limit)
            rows = [(key, tx.get(scope, "generation", key)) for key, _ in page]
        for key, row in rows:
            corpus_id = row["generation"]["corpus_id"]
            source = artifact_ref(row["artifacts"][0]).representation.source
            with self.registry.transaction(corpus_id) as tx:
                pending = tx.get(corpus_id, "serving_pending", key)
                corpus = tx.get(corpus_id, "corpus", corpus_id)
                member = tx.get(corpus_id, "source", source.key)
                job = tx.get(corpus_id, "job", row["job_id"]) if row.get("job_id") else None
                stale = corpus is not None and (
                    not member or not member["eligible"] or member["revision_id"] != source.id
                )
                cancelled = job is not None and job["state"] in {"cancelled", "failed"}
                selected = tx.get(
                    corpus_id, "serving_selection", selection_key(source.key, space.id)
                )
                cancelled = cancelled or (selected is not None and selected["generation_id"] != key)
                if job is not None:
                    from .policies import policy_check

                    try:
                        policy_check(tx, corpus_id, job)
                    except RetrievalError:
                        cancelled = True
            with self.registry.transaction(scope) as tx:
                if not pending:
                    tx.delete(scope, "publication", key)
                elif stale or cancelled:
                    cleanup = identity("cleanup", [key, row["batch_id"]])
                    if not tx.get(scope, "generation", cleanup):
                        generation = Generation(cleanup, corpus_id, space.id, 0, (), self.name)
                        self._enqueue(
                            tx,
                            scope,
                            cleanup,
                            {
                                "generation": asdict(generation),
                                "state": "pending",
                                "artifacts": [],
                                "retirement": True,
                                "resolves": {"batch_id": row["batch_id"], "generation_id": key},
                                "closures": [
                                    {"generation": key, "artifact": raw} for raw in row["artifacts"]
                                ],
                                "restores": row.get("closures", []),
                            },
                        )
        with self.registry.transaction(scope) as tx:
            tx.put(
                scope, "recovery", "cursor", {"after": page[-1][0] if len(page) == limit else ""}
            )
        return len(rows)

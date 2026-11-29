# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One immutable producer release served by one explicitly selected Milvus index.

The pinned Parquet release is the original-vector store. PostgreSQL retains one
checksum receipt per fragment, not a duplicated document per vector. Only returned
candidates are resolved against those receipts and the authoritative original bytes.
Provision/import/build are explicit host-local operations; public access is read-only.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from dataclasses import asdict

from .contracts import (
    ArtifactRef,
    Representation,
    RetrievalError,
    canonical,
    identity,
)
from .datasets import flat_geometry
from .parquet import fragment_import, fragment_metadata
from .timing import measure


def _project(space, values):
    """Derive the L2 index geometry without changing authoritative FP32 originals."""
    import numpy as np

    vectors = np.asarray(values, dtype=np.float32)
    if space.metric != "cosine":
        return vectors
    # FP64 avoids overflow/underflow for finite FP32 originals. Only the derived
    # index/query copy is normalized; provenance and artifact checksums stay raw.
    precise = vectors.astype(np.float64)
    norms = np.linalg.norm(precise, axis=-1, keepdims=True)
    if not np.isfinite(precise).all() or not np.isfinite(norms).all() or (norms == 0).any():
        raise ValueError("cosine dataset vectors require finite nonzero components")
    return (precise / norms).astype(np.float32)


class DatasetCorpus:
    def __init__(self, service, client, *, admit, verify_build):
        self.service, self.client = service, client
        self.registry = service.lifecycle.registry
        self.authority = service.reader.sources["dataset"]
        self.admit, self.verify_build = admit, verify_build

    def binding(self, corpus_id):
        return self.registry.read_many(corpus_id, "dataset", ["binding"]).get("binding")

    def _current(self, binding):
        dataset = binding["dataset_id"]
        config = self.authority.configs.get(dataset)
        if config is None or config.manifest_sha256 != binding["dataset_revision"]:
            raise RetrievalError("SOURCE_UNAVAILABLE", "dataset release is no longer enabled")
        if config.index_type != binding.get("index_type", "AISAQ"):
            raise RetrievalError("INCOMPATIBLE_SPACE", "dataset index policy changed")
        try:
            manifest = self.authority.manifest(dataset)
        except (OSError, ValueError, KeyError):
            raise RetrievalError("SOURCE_UNAVAILABLE", "pinned dataset is unavailable") from None
        space = self.service.spaces.get(binding["space_id"])
        if space is None:
            raise RetrievalError("INCOMPATIBLE_SPACE", "dataset space is no longer enabled")
        if config.index_type == "FLAT" and not flat_geometry(manifest.get("rows"), space.dimension):
            raise RetrievalError(
                "INCOMPATIBLE_SPACE", "CPU FLAT requires fewer than 1024 vectors or bounded 2048D"
            )
        return manifest, space, self.service.recipes[space.preparation_id]

    def _save(self, corpus_id, binding, fragments=()):
        from time import time

        binding["updated_at"] = time()
        with self.registry.transaction(corpus_id) as tx:
            for ordinal, source in fragments:
                tx.put(corpus_id, "dataset_fragment", f"{ordinal:08x}", asdict(source))
                tx.put(
                    corpus_id,
                    "source",
                    source.key,
                    {
                        "source": asdict(source),
                        "revision_id": source.id,
                        "eligible": True,
                        "dataset_ordinal": ordinal,
                    },
                )
            tx.put(corpus_id, "dataset", "binding", binding)
            corpus = tx.get(corpus_id, "corpus", corpus_id)
            corpus.update(
                revision=1,
                source_watermark=binding["dataset_revision"],
                manifest_id=binding.get("manifest_id"),
                counts={
                    "sources": binding["fragments"],
                    "imported_sources": binding["next_fragment"],
                    "vectors": binding["vectors"],
                    "expected_vectors": binding["expected_vectors"],
                    "searchable_vectors": binding["vectors"] if binding["state"] == "ready" else 0,
                },
            )
            tx.put(corpus_id, "corpus", corpus_id, corpus)

    def provision(self, corpus_id, dataset_id, space_id, *, producer):
        """Capture the full immutable inventory; restart never adopts an unowned collection."""
        from pymilvus import DataType

        from geonemo.client import validate_project_id

        validate_project_id(corpus_id)

        if not self.service.allow_vector_imports or space_id in self.service.encoding_spaces:
            raise RetrievalError("DISABLED_CAPABILITY", "enable an import-only dataset space")
        manifest = self.authority.manifest(dataset_id)
        config = self.authority.configs[dataset_id]
        space = self.service.spaces[space_id]
        recipe = self.service.recipes[space.preparation_id]
        if (
            space.dtype != "float32"
            or space.metric not in {"squared_l2", "cosine"}
            or space.dimension not in {32, 1024, 2048}
            or recipe.preparer != "external-vectors"
            or json.loads(recipe.parameters_json).get("embedding_contract")
            != manifest.get("embedding_contract")
            or (
                space.weights_digest is None
                and space.compatibility != "producer-snapshot:" + config.manifest_sha256
            )
        ):
            raise RetrievalError("INCOMPATIBLE_SPACE", "dataset contract differs from its space")
        expected = manifest.get("rows")
        if type(expected) is not int or expected < 1 or not 0 < len(manifest["fragments"]) < 2**31:
            raise ValueError("dataset requires a nonempty inventory and exact row count")
        if not producer or len(producer) > 256:
            raise ValueError("invalid producer identity")
        if config.index_type == "FLAT" and not flat_geometry(expected, space.dimension):
            raise RetrievalError(
                "INCOMPATIBLE_SPACE", "CPU FLAT requires fewer than 1024 vectors or bounded 2048D"
            )
        release_parts = [corpus_id, dataset_id, config.manifest_sha256, space_id, producer]
        # Existing published AiSAQ releases keep their original immutable identities.
        # Explicit CPU FLAT never adopts or silently replaces one of those indexes.
        if config.index_type == "FLAT":
            release_parts.append({"index_type": "FLAT"})
        release = identity("dataset", release_parts)
        desired = {
            "dataset_id": dataset_id,
            "dataset_revision": config.manifest_sha256,
            "space_id": space_id,
            "producer": producer,
            "release": release,
            "collection": "geonemo_dataset_" + release.split("_")[1],
            "fragments": len(manifest["fragments"]),
            "expected_vectors": expected,
            "index_type": config.index_type,
        }
        with self.registry.exclusive(corpus_id):
            binding = self.binding(corpus_id)
            if binding is None:
                if self.client.has_collection(desired["collection"]):
                    raise RetrievalError("CONFLICT", "unowned physical collection already exists")
                # The binding and corpus are one transaction. Physical creation follows,
                # so a crash can safely resume a collection owned by this exact binding.
                with self.registry.transaction(corpus_id) as tx:
                    if tx.get(corpus_id, "corpus", corpus_id):
                        raise RetrievalError("CONFLICT", "corpus already exists")
                    binding = desired | {"state": "provisioning", "next_fragment": 0, "vectors": 0}
                    tx.put(corpus_id, "dataset", "binding", binding)
                    tx.put(
                        corpus_id,
                        "corpus",
                        corpus_id,
                        {
                            "id": corpus_id,
                            "maintained": False,
                            "automatic": False,
                            "revision": 1,
                            "source_watermark": config.manifest_sha256,
                            "manifest_id": None,
                            "counts": {"sources": desired["fragments"]},
                        },
                    )
            elif any(
                binding.get(k, "AISAQ" if k == "index_type" else None) != v
                for k, v in desired.items()
            ):
                raise RetrievalError("CONFLICT", "corpus captures a different dataset release")
            if binding["state"] == "provisioning":
                if not self.client.has_collection(binding["collection"]):
                    schema = self.client.create_schema(auto_id=False, enable_dynamic_field=False)
                    schema.add_field("id", DataType.INT64, is_primary=True)
                    schema.add_field("vector", DataType.FLOAT_VECTOR, dim=space.dimension)
                    self.client.create_collection(
                        binding["collection"], schema=schema, consistency_level="Strong"
                    )
                # Freeze the projection lifecycle: automatic compaction must not
                # initiate new GPU builds after the explicit build admission ends.
                self.client.alter_collection_properties(
                    binding["collection"], {"collection.autocompaction.enabled": "false"}
                )
                binding["state"] = "importing"
                self._save(corpus_id, binding)
            return self.status(corpus_id)

    def status(self, corpus_id):
        binding = self.binding(corpus_id)
        if binding is None:
            raise RetrievalError("NOT_FOUND", "dataset corpus does not exist")
        self._current(binding)
        return {
            key: binding[key]
            for key in (
                "dataset_id",
                "space_id",
                "state",
                "fragments",
                "next_fragment",
                "vectors",
                "expected_vectors",
            )
        } | {"index_type": binding.get("index_type", "AISAQ")}

    def _vectors(self, binding, ordinal):
        """Validate an entire fragment with column operations, without per-vector receipts."""
        import numpy as np
        import pyarrow as pa
        import pyarrow.parquet as pq

        manifest, space, recipe = self._current(binding)
        name = manifest["fragments"][ordinal]
        source = self.authority.source(binding["dataset_id"], name)
        path, _ = self.authority.fragment(binding["dataset_id"], name)
        parquet = pq.ParquetFile(path)
        if (
            sum(
                parquet.metadata.row_group(i).total_byte_size
                for i in range(parquet.metadata.num_row_groups)
            )
            > 64 * 1024**2
        ):
            raise ValueError("fragment exceeds the decoded batch budget")
        vector_type = parquet.schema_arrow.field("vector").type
        if not (
            pa.types.is_fixed_size_list(vector_type)
            and vector_type.list_size == space.dimension
            and vector_type.value_type == pa.float32()
        ):
            raise ValueError("dataset vectors require fixed-size FP32 encoding")
        table = parquet.read(columns=["vector", "embedding_contract", "chip_id"])
        if len(table) != json.loads(source.metadata_json)["vector_count"]:
            raise ValueError("fragment row count changed")
        column = table["vector"].combine_chunks()
        if column.null_count or column.values.null_count:
            raise ValueError("dataset vectors cannot contain nulls")
        vectors = column.values.to_numpy().reshape(-1, space.dimension)
        if not np.isfinite(vectors).all():
            raise ValueError("dataset vectors require finite components")
        if (
            space.metric != "cosine"
            and "normalized" in space.output
            and not np.all(np.abs(np.linalg.norm(vectors.astype(np.float64), axis=1) - 1) <= 2e-6)
        ):
            raise ValueError("dataset vectors differ from normalized space")
        expected = json.loads(recipe.parameters_json)["embedding_contract"]
        for contract, chip_id in zip(
            table["embedding_contract"].to_pylist(), table["chip_id"].to_pylist(), strict=True
        ):
            if isinstance(contract, str):
                contract = json.loads(contract)
            if contract != expected or not isinstance(chip_id, str) or not chip_id:
                raise ValueError("dataset row lacks its declared contract or chip identity")
        if self.authority.source(binding["dataset_id"], name) != source:
            raise RetrievalError("STALE_SOURCE", "dataset changed during import")
        return source, [
            {"id": ordinal * 256 + row, "vector": vector} for row, vector in enumerate(vectors)
        ]

    def ingest(self, corpus_id, *, limit=32):
        """Resume after the last durable group. Stable primary keys make replay safe."""
        if not 1 <= limit <= 1000000:
            raise ValueError("invalid fragment limit")
        with self.registry.exclusive(corpus_id):
            binding = self.binding(corpus_id)
            if binding is None or binding["state"] != "importing":
                raise RetrievalError("CONFLICT", "dataset is not open for import")
            _, space, _ = self._current(binding)
            end = min(binding["next_fragment"] + limit, binding["fragments"])
            while binding["next_fragment"] < end:
                records, fragments = [], []
                ordinal = binding["next_fragment"]
                # At most 4,096 vectors per RPC; Milvus owns segment sizing. Never
                # flush per fragment or create a physical collection per source.
                while ordinal < end and len(records) <= 4096 - 256:
                    source, rows = self._vectors(binding, ordinal)
                    if space.metric == "cosine":
                        projected = _project(space, [row["vector"] for row in rows])
                        rows = [
                            {"id": row["id"], "vector": vector.tolist()}
                            for row, vector in zip(rows, projected, strict=True)
                        ]
                    records.extend(rows)
                    fragments.append((ordinal, source))
                    ordinal += 1
                self.client.upsert(binding["collection"], records, timeout=120)
                binding["next_fragment"] = ordinal
                binding["vectors"] += len(records)
                self._save(corpus_id, binding, fragments)
                yield self.status(corpus_id)

    def build(self, corpus_id):
        """Publish the selected policy with its own CPU or GPU construction evidence."""
        with self.registry.exclusive(corpus_id):
            binding = self.binding(corpus_id)
            if binding is None:
                raise RetrievalError("NOT_FOUND", "dataset corpus does not exist")
            _, space, _ = self._current(binding)
            if binding.get("index_type", "AISAQ") == "FLAT":
                return self._build_flat(corpus_id, binding, space)
            if binding["state"] == "ready":
                # Recovery of an already qualified index needs no GPU admission.
                self.client.load_collection(binding["collection"], timeout=3600)
                return self.status(corpus_id)

            if (
                binding["state"] not in {"importing", "compacting", "building"}
                or binding["next_fragment"] != binding["fragments"]
                or binding["vectors"] != binding["expected_vectors"]
            ):
                raise RetrievalError("INCOMPLETE_SNAPSHOT", "complete dataset import is required")
            with self.admit(space, "index"):
                collection = binding["collection"]
                if binding["state"] == "importing":
                    self.client.flush(collection, timeout=300)
                    binding.update(
                        state="compacting", batch_id=identity("index_batch", [binding["release"]])
                    )
                    self._save(corpus_id, binding)
                if binding["state"] == "compacting":
                    self._compact(corpus_id, binding)
                params = self.client.prepare_index_params()
                params.add_index(
                    field_name="vector",
                    index_type="AISAQ",
                    metric_type="L2",
                    params={
                        "max_degree": 32,
                        "search_list_size": 64,
                        # The pinned engine fills spare sector space at zero and
                        # caches navigation codes in RAM, avoiding extra SSD reads.
                        "inline_pq": 0,
                        "pq_cache_size": 1024**3,
                        "rearrange": False,
                        "num_entry_points": 16,
                        "disk_pq_code_budget_gb_ratio": 0.0,
                    },
                )
                # Keep GPU admission throughout construction. Milvus manages segment
                # builds; this host-local command waits and can be resumed after exit.
                self.client.create_index(collection, params, sync=True)
                description = self.client.describe_index(collection, "vector")
                if not (
                    description.get("state") == "Finished"
                    and int(description.get("pending_index_rows", 1)) == 0
                    and int(description.get("indexed_rows", 0)) >= binding["vectors"]
                ):
                    raise RetrievalError(
                        "GENERATION_UNAVAILABLE", "complete dataset index is not ready"
                    )
                # Persist the exact description so the operator can supply the existing
                # correlated receipt. Retrying publication never repeats ingestion.
                binding["index_description"] = description
                self._save(corpus_id, binding)
                evidence = self.verify_build(collection, binding["batch_id"], description)
                if not isinstance(evidence, dict) or not (
                    evidence.get("batch_id") == binding["batch_id"]
                    and evidence.get("collection") == collection
                    and evidence.get("gpu_constructed") is True
                    and evidence.get("segment_ids")
                    and evidence.get("bundle_digest")
                ):
                    raise RetrievalError(
                        "UNQUALIFIED_BUILD", "correlated GPU construction receipt missing"
                    )
                self.client.load_collection(collection, timeout=3600)
                count = self.client.query(collection, filter="", output_fields=["count(*)"])[0]
                if int(count["count(*)"]) != binding["expected_vectors"]:
                    raise RetrievalError("INCOMPLETE_SNAPSHOT", "Milvus logical row count differs")
                binding.update(
                    state="ready",
                    receipt=evidence,
                    manifest_id=identity(
                        "manifest", [binding["release"], binding["vectors"], binding["batch_id"]]
                    ),
                )
                self._current(binding)
                self._save(corpus_id, binding)
                return self.status(corpus_id)

    def _compact(self, corpus_id, binding):
        """Resume the same server job, including replayed upsert tombstones."""
        if "compaction_id" not in binding:
            binding["compaction_id"] = self.client.compact(binding["collection"])
            self._save(corpus_id, binding)
        while True:
            state = self.client.get_compaction_state(binding["compaction_id"])
            if state == "Completed":
                break
            if state != "Executing":
                raise RetrievalError("GENERATION_UNAVAILABLE", "dataset compaction failed")
            time.sleep(1)
        binding["state"] = "building"
        self._save(corpus_id, binding)

    @staticmethod
    def _flat_receipt(binding):
        receipt = binding.get("receipt", {})
        if not (
            receipt.get("kind") == "milvus-flat-cpu-v1"
            and receipt.get("index_type") == "FLAT"
            and receipt.get("metric_type") == "L2"
            and receipt.get("collection") == binding["collection"]
            and receipt.get("batch_id") == binding.get("batch_id")
            and receipt.get("gpu_constructed") is False
            and receipt.get("logical_rows") == binding["expected_vectors"]
            and receipt.get("self_check_count") == min(3, binding["expected_vectors"])
            and receipt.get("self_check_digest")
            and receipt.get("logical_ids_digest")
            and receipt.get("bundle_digest")
            == identity("cpu_flat", {k: v for k, v in receipt.items() if k != "bundle_digest"})
        ):
            raise RetrievalError("UNQUALIFIED_BUILD", "verified CPU FLAT receipt missing")
        if binding["expected_vectors"] >= 1024 and not (
            receipt.get("indexed_rows")
            == receipt.get("physical_rows")
            == binding["expected_vectors"]
            and receipt.get("pending_index_rows") == receipt.get("growing_rows") == 0
        ):
            raise RetrievalError("UNQUALIFIED_BUILD", "complete CPU FLAT receipt missing")

    def _build_flat(self, corpus_id, binding, space):
        """Explicit bounded exact serving; never borrows AiSAQ or GPU proof."""
        from pymilvus.grpc_gen.common_pb2 import SegmentState

        if (
            not flat_geometry(binding["expected_vectors"], space.dimension)
            or binding["state"] not in {"importing", "compacting", "building", "ready"}
            or binding["next_fragment"] != binding["fragments"]
            or binding["vectors"] != binding["expected_vectors"]
        ):
            raise RetrievalError(
                "INCOMPLETE_SNAPSHOT", "complete bounded dataset import is required"
            )
        collection = binding["collection"]
        large = binding["expected_vectors"] >= 1024
        reloading = binding["state"] == "ready" or (
            binding["state"] == "building" and bool(binding.get("receipt"))
        )
        revision = binding.get("serving_revision", 0)
        if type(revision) is not int or not 0 <= revision < 2**63 - 1:
            raise RetrievalError("UNQUALIFIED_BUILD", "CPU FLAT serving revision differs")
        # Revoke BEFORE any reload/check, including a failed then recovered reload.
        binding.update(
            serving_revision=revision + 1, state="building" if reloading else binding["state"]
        )
        self._save(corpus_id, binding)
        if reloading:
            self._flat_receipt(binding)
        else:
            if binding["state"] == "importing":
                self.client.flush(collection, timeout=300)
                binding.update(
                    state="compacting" if large else "building",
                    batch_id=identity("index_batch", [binding["release"], "FLAT"]),
                )
                self._save(corpus_id, binding)
            if binding["state"] == "compacting":
                self._compact(corpus_id, binding)
            params = self.client.prepare_index_params()
            params.add_index(field_name="vector", index_type="FLAT", metric_type="L2", params={})
            self.client.create_index(collection, params, sync=True)
        description = self.client.describe_index(collection, "vector")
        if not (
            description.get("state") == "Finished"
            and description.get("index_type") == "FLAT"
            and description.get("metric_type") == "L2"
        ):
            raise RetrievalError("UNQUALIFIED_BUILD", "Milvus CPU FLAT policy is not ready")
        indexed_rows = int(description.get("indexed_rows", 0))
        pending_rows = int(description.get("pending_index_rows", 0))
        if min(indexed_rows, pending_rows) < 0:
            raise RetrievalError("UNQUALIFIED_BUILD", "Milvus CPU FLAT index counts differ")
        if large and (indexed_rows != binding["expected_vectors"] or pending_rows != 0):
            raise RetrievalError("UNQUALIFIED_BUILD", "complete CPU FLAT index is not ready")
        self.client.load_collection(collection, timeout=120)
        count = self.client.query(collection, filter="", output_fields=["count(*)"])[0]
        if int(count["count(*)"]) != binding["expected_vectors"]:
            raise RetrievalError("INCOMPLETE_SNAPSHOT", "Milvus logical row count differs")
        # Query-node metadata may truthfully show growing/unindexed tiny segments.
        # Logical visibility and exact self checks qualify this explicit CPU policy.
        raw_segments = self.client._get_connection().get_query_segment_info(collection, timeout=30)
        segments = {}
        for segment in raw_segments:
            value = {
                "id": int(segment.segmentID),
                "rows": int(segment.num_rows),
                "state": SegmentState.Name(segment.state),
                "indexed": bool(segment.indexID),
            }
            if value["rows"] < 0 or (value["id"] in segments and segments[value["id"]] != value):
                raise RetrievalError("GENERATION_UNAVAILABLE", "CPU FLAT segment view differs")
            segments[value["id"]] = value
        if sum(value["rows"] for value in segments.values()) < binding["expected_vectors"]:
            raise RetrievalError("GENERATION_UNAVAILABLE", "CPU FLAT rows are not in serving view")
        if large and (
            sum(value["rows"] for value in segments.values()) != binding["expected_vectors"]
            or any(
                value["state"] != "Sealed" or not value["indexed"] for value in segments.values()
            )
        ):
            raise RetrievalError("UNQUALIFIED_BUILD", "complete CPU FLAT serving segments differ")
        selected, counts, sources = self._flat_originals(corpus_id, binding, space)
        logical_digest = self._flat_ids(binding, counts)
        hits = self.client.search(
            collection,
            data=list(selected.values()),
            anns_field="vector",
            limit=1,
            output_fields=["id"],
            consistency_level="Strong",
            search_params={"metric_type": "L2", "params": {}},
        )
        if len(hits) != len(selected):
            raise RetrievalError("UNQUALIFIED_BUILD", "CPU FLAT self checks are incomplete")
        checks = []
        for (key, projected), result in zip(selected.items(), hits, strict=True):
            if len(result) != 1:
                raise RetrievalError("UNQUALIFIED_BUILD", "CPU FLAT self check has no match")
            candidate, distance = result[0]["id"], result[0]["distance"]
            if (
                type(candidate) is not int
                or candidate < 0
                or candidate // 256 >= len(counts)
                or candidate % 256 >= counts[candidate // 256]
                or not math.isfinite(distance)
                or not 0 <= distance <= 1e-6
            ):
                raise RetrievalError("UNQUALIFIED_BUILD", "CPU FLAT original self check failed")
            _, body = self._fragment(corpus_id, binding, candidate // 256, rows=[candidate % 256])
            actual = _project(space, list(space.vector(body.items[0].values))).tolist()
            if sum((a - b) ** 2 for a, b in zip(actual, projected, strict=True)) > (
                1e-12 if space.metric == "cosine" else 0
            ):
                raise RetrievalError("UNQUALIFIED_BUILD", "CPU FLAT original self check failed")
            checks.append([key, candidate, float(distance)])
        eligible = self.authority.eligible(sources, historical=False)
        if any(source.id not in eligible for source in sources):
            raise RetrievalError("STALE_SOURCE", "dataset changed during CPU validation")
        evidence = {
            "kind": "milvus-flat-cpu-v1",
            "index_type": "FLAT",
            "metric_type": "L2",
            "collection": collection,
            "batch_id": binding["batch_id"],
            "gpu_constructed": False,
            "logical_rows": binding["expected_vectors"],
            "segments": [segments[key] for key in sorted(segments)],
            "physical_rows": sum(value["rows"] for value in segments.values()),
            "growing_rows": sum(
                value["rows"] for value in segments.values() if value["state"] == "Growing"
            ),
            "indexed_rows": indexed_rows,
            "pending_index_rows": pending_rows,
            "logical_ids_digest": logical_digest,
            "self_check_count": len(checks),
            "self_check_digest": identity("self_checks", checks),
        }
        evidence["bundle_digest"] = identity("cpu_flat", evidence)
        binding.update(
            state="ready",
            receipt=evidence,
            index_description=description,
            manifest_id=identity(
                "manifest", [binding["release"], binding["vectors"], binding["batch_id"]]
            ),
        )
        self._current(binding)
        self._save(corpus_id, binding)
        return self.status(corpus_id)

    def _flat_originals(self, corpus_id, binding, space):
        """Validate one bounded fragment at a time; retain only three query vectors."""
        selected, counts, sources, offset = {}, [], [], 0
        targets = {0, binding["expected_vectors"] // 2, binding["expected_vectors"] - 1}
        for ordinal in range(binding["fragments"]):
            source, rows = self._vectors(binding, ordinal)
            captured = self.registry.read_many(
                corpus_id, "dataset_fragment", [f"{ordinal:08x}"]
            ).get(f"{ordinal:08x}")
            if captured != asdict(source):
                raise RetrievalError(
                    "STALE_SOURCE", "original fragment differs from its import receipt"
                )
            if not 0 < len(rows) <= 256:
                raise RetrievalError("INCOMPLETE_SNAPSHOT", "CPU FLAT fragment geometry differs")
            counts.append(len(rows))
            sources.append(source)
            for target in sorted(targets):
                if offset <= target < offset + len(rows):
                    row = rows[target - offset]
                    selected[row["id"]] = _project(
                        space, list(space.vector(row["vector"].tolist()))
                    ).tolist()
            offset += len(rows)
            del rows
        if offset != binding["expected_vectors"]:
            raise RetrievalError("INCOMPLETE_SNAPSHOT", "CPU FLAT original row count differs")
        return selected, counts, sources

    def _flat_ids(self, binding, counts):
        """Stream scalar IDs into a bounded bitmap; never fetch all vector values."""
        offsets, total = [], 0
        for count in counts:
            offsets.append(total)
            total += count
        seen = bytearray(total)

        def observe(rows):
            for row in rows:
                pk = row["id"]
                if (
                    type(pk) is not int
                    or pk < 0
                    or pk // 256 >= len(counts)
                    or pk % 256 >= counts[pk // 256]
                ):
                    raise RetrievalError(
                        "GENERATION_UNAVAILABLE", "CPU FLAT identity is outside source"
                    )
                position = offsets[pk // 256] + pk % 256
                if seen[position]:
                    raise RetrievalError(
                        "GENERATION_UNAVAILABLE", "CPU FLAT identity is duplicated"
                    )
                seen[position] = 1

        if total < 1024:
            observe(
                self.client.query(
                    binding["collection"], filter="", output_fields=["id"], limit=total
                )
            )
        else:
            iterator = self.client.query_iterator(
                collection_name=binding["collection"],
                filter="",
                output_fields=["id"],
                batch_size=4096,
                consistency_level="Strong",
            )
            try:
                while rows := iterator.next():
                    if len(rows) > 4096:
                        raise RetrievalError(
                            "GENERATION_UNAVAILABLE", "CPU FLAT ID page exceeds budget"
                        )
                    observe(rows)
            finally:
                iterator.close()
        if not all(seen):
            raise RetrievalError(
                "GENERATION_UNAVAILABLE", "CPU FLAT original identities are not visible"
            )
        if total < 1024:
            return identity(
                "logical_ids", [o * 256 + r for o, n in enumerate(counts) for r in range(n)]
            )
        digest = hashlib.sha256()
        for ordinal, count in enumerate(counts):
            for row in range(count):
                digest.update((str(ordinal * 256 + row) + "\n").encode())
        return identity("logical_ids_stream", digest.hexdigest())

    def _fragment(self, corpus_id, binding, ordinal, *, rows=None):
        manifest, space, recipe = self._current(binding)
        if not 0 <= ordinal < binding["next_fragment"]:
            raise RetrievalError("NOT_FOUND", "dataset fragment has not been imported")
        key = f"{ordinal:08x}"
        captured = self.registry.read_many(corpus_id, "dataset_fragment", [key]).get(key)
        source, body = fragment_import(
            self.authority,
            binding["dataset_id"],
            manifest["fragments"][ordinal],
            recipe,
            space,
            producer=binding["producer"],
            rows=rows,
        )
        if captured != asdict(source):
            raise RetrievalError(
                "STALE_SOURCE", "original fragment differs from its import receipt"
            )
        return source, body

    def _metadata(self, binding, ordinal, captured, *, rows):
        manifest, space, recipe = self._current(binding)
        if not 0 <= ordinal < binding["next_fragment"]:
            raise RetrievalError("NOT_FOUND", "dataset fragment has not been imported")
        source, items = fragment_metadata(
            self.authority,
            binding["dataset_id"],
            manifest["fragments"][ordinal],
            recipe,
            space,
            rows=rows,
        )
        if captured != asdict(source):
            raise RetrievalError(
                "STALE_SOURCE", "original fragment differs from its import receipt"
            )
        return source, items

    @staticmethod
    def _artifact_id(binding, pk):
        return binding["release"] + f"_{pk:016x}"

    def _ref(self, binding, source, item, pk):
        recipe = self.service.recipes[self.service.spaces[binding["space_id"]].preparation_id]
        representation = Representation(
            source, recipe.id, item.locator_json, item.content_digest, recipe.output_schema
        )
        return ArtifactRef(
            self._artifact_id(binding, pk),
            source.revision,
            pk % 256,
            representation,
            binding["space_id"],
            item.vector_digest,
            binding["release"],
            canonical(
                {
                    "kind": "external-vectors",
                    "producer": binding["producer"],
                    "producer_revision": recipe.package_digest,
                    "dataset_revision": binding["dataset_revision"],
                }
            ),
        )

    def _match(self, binding, source, item, pk):
        recipe = self.service.recipes[self.service.spaces[binding["space_id"]].preparation_id]
        representation = Representation(
            source, recipe.id, item["locator_json"], item["content_digest"], recipe.output_schema
        )
        return {
            "artifact_id": self._artifact_id(binding, pk),
            "representation_id": representation.id,
            "source": asdict(source),
            "space_id": binding["space_id"],
            "locator": json.loads(item["locator_json"]),
            "origin": "external",
            "producer": {
                "producer": binding["producer"],
                "producer_revision": recipe.package_digest,
                "dataset_revision": binding["dataset_revision"],
            },
        }

    def artifact(self, corpus_id, binding, artifact_id):
        if not re.fullmatch(re.escape(binding["release"]) + r"_[0-9a-f]{16}", artifact_id):
            raise RetrievalError("NOT_FOUND", "artifact is outside this dataset release")
        pk = int(artifact_id.rsplit("_", 1)[1], 16)
        source, body = self._fragment(corpus_id, binding, pk // 256, rows=[pk % 256])
        ref = self._ref(binding, source, body.items[0], pk)
        return self.service.artifact_summary(ref) | {"values": body.items[0].values}

    def artifacts(self, corpus_id, binding, *, source_key=None, after=None, limit=50):
        if not 1 <= limit <= 100:
            raise ValueError("invalid artifact page")
        start, stop = 0, binding["next_fragment"]
        if source_key:
            with self.registry.transaction(corpus_id) as tx:
                row = tx.get(corpus_id, "source", source_key)
            if row is None or "dataset_ordinal" not in row:
                raise RetrievalError("NOT_FOUND", "dataset source is not imported")
            start, stop = row["dataset_ordinal"], row["dataset_ordinal"] + 1
        cursor = -1
        if after:
            if not re.fullmatch(re.escape(binding["release"]) + r"_[0-9a-f]{16}", after):
                raise ValueError("invalid dataset artifact cursor")
            cursor = int(after.rsplit("_", 1)[1], 16)
        items = []
        for ordinal in range(max(start, cursor // 256), stop):
            source, body = self._fragment(corpus_id, binding, ordinal)
            for row in range(len(body.items)):
                pk = ordinal * 256 + row
                if pk <= cursor:
                    continue
                if len(items) == limit:
                    return {"items": items, "next_after": items[-1]["artifact_id"]}
                items.append(
                    self.service.artifact_summary(self._ref(binding, source, body.items[row], pk))
                )
        return {"items": items, "next_after": None}

    def snapshot(self, corpus_id, binding, profile):
        self._ready(binding, profile)
        self._serving_current(corpus_id, binding, profile)
        return identity("snapshot", [binding["manifest_id"], profile.id])

    def _serving_current(self, corpus_id, binding, profile):
        if binding.get("index_type", "AISAQ") != "FLAT":
            return
        current = self.binding(corpus_id)
        if current is None or any(
            current.get(key) != binding.get(key)
            for key in ("release", "manifest_id", "serving_revision")
        ):
            raise RetrievalError("GENERATION_UNAVAILABLE", "CPU FLAT publication changed")
        self._ready(current, profile)

    def _ready(self, binding, profile):
        self._current(binding)
        if binding["state"] != "ready":
            raise RetrievalError(
                "GENERATION_UNAVAILABLE", "complete dataset index is not published"
            )
        if binding.get("index_type", "AISAQ") == "FLAT":
            self._flat_receipt(binding)
        if profile.spaces != (binding["space_id"],) or profile.group_by != "representation":
            raise RetrievalError(
                "INCOMPATIBLE_SPACE", "dataset requires its single-space chip profile"
            )

    def search(
        self, corpus_id, binding, profile, vectors, *, limit, filters, snapshot_id, require_current
    ):
        self._ready(binding, profile)
        if snapshot_id and snapshot_id != self.snapshot(corpus_id, binding, profile):
            raise RetrievalError("INCOMPLETE_SNAPSHOT", "snapshot does not identify this release")
        if filters:
            # Row/spatial filtering is a separate contract; never silently ignore it.
            raise RetrievalError(
                "DISABLED_CAPABILITY", "fixed dataset search does not support filters"
            )
        # This pinned AiSAQ engine has 256 scratch nodes. Leave room for beam
        # prefetch; a larger search list can fail on otherwise valid large graphs.
        if not 1 <= limit <= 240:
            raise RetrievalError(
                "BUDGET_EXHAUSTED", "fixed dataset search supports at most 240 results"
            )
        space = self.service.spaces[binding["space_id"]]
        with measure("ann"):
            hits = self.client.search(
                binding["collection"],
                data=[_project(space, list(space.vector(vectors[space.id]))).tolist()],
                anns_field="vector",
                limit=limit,
                output_fields=["id"],
                consistency_level="Strong",
                search_params={
                    "metric_type": "L2",
                    "params": {}
                    if binding.get("index_type", "AISAQ") == "FLAT"
                    else {"search_list_size": max(128, limit), "beamwidth": 8},
                },
            )[0]
        if len(hits) > limit:
            raise RetrievalError("INVALID_BACKEND_RESULT", "dataset result exceeded its budget")
        grouped, seen = {}, set()
        for rank, hit in enumerate(hits, 1):
            pk, distance = hit["id"], hit["distance"]
            if (
                type(pk) is not int
                or pk < 0
                or pk in seen
                or not math.isfinite(distance)
                or distance < 0
            ):
                raise RetrievalError("INVALID_BACKEND_RESULT", "invalid dataset candidate")
            seen.add(pk)
            grouped.setdefault(pk // 256, []).append((rank, pk, distance))
        with measure("metadata"):
            receipts = self.registry.read_many(
                corpus_id, "dataset_fragment", [f"{ordinal:08x}" for ordinal in grouped]
            )
            sources, ranked = [], []
            for ordinal, candidates in grouped.items():
                source, metadata = self._metadata(
                    binding,
                    ordinal,
                    receipts.get(f"{ordinal:08x}"),
                    rows=[pk % 256 for _, pk, _ in candidates],
                )
                sources.append(source)
                for (rank, pk, distance), item in zip(candidates, metadata, strict=True):
                    match = self._match(binding, source, item, pk) | {
                        "rank": rank,
                        "score": -float(distance) / (2 if space.metric == "cosine" else 1),
                    }
                    ranked.append(
                        (
                            rank,
                            {
                                "id": match["representation_id"],
                                "score": 1 / (profile.rrf_constant + rank),
                                "matches": [match],
                            },
                        )
                    )
                # Retain only provenance descriptors, never an entire vector fragment.
                del metadata
            allowed = self.authority.eligible(sources, historical=False)
            if any(source.id not in allowed for source in sources):
                raise RetrievalError("STALE_SOURCE", "dataset changed during search")
            items = [item for _, item in sorted(ranked)]
            self._current(binding)
        self._serving_current(corpus_id, binding, profile)
        return {
            "items": items,
            "profile_id": profile.id,
            "manifest_id": binding["manifest_id"],
            "snapshot_id": snapshot_id,
            "historical": bool(snapshot_id) and not require_current,
            "membership_revision": 1,
            "source_watermark": binding["dataset_revision"],
            "coverage": {
                "source_count": binding["fragments"],
                "eligible_sources": binding["fragments"],
                "missing_source_spaces": 0,
                "searchable_vectors": binding["vectors"],
            },
            "partial": False,
            "truncated": False,
            "fusion": "reciprocal_rank_fusion",
        }

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A cuVS-backed vector store implementing the NeMo Retriever ``VDB`` interface.

Vectors and payload share immutable Parquet fragments with a fixed-size-list
float32 ``vector`` column. An atomically replaced manifest publishes a batch or
product at once. Readers retain one committed snapshot; unreferenced fragments
are ignored. Concurrent writers serialize publication and recipe validation.

Search requires CUDA and builds brute-force or CAGRA indexes lazily. Serialized
CAGRA indexes are optional caches tied to a snapshot and build configuration.
Only ``sqeuclidean`` and ``inner_product`` metrics are accepted. Nonzero vectors
are L2-normalized; zero vectors remain zero. Scores are ``1 - distance / 2`` for
squared Euclidean distance and the dot product for inner product, equal to
cosine similarity for nonzero vectors. Ties have no specified order.
"""

from __future__ import annotations

import json
import logging
import os
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import Any
from uuid import uuid4

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from nemo_retriever.common.vdb.adt_vdb import VDB

logger = logging.getLogger(__name__)

MANIFEST_NAME = "manifest.json"
PARTS_DIR = "parts"
_TRANSACTIONS: ContextVar[dict | None] = ContextVar("cuvs_product_transactions", default=None)

#: Below this row count a brute-force index is both faster and exact, since
#: CAGRA spends more time building the graph than the search ever recovers.
BRUTE_FORCE_MAX_ROWS = 50_000

#: Payload columns that are always present; everything else is promoted from
#: content metadata and therefore varies by corpus.
BASE_COLUMNS = ("text", "source_id", "source_name", "content_type", "page_number", "metadata_json")


class CuvsUnavailableError(RuntimeError):
    """Raised when cuVS or CuPy cannot be imported."""


class StoredChipError(ValueError):
    """A stored chip identity is missing or ambiguous."""


def _import_cuvs():
    try:
        import cupy as cp
        from cuvs.neighbors import brute_force, cagra, filters
    except ImportError as exc:
        raise CuvsUnavailableError(
            "The cuVS backend needs `cuvs` and `cupy` on a CUDA host. cuVS publishes "
            "manylinux wheels only, so it cannot run on macOS. From cugeo-pipeline, "
            "install with `uv sync --extra cuvs`, or use --backend lancedb."
        ) from exc
    return cp, cagra, brute_force, filters


def _batch_embedding_contract(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Require one recipe per fragment, including writes via the NRL interface.

    Untagged generic vectors remain supported, but may never be mixed with a
    tagged recipe. Contracts are JSON scalars in Parquet and objects in the
    manifest, so key ordering cannot affect compatibility.
    """
    contracts = []
    for row in rows:
        value = row.get("embedding_contract")
        contract = json.loads(value) if isinstance(value, str) else value
        if contract is not None and (not isinstance(contract, dict) or not contract):
            raise ValueError("embedding_contract must be a nonempty JSON object")
        contracts.append(contract)
    if any(contract != contracts[0] for contract in contracts[1:]):
        raise ValueError("Cannot mix embedding recipes or untagged vectors in one cuVS batch")
    return contracts[0]


def _product_write(method):
    @wraps(method)
    def write(self, *args, **kwargs):
        try:
            return method(self, *args, **kwargs)
        except BaseException:
            stage = (_TRANSACTIONS.get() or {}).get(id(self))
            if stage is not None:
                stage["failed"] = True
            raise

    return write


class CuvsVDB(VDB):
    """Vector store backed by a cuVS CAGRA or brute-force index.

    Overwrite replaces the committed store on the first successful nonempty
    batch or product publication. Empty or failed writes preserve the committed
    generation. Immutable files retained by readers, obsolete index caches and
    crash orphans are not reclaimed here.
    """

    def __init__(
        self,
        *,
        uri: str = "./cuvs_store",
        table_name: str = "nemo-retriever",
        vector_dim: int = 2048,
        overwrite: bool = False,
        index_type: str = "auto",
        metric: str = "sqeuclidean",
        graph_degree: int = 64,
        intermediate_graph_degree: int = 128,
        build_algo: str = "ivf_pq",
        itopk_size: int = 64,
        brute_force_max_rows: int = BRUTE_FORCE_MAX_ROWS,
        on_bad_vectors: str = "drop",
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if index_type not in {"auto", "cagra", "brute_force"}:
            raise ValueError(f"index_type must be auto, cagra, or brute_force; got {index_type!r}")
        if metric not in {"sqeuclidean", "inner_product"}:
            raise ValueError("cuVS supports only sqeuclidean and inner_product metrics")
        if int(vector_dim) < 1:
            raise ValueError("vector_dim must be positive")
        self.uri = str(uri)
        self.table_name = str(table_name)
        self.vector_dim = int(vector_dim)
        self.index_type = index_type
        self.metric = metric
        self.graph_degree = int(graph_degree)
        self.intermediate_graph_degree = int(intermediate_graph_degree)
        self.build_algo = build_algo
        self.itopk_size = int(itopk_size)
        self.brute_force_max_rows = int(brute_force_max_rows)
        self.on_bad_vectors = on_bad_vectors

        self._cached_index = None
        self._cached_snapshot = None

        self._overwrite_pending = bool(overwrite)

    # -- layout -----------------------------------------------------------

    @property
    def root(self) -> Path:
        return Path(self.uri).expanduser().resolve() / self.table_name

    @property
    def parts_dir(self) -> Path:
        return self.root / PARTS_DIR

    def _empty_manifest(self) -> dict[str, Any]:
        return {
            "vector_dim": self.vector_dim,
            "metric": self.metric,
            "rows": 0,
            "parts": 0,
            "fragments": [],
            "generation": uuid4().hex,
            "stale": True,
        }

    def _manifest(self) -> dict[str, Any]:
        path = self.root / MANIFEST_NAME
        if not path.is_file():
            return self._empty_manifest()
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest["vector_dim"] != self.vector_dim or manifest["metric"] != self.metric:
            raise ValueError("cuVS store dimensions or metric differ; use a new table.")
        fragments = manifest["fragments"]
        if (
            not isinstance(fragments, list)
            or any(
                not isinstance(name, str) or Path(name).name != name or not name.endswith(".parquet")
                for name in fragments
            )
            or len(set(fragments)) != len(fragments)
            or manifest["parts"] != len(fragments)
            or not isinstance(manifest["rows"], int)
            or manifest["rows"] < 0
            or not isinstance(manifest["generation"], str)
        ):
            raise ValueError("Invalid cuVS fragment manifest")
        return manifest

    @staticmethod
    def _snapshot_key(manifest: dict[str, Any]) -> tuple:
        return (manifest["generation"], tuple(manifest["fragments"]), manifest["rows"])

    def _write_manifest(self, manifest: dict[str, Any]) -> None:
        """Atomically publish metadata; callers hold the exclusive store lock."""
        with NamedTemporaryFile(mode="w", dir=self.root, prefix=".manifest-", delete=False) as handle:
            temporary = Path(handle.name)
            try:
                json.dump(manifest, handle, indent=2)
                handle.flush()
                os.fsync(handle.fileno())
                os.replace(temporary, self.root / MANIFEST_NAME)
            finally:
                temporary.unlink(missing_ok=True)

    # -- VDB interface ----------------------------------------------------

    def create_index(self, **kwargs: Any) -> dict[str, Any]:
        """Initialize an absent append target; defer replacement until data commits.

        ``recreate=True`` forces a GPU rebuild of committed append targets.
        """
        if self._overwrite_pending:
            return self._empty_manifest()
        with self._exclusive_lock():
            manifest = self._manifest()
            if not (self.root / MANIFEST_NAME).exists():
                self._write_manifest(manifest)
        if kwargs.get("recreate") and manifest["rows"]:
            self._build_index(manifest, force=True)
        return self._manifest()

    def run(self, records: list) -> dict[str, Any]:
        """Full ingest path called by ``IngestVdbOperator``."""
        self.create_index()
        return self.write_to_index(records)

    @_product_write
    def write_to_index(self, records: list, **kwargs: Any) -> dict[str, Any]:
        """Append a batch of NRL records as a new fragment."""
        rows, vectors = self._rows_and_vectors(records)
        if not rows:
            logger.warning("cuVS backend received no writable records.")
            return {"written": 0, "total_rows": self._total_rows()}
        return self._append_fragment(rows, vectors)

    @_product_write
    def append_vectors(self, vectors: np.ndarray, rows: list[dict[str, Any]]) -> dict[str, Any]:
        """Append one embedding matrix and its payload rows.

        Callers that already hold the vectors, such as the fused Clay actor,
        use this instead of wrapping every vector in an NRL record. Concurrent
        actors can append to the same store; immutable fragments are published
        under a file lock. The CAGRA graph is left stale, matching
        :meth:`write_to_index`.
        """
        if not rows:
            return {"written": 0, "total_rows": self._total_rows()}
        array = np.ascontiguousarray(np.asarray(vectors), dtype=np.float32)
        expected = (len(rows), self.vector_dim)
        if array.shape != expected:
            raise ValueError(f"cuVS expected embeddings with shape {expected}; got {array.shape}.")
        if not np.isfinite(array).all():
            raise ValueError("cuVS embeddings contain non-finite values.")
        return self._append_fragment(rows, _normalize(array))

    @contextmanager
    def product_transaction(self):
        """Stage appends on this instance and publish them together on success.

        Yield this store. Both append APIs return staged ``written`` counts;
        ``total_rows`` is the committed count captured at product entry plus
        all rows staged so far. Other instances and searches see committed rows
        only. Exceptions discard all staged fragments. Recipe compatibility is
        rechecked at commit against concurrent writers. No lock is held while
        the caller processes the product. Nesting on the same instance raises
        RuntimeError. A failed staged write prevents commit even if caught by
        the caller.
        """
        active = _TRANSACTIONS.get() or {}
        if id(self) in active:
            raise RuntimeError("Nested product transactions on one store are unsupported")
        self.root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".product-", dir=self.root) as directory:
            stage = {
                "directory": Path(directory),
                "entries": [],
                "contract": None,
                "failed": False,
                "manifest": self._empty_manifest() if self._overwrite_pending else self._manifest(),
                "rows": 0,
            }
            token = _TRANSACTIONS.set({**active, id(self): stage})
            try:
                yield self
                if stage["failed"]:
                    raise RuntimeError("Cannot commit a product after a failed append")
                if stage["entries"]:
                    self._publish_fragments(stage["entries"], stage["contract"])
            finally:
                _TRANSACTIONS.reset(token)

    def _total_rows(self) -> int:
        stage = (_TRANSACTIONS.get() or {}).get(id(self))
        if stage is not None:
            return stage["manifest"]["rows"] + stage["rows"]
        return 0 if self._overwrite_pending else self._manifest()["rows"]

    def _append_fragment(self, rows: list[dict[str, Any]], vectors: np.ndarray) -> dict[str, Any]:
        stage = (_TRANSACTIONS.get() or {}).get(id(self))
        if stage is None:
            self.root.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(prefix=".product-", dir=self.root) as directory:
                contract = _batch_embedding_contract(rows)
                entry = self._write_fragment(Path(directory), rows, vectors)
                return self._publish_fragments([entry], contract)
        contract = _batch_embedding_contract(rows)
        if stage["entries"] and stage["contract"] != contract:
            raise ValueError("Cannot mix embedding recipes in one cuVS product")
        self._check_contract(stage["manifest"], contract)
        entry = self._write_fragment(stage["directory"], rows, vectors)
        stage["entries"].append(entry)
        stage["contract"] = contract
        stage["rows"] += entry[1]
        return {
            "written": entry[1],
            "total_rows": self._total_rows(),
        }

    def _write_fragment(self, directory: Path, rows: list[dict], vectors: np.ndarray) -> tuple[Path, int]:
        if any("vector" in row for row in rows):
            raise ValueError("The vector column is reserved for embeddings")
        payload = pd.DataFrame(rows)
        for column in BASE_COLUMNS:
            if column not in payload:
                payload[column] = -1 if column == "page_number" else ""
        table = pa.Table.from_pandas(payload, preserve_index=False)
        column = pa.FixedSizeListArray.from_arrays(pa.array(vectors.ravel(), type=pa.float32()), self.vector_dim)
        table = table.append_column("vector", column)
        path = directory / f"part-{uuid4().hex}.parquet"
        pq.write_table(table, path)
        return path, pq.read_metadata(path).num_rows

    def _check_contract(self, manifest: dict, contract: dict | None) -> None:
        if manifest["rows"] and manifest.get("embedding_contract") != contract:
            raise ValueError(
                "cuVS embedding recipe is incompatible with this store (or its recipe is unknown). "
                "Use a new --cuvs-table or --cuvs-uri and re-ingest the source imagery; "
                "existing vectors have not been changed."
            )

    def _publish_fragments(self, entries: list[tuple[Path, int]], contract: dict | None) -> dict[str, Any]:
        self.parts_dir.mkdir(parents=True, exist_ok=True)
        with self._exclusive_lock():
            manifest = self._empty_manifest() if self._overwrite_pending else self._manifest()
            self._check_contract(manifest, contract)
            published = []
            try:
                for source, _ in entries:
                    destination = self.parts_dir / source.name
                    os.replace(source, destination)
                    published.append(destination)
                written = sum(count for _, count in entries)
                manifest.update(
                    rows=manifest["rows"] + written,
                    parts=manifest["parts"] + len(entries),
                    fragments=manifest["fragments"] + [path.name for path in published],
                    generation=uuid4().hex,
                    stale=True,
                    embedding_contract=contract,
                )
                manifest.pop("index_cache", None)
                self._write_manifest(manifest)
                self._overwrite_pending = False
            except BaseException:
                for path in published:
                    path.unlink(missing_ok=True)
                raise
        return {"written": written, "total_rows": manifest["rows"]}

    @contextmanager
    def _exclusive_lock(self):
        """Serialize fragment allocation across actor processes."""
        import fcntl

        self.root.mkdir(parents=True, exist_ok=True)
        lock_path = self.root / ".write.lock"
        with lock_path.open("a+") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def retrieval(self, queries: list, **kwargs: Any) -> list[list[dict[str, Any]]]:
        """Search with precomputed query vectors and return per-query hit lists."""
        top_k = int(kwargs.get("top_k", 10))
        if not queries or top_k <= 0:
            return [[] for _ in queries]
        return self._retrieve(queries, self._manifest(), **kwargs)

    def retrieval_for_chip(self, chip_id: str, **kwargs: Any) -> list[dict[str, Any]]:
        """Resolve a unique chip and search the same committed generation.

        Filters restrict candidates, not lookup. Missing or duplicate identities
        raise StoredChipError. Lookup and candidate selection share a generation
        for this call; later calls observe subsequent commits.
        """
        manifest = self._manifest()
        payload, vectors = self._load_snapshot(manifest)
        if payload.empty:
            raise StoredChipError(f"No stored vectors to look up chip_id={chip_id!r}.")
        if "chip_id" not in payload.columns:
            raise StoredChipError(f"Store has no chip_id column; cannot look up {chip_id!r}.")
        matched = payload.index[payload["chip_id"].astype(str) == str(chip_id)]
        if len(matched) == 0:
            raise StoredChipError(f"No ingested chip named {chip_id!r}.")
        if len(matched) != 1:
            raise StoredChipError(f"Ambiguous chip_id={chip_id!r}; {len(matched)} stored vectors match.")
        vector = vectors[int(matched[0])].copy()
        return self._retrieve([vector], manifest, **kwargs)[0]

    def _retrieve(self, queries: list, manifest: dict, **kwargs: Any) -> list[list[dict[str, Any]]]:
        top_k = int(kwargs.pop("top_k", 10))
        where = kwargs.pop("where", None) or kwargs.pop("_filter", None)

        if not queries or top_k <= 0:
            return [[] for _ in queries]
        payload = self._load_payload(manifest)
        if payload.empty:
            return [[] for _ in queries]
        allowed = self._allowed_mask(payload, where)
        if allowed is not None and not allowed.any():
            return [[] for _ in queries]

        query_array = np.asarray(queries, dtype=np.float32)
        if query_array.shape != (len(queries), self.vector_dim) or not np.isfinite(query_array).all():
            raise ValueError("cuVS queries must be a finite matrix with vector_dim columns")
        query_array = _normalize(query_array)
        cp, cagra, brute_force, filters = _import_cuvs()
        index = self._build_index(manifest)
        device_queries = cp.asarray(query_array)
        effective_k = min(top_k, len(payload))

        prefilter = filters.from_bitset(cp.asarray(_pack_bitset(allowed))) if allowed is not None else None
        if self._resolved_index_type(len(payload)) == "cagra":
            search_params = cagra.SearchParams(itopk_size=max(self.itopk_size, effective_k))
            distances, neighbors = cagra.search(search_params, index, device_queries, effective_k, filter=prefilter)
        else:
            distances, neighbors = brute_force.search(index, device_queries, effective_k, prefilter=prefilter)

        distances = cp.asnumpy(cp.asarray(distances))
        neighbors = cp.asnumpy(cp.asarray(neighbors))
        return [self._hits_for_query(payload, neighbors[i], distances[i], allowed) for i in range(len(queries))]


    # -- index ------------------------------------------------------------

    def _resolved_index_type(self, rows: int) -> str:
        if self.index_type != "auto":
            return self.index_type
        return "brute_force" if rows <= self.brute_force_max_rows else "cagra"

    def _build_index(self, manifest: dict | None = None, *, force: bool = False):
        """Build or load a snapshot's index and retain its dataset while cached.

        Publish an on-disk cache only while the snapshot is current.
        """
        manifest = self._manifest() if manifest is None else manifest
        key = self._snapshot_key(manifest)
        rows = manifest["rows"]
        cp, cagra, brute_force, _ = _import_cuvs()
        resolved = self._resolved_index_type(rows)
        config = {
            "index_type": resolved,
            "metric": self.metric,
            "vector_dim": self.vector_dim,
            "graph_degree": self.graph_degree,
            "intermediate_graph_degree": self.intermediate_graph_degree,
            "build_algo": self.build_algo,
        }
        index_key = (key, config)
        cached_index = self._cached_index
        if not force and cached_index is not None and cached_index[0] == index_key:
            return cached_index[1]
        cache = manifest.get("index_cache")
        if (
            not force
            and resolved == "cagra"
            and cache
            and cache["generation"] == manifest["generation"]
            and cache["config"] == config
            and (self.root / cache["file"]).is_file()
        ):
            index = cagra.Index()
            dataset = cagra.Dataset()
            cagra.load(index, str(self.root / cache["file"]), out_dataset=dataset)
        else:
            dataset = cp.asarray(self._load_vectors(manifest))
            if resolved == "cagra":
                params = cagra.IndexParams(
                    metric=self.metric,
                    graph_degree=self.graph_degree,
                    intermediate_graph_degree=self.intermediate_graph_degree,
                    build_algo=self.build_algo,
                )
                index = cagra.build(params, dataset)
            else:
                index = brute_force.build(dataset, metric=self.metric)
            cache_path = self.root / f"index-{uuid4().hex}.bin" if resolved == "cagra" else None
            try:
                if cache_path is not None:
                    cagra.save(str(cache_path), index, include_dataset=True)
                with self._exclusive_lock():
                    current = self._manifest()
                    if self._snapshot_key(current) == key:
                        current.update(stale=False, index_type=resolved)
                        if cache_path is not None:
                            current["index_cache"] = {
                                "generation": manifest["generation"],
                                "config": config,
                                "file": cache_path.name,
                            }
                        self._write_manifest(current)
                        cache_path = None
            finally:
                if cache_path is not None:
                    cache_path.unlink(missing_ok=True)
        self._cached_index = (index_key, index, dataset)
        return index

    # -- storage ----------------------------------------------------------

    def _load_snapshot(self, manifest: dict) -> tuple[pd.DataFrame, np.ndarray]:
        key = self._snapshot_key(manifest)
        cached = self._cached_snapshot
        if cached is not None and cached[0] == key:
            return cached[1], cached[2]
        payloads, vectors = [], []
        for name in manifest["fragments"]:
            path = self.parts_dir / name
            table = pq.read_table(path)
            column = table["vector"].combine_chunks()
            if column.type != pa.list_(pa.float32(), self.vector_dim) or column.null_count or column.values.null_count:
                raise ValueError(f"Invalid cuVS vector column in {name}")
            vector = column.values.to_numpy().reshape(len(table), self.vector_dim)
            if not np.isfinite(vector).all():
                raise ValueError(f"Non-finite cuVS vectors in {name}")
            vectors.append(vector)
            payloads.append(table.drop(["vector"]).to_pandas())
        payload = pd.concat(payloads, ignore_index=True) if payloads else pd.DataFrame(columns=list(BASE_COLUMNS))
        array = (
            np.ascontiguousarray(np.concatenate(vectors), dtype=np.float32)
            if vectors
            else np.empty(
                (0, self.vector_dim),
                dtype=np.float32,
            )
        )
        if len(payload) != manifest["rows"] or len(array) != len(payload):
            raise ValueError("cuVS manifest and Parquet row counts differ")
        self._cached_snapshot = (key, payload, array)
        return payload, array

    def snapshot(self) -> tuple[pd.DataFrame, np.ndarray]:
        """Return aligned payload and vectors from one committed generation; do not mutate."""
        return self._load_snapshot(self._manifest())

    def _load_vectors(self, manifest: dict | None = None) -> np.ndarray:
        return self._load_snapshot(self._manifest() if manifest is None else manifest)[1]

    def _load_payload(self, manifest: dict | None = None) -> pd.DataFrame:
        return self._load_snapshot(self._manifest() if manifest is None else manifest)[0]

    def _rows_and_vectors(self, records: list) -> tuple[list[dict[str, Any]], np.ndarray]:
        rows: list[dict[str, Any]] = []
        vectors: list[np.ndarray] = []
        for record in _iter_records(records):
            metadata = record.get("metadata")
            if not isinstance(metadata, dict):
                continue
            embedding = metadata.get("embedding")
            vector = _as_vector(embedding, self.vector_dim)
            if vector is None:
                if self.on_bad_vectors == "error":
                    raise ValueError(f"Record has no usable {self.vector_dim}-dim embedding: {record!r:.200}")
                continue

            content_metadata = metadata.get("content_metadata")
            content_metadata = dict(content_metadata) if isinstance(content_metadata, dict) else {}
            custom = metadata.get("custom_content")
            if isinstance(custom, dict):
                for key, value in custom.items():
                    content_metadata.setdefault(key, value)
            source_metadata = metadata.get("source_metadata")
            source_metadata = source_metadata if isinstance(source_metadata, dict) else {}

            row: dict[str, Any] = {
                "text": str(metadata.get("content") or ""),
                "source_id": str(source_metadata.get("source_id") or ""),
                "source_name": str(source_metadata.get("source_name") or ""),
                "content_type": str(content_metadata.get("type") or record.get("document_type") or ""),
                "page_number": _as_int(content_metadata.get("page_number")),
                "metadata_json": json.dumps(content_metadata, ensure_ascii=False, default=str),
            }
            # Promote scalars so `where` predicates can reference them directly.
            for key, value in content_metadata.items():
                if key not in row and isinstance(value, (str, int, float, bool)):
                    row[key] = value
            rows.append(row)
            vectors.append(vector)

        if not rows:
            return [], np.zeros((0, self.vector_dim), dtype=np.float32)
        return rows, _normalize(np.stack(vectors))

    # -- filtering and hit shaping ----------------------------------------

    @staticmethod
    def _allowed_mask(payload: pd.DataFrame, where: Any) -> np.ndarray | None:
        """Evaluate *where* into a boolean mask over payload rows.

        Unlike LanceDB, this backend has no SQL engine, so the predicate is a
        pandas ``DataFrame.query`` expression over the promoted metadata
        columns, e.g. ``"cloud_cover_pct < 5 and center_lat > 42"``.
        """
        if not where:
            return None
        try:
            selected = payload.query(str(where))
        except Exception as exc:
            raise ValueError(
                f"Could not evaluate where={where!r} against the cuVS payload. This backend "
                f"uses pandas query syntax over metadata columns, not SQL. Available columns: "
                f"{sorted(payload.columns)}"
            ) from exc
        mask = np.zeros(len(payload), dtype=bool)
        mask[selected.index.to_numpy()] = True
        return mask

    def _hits_for_query(self, payload: pd.DataFrame, neighbors, distances, allowed=None) -> list[dict[str, Any]]:
        hits: list[dict[str, Any]] = []
        for position, distance in zip(neighbors, distances, strict=False):
            index = int(position)
            if index < 0 or index >= len(payload) or not np.isfinite(distance):
                continue
            if allowed is not None and not allowed[index]:
                continue
            row = payload.iloc[index]
            try:
                value = row.get("metadata_json")
                metadata = json.loads(value) if isinstance(value, str) else {}
            except json.JSONDecodeError:
                metadata = {}
            hits.append(
                {
                    "text": row.get("text") or "",
                    "metadata": metadata,
                    "source": {
                        "source_id": row.get("source_id") or "",
                        "source_name": row.get("source_name") or "",
                    },
                    "source_id": row.get("source_id") or "",
                    "content_type": row.get("content_type") or "",
                    "page_number": _as_int(row.get("page_number")),
                    "_distance": float(distance),
                    "_score": _similarity(float(distance), self.metric),
                }
            )
        return hits

    # -- unsupported service-layer surface --------------------------------

    def _unsupported(self, name: str):
        raise NotImplementedError(
            f"CuvsVDB does not implement {name}(); the cuVS backend supports fixed-table "
            "ingest and retrieval only. Use the LanceDB backend for the service collection API."
        )

    def create_collection(self, **kwargs: Any):
        self._unsupported("create_collection")

    def get_collection(self, **kwargs: Any):
        self._unsupported("get_collection")

    def list_collections(self, **kwargs: Any):
        self._unsupported("list_collections")

    def update_collection(self, **kwargs: Any):
        self._unsupported("update_collection")

    def delete_collection(self, **kwargs: Any):
        self._unsupported("delete_collection")

    def get_document(self, **kwargs: Any):
        self._unsupported("get_document")

    def list_documents(self, **kwargs: Any):
        self._unsupported("list_documents")

    def delete_document(self, **kwargs: Any):
        self._unsupported("delete_document")

    def write_collection(self, records: list, **kwargs: Any):
        self._unsupported("write_collection")

    def retrieve_collection(self, queries: list, **kwargs: Any):
        self._unsupported("retrieve_collection")


def _iter_records(records: Any):
    """Yield record dicts from either a flat list or the nested batch shape."""
    for item in records or []:
        if isinstance(item, dict):
            yield item
        elif isinstance(item, list):
            yield from (entry for entry in item if isinstance(entry, dict))


def _as_vector(value: Any, dim: int) -> np.ndarray | None:
    if value is None:
        return None
    array = np.asarray(value, dtype=np.float32).ravel()
    if array.size != dim or not np.isfinite(array).all():
        return None
    return array


def _as_int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return -1


def _normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize rows so squared euclidean distance ranks like cosine."""
    with np.errstate(over="ignore", under="ignore"):
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    stable = np.isfinite(norms) & (norms >= np.sqrt(np.finfo(np.float32).tiny))
    normalized = np.empty_like(vectors)
    np.divide(vectors, norms, out=normalized, where=stable)
    unstable = ~stable.ravel()
    if unstable.any():
        values = vectors[unstable].astype(np.float64)
        norms = np.linalg.norm(values, axis=1, keepdims=True)
        normalized[unstable] = values / np.where(norms == 0, 1, norms)
    return np.ascontiguousarray(normalized, dtype=np.float32)


def _similarity(distance: float, metric: str) -> float:
    """Convert a distance to a similarity score.

    For unit vectors ``sqeuclidean = 2 - 2 * cosine``, so the inversion is exact.
    """
    if metric == "sqeuclidean":
        return 1.0 - distance / 2.0
    if metric == "inner_product":
        return distance
    raise ValueError(f"Unsupported cuVS metric: {metric}")


def _pack_bitset(mask: np.ndarray) -> np.ndarray:
    """Pack a boolean mask into the uint32 bitset cuVS expects (bit 1 = keep)."""
    padded = np.zeros(((mask.size + 31) // 32) * 32, dtype=bool)
    padded[: mask.size] = mask
    bits = padded.reshape(-1, 32)
    weights = (1 << np.arange(32, dtype=np.uint32)).astype(np.uint32)
    return (bits * weights).sum(axis=1, dtype=np.uint32)

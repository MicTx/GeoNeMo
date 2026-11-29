# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SAFE-native ingestion facade independent of NeMo Retriever's GraphIngestor.

``GeoIngestor`` owns the graph and executor used for Sentinel-2 SAFE products.
It reuses NeMo Retriever's graph primitives and embedding/VDB operators, but it
does not use its document extraction planner or ``GraphIngestor`` pipeline.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal, Self

import pandas as pd
from nemo_retriever.ingestor import ingestor

from cugeo.pipeline.chipper import ChipSpec
from cugeo.pipeline.ingest import (
    default_db_uri,
    preflight_embedding,
    resolve_api_key,
    resolve_embedding_endpoint,
    resolve_embedding_model,
)
from cugeo.pipeline.ingest_report import (
    IngestReport,
    collect_source_stats,
    summarize_result,
)
from cugeo.pipeline.l1b import is_l1b_granule_dir, is_l1b_granule_tar, resolve_input_paths
from cugeo.pipeline.pipeline import GeoFusedActor, GeoPipelineConfig, build_geo_graph
from cugeo.pipeline.safe import SafeProduct
from cugeo.pipeline.vectorstore import count_store, ingestion_run

logger = logging.getLogger(__name__)

GeoRunMode = Literal["inprocess", "batch"]
ExecutorFactory = Callable[[Any], Any]

#: Stage that decodes and chips the SAFE product; the CPU budget belongs here.
#: cugeo-raster is preferred when that stage is in the graph.
RASTER_STAGE_NAME = "Sentinel2RasterOperator"
CPU_STAGE_NAME = "Sentinel2ChipOperator"
EMBED_STAGE_NAME = "ClayEmbedOperator"
NIM_EMBED_STAGE_NAME = "_BatchEmbedActor"
VDB_STAGE_NAME = "IngestVdbOperator"
#: Pass-through stages still need a slot to be schedulable.
SUPPORT_STAGE_CPUS = 1.0


def create_geo_ingestor(
    *,
    run_mode: GeoRunMode = "batch",
    config: GeoPipelineConfig | None = None,
    **kwargs: Any,
) -> GeoIngestor:
    """Create a SAFE-specific ingestor with its own graph and executor lifecycle."""
    return GeoIngestor(run_mode=run_mode, config=config, **kwargs)


class GeoIngestor(ingestor):
    """Build and execute the complete ingestion graph for SAFE products.

    The class deliberately mirrors the useful parts of ``GraphIngestor``'s
    fluent API while remaining independent of its document extraction graph.
    Override :meth:`build_graph` or inject an ``executor_factory`` to evolve
    SAFE processing without changing upstream NeMo Retriever.
    """

    RUN_MODE = "geo"

    def __init__(
        self,
        *,
        run_mode: GeoRunMode = "batch",
        config: GeoPipelineConfig | None = None,
        ray_address: str | None = None,
        batch_size: int = 1,
        workers: int = 1,
        num_cpus: float = 1,
        num_gpus: float = 1,
        node_overrides: dict[str, dict[str, Any]] | None = None,
        executor_factory: ExecutorFactory | None = None,
        show_progress: bool = True,
        log_file: str | Path | None = None,
    ) -> None:
        super().__init__()
        if run_mode not in {"inprocess", "batch"}:
            raise ValueError(f"GeoIngestor supports run modes 'inprocess' and 'batch'; got {run_mode!r}.")
        self.run_mode = run_mode
        self.config = config or GeoPipelineConfig(chip=ChipSpec())
        self.ray_address = ray_address
        self.batch_size = batch_size
        self.workers = max(1, int(workers))
        self.num_cpus = num_cpus
        self.num_gpus = num_gpus
        self.node_overrides = dict(node_overrides or {})
        self.executor_factory = executor_factory
        self.show_progress = show_progress
        self.log_file = Path(log_file).expanduser() if log_file else None
        self.last_report: IngestReport | None = None

    def products(self, products: str | Path | Sequence[str | Path]) -> Self:
        """Add one or more Sentinel-2 SAFE product directories."""
        values = [products] if isinstance(products, (str, Path)) else list(products)
        self._documents.extend(str(Path(value).expanduser().resolve()) for value in values)
        return self

    def files(self, documents: str | list[str]) -> Self:
        """Alias for :meth:`products`, matching the upstream ingestor interface."""
        return self.products(documents)

    def chip(self, spec: ChipSpec | None = None, **kwargs: Any) -> Self:
        """Configure SAFE chipping."""
        resolved = spec or self.config.chip
        if kwargs:
            resolved = replace(resolved, **kwargs)
        self.config = replace(self.config, chip=resolved)
        return self

    def raster(self, backend: str | None = None) -> Self:
        """Configure the cugeo-raster SAFE JPEG2000 decoder."""
        self.config = replace(self.config, raster_backend=backend)
        return self

    def embed(
        self,
        params: Any = None,
        *,
        api_key: str | None = None,
        embedding_endpoint: str | None = None,
        embed_model: str | None = None,
        embed_backend: str | None = None,
        **kwargs: Any,
    ) -> Self:
        """Configure the hosted NIM embedding stage. Clay uses SentinelIngestor."""
        if params is not None:
            api_key = api_key or getattr(params, "api_key", None)
            embedding_endpoint = embedding_endpoint or getattr(params, "embedding_endpoint", None)
            embed_model = (
                embed_model or getattr(params, "embed_model_name", None) or getattr(params, "model_name", None)
            )
            embed_backend = embed_backend or getattr(params, "embed_backend", None)
        unknown = set(kwargs) - {"model_name", "embed_model_name", "embed_invoke_url", "embed_backend"}
        if unknown:
            raise TypeError(f"Unsupported GeoIngestor embed options: {', '.join(sorted(unknown))}")
        embedding_endpoint = embedding_endpoint or kwargs.get("embedding_endpoint") or kwargs.get("embed_invoke_url")
        embed_model = embed_model or kwargs.get("embed_model_name") or kwargs.get("model_name")
        embed_backend = embed_backend or kwargs.get("embed_backend")
        self.config = replace(
            self.config,
            api_key=api_key,
            embedding_endpoint=embedding_endpoint,
            embed_model=embed_model,
            embed_backend=embed_backend,
        )
        return self

    def vdb_upload(
        self,
        params: Any = None,
        *,
        backend: str | None = None,
        uri: str | None = None,
        table_name: str | None = None,
        overwrite: bool | None = None,
        vector_dim: int | None = None,
        **kwargs: Any,
    ) -> Self:
        """Configure the vector-store sink for this geo graph."""
        if params is not None:
            uri = uri or getattr(params, "uri", None) or getattr(params, "lancedb_uri", None)
            table_name = table_name or getattr(params, "table_name", None) or getattr(params, "lancedb_table", None)
            overwrite = overwrite if overwrite is not None else getattr(params, "overwrite", None)
            vector_dim = vector_dim or getattr(params, "vector_dim", None)
        if kwargs:
            raise TypeError(f"Unsupported GeoIngestor VDB options: {', '.join(sorted(kwargs))}")
        new_backend = backend or self.config.backend
        if uri is None and backend is not None:
            uri = default_db_uri(new_backend)
        self.config = replace(
            self.config,
            backend=new_backend,
            db_uri=uri or self.config.db_uri,
            table_name=table_name or self.config.table_name,
            overwrite=self.config.overwrite if overwrite is None else overwrite,
            vector_dim=vector_dim or self.config.vector_dim,
        )
        return self

    def build_graph(self) -> Any:
        """Build the SAFE-specific graph owned by this ingestor."""
        return build_geo_graph(self.config)

    def build_executor(self, graph: Any) -> Any:
        """Build the configured executor for *graph*.

        Applications can inject ``executor_factory`` or subclass this method to
        tune execution independently from NeMo Retriever's ``GraphIngestor``.
        """
        if self.executor_factory is not None:
            return self.executor_factory(graph)
        if self.run_mode == "inprocess":
            from nemo_retriever.graph import InprocessExecutor

            return InprocessExecutor(graph, show_progress=self.show_progress)

        from nemo_retriever.graph.graph_pipeline_registry import collect_nodes

        overrides = self._batch_node_overrides(graph)
        for node in collect_nodes(graph):
            kind = node.operator_class
            if isinstance(kind, type) and issubclass(kind, GeoFusedActor):
                if float(overrides[node.name].get("num_gpus", 0)) <= 0:
                    raise ValueError("Native raster decoding requires a positive Ray GPU reservation per worker")
        from nemo_retriever.graph import RayDataExecutor

        return RayDataExecutor(
            graph,
            ray_address=self.ray_address,
            batch_size=self.batch_size,
            num_cpus=self.num_cpus,
            num_gpus=self.num_gpus,
            node_overrides=overrides,
        )

    def _batch_node_overrides(self, graph: Any) -> dict[str, dict[str, Any]]:
        """Plan Ray concurrency and per-stage CPU/GPU reservations.

        ``num_cpus`` / ``num_gpus`` are per-worker budgets for the pipeline, not
        per graph stage. Ray reserves ``concurrency * num_cpus`` on every stage,
        so handing the full budget to all five stages would ask the cluster for
        five times what the run actually needs. The budget goes to the stage
        that does the work; the pass-through stages get a token CPU each.
        """
        from nemo_retriever.graph.graph_pipeline_registry import collect_nodes

        nodes = list(collect_nodes(graph))
        cpu_stage = self._cpu_stage_name(nodes)
        gpu_stage = self._gpu_stage_name(nodes)
        support_cpus = min(SUPPORT_STAGE_CPUS, float(self.num_cpus))
        merged: dict[str, dict[str, Any]] = {name: dict(values) for name, values in self.node_overrides.items()}
        for node in nodes:
            entry = dict(merged.get(node.name, {}))
            requires_global = bool(getattr(node.operator_class, "REQUIRES_GLOBAL_BATCH", False))
            entry.setdefault("concurrency", 1 if requires_global else self.workers)
            entry.setdefault("num_cpus", float(self.num_cpus) if node.name == cpu_stage else support_cpus)
            entry.setdefault("num_gpus", float(self.num_gpus) if node.name == gpu_stage else 0.0)
            merged[node.name] = entry
        self._share_gpu_with_raster_stage(merged, gpu_stage)
        return merged

    def _share_gpu_with_raster_stage(self, merged: dict[str, dict[str, Any]], gpu_stage: str | None) -> None:
        """Split a GPU only when decode and embedding are still separate stages.

        The live graph is one actor, so this does not run for ``GeoFusedActor``.
        It remains for a graph that still has both a raster stage and an
        embedder: Ray hides every GPU from an actor whose ``num_gpus`` is 0.
        """
        if not self.num_gpus or gpu_stage is None or gpu_stage == RASTER_STAGE_NAME:
            return
        if RASTER_STAGE_NAME not in merged or gpu_stage not in merged:
            return
        user_gpu = {name for name, values in self.node_overrides.items() if "num_gpus" in values}
        if RASTER_STAGE_NAME in user_gpu or gpu_stage in user_gpu:
            return
        share = float(self.num_gpus) / 2.0
        merged[RASTER_STAGE_NAME]["num_gpus"] = share
        merged[gpu_stage]["num_gpus"] = float(self.num_gpus) - share

    def _cpu_stage_name(self, nodes: Sequence[Any]) -> str | None:
        """Stage that gets the per-worker CPU budget: SAFE decode and chipping."""
        names = [node.name for node in nodes]
        for candidate in (RASTER_STAGE_NAME, CPU_STAGE_NAME):
            if candidate in names:
                return candidate
        return names[0] if names else None

    def _gpu_stage_name(self, nodes: Sequence[Any]) -> str | None:
        """Stage that gets the per-worker GPU budget, or ``None`` when none were asked for.

        Global-batch stages are excluded: the executor forces ``batch_size=None``
        on them, and Ray rejects ``map_batches`` that request GPUs without a
        batch size. That rules out the VDB sink, so the embedding actor carries
        the reservation.
        """
        if not self.num_gpus:
            return None
        eligible = [
            node.name for node in nodes if not getattr(node.operator_class, "REQUIRES_GLOBAL_BATCH", False)
        ]
        if not eligible:
            return None
        for candidate in (EMBED_STAGE_NAME, NIM_EMBED_STAGE_NAME, VDB_STAGE_NAME):
            if candidate in eligible:
                return candidate
        return eligible[-1]

    def planned_resources(self, graph: Any | None = None) -> tuple[float, float]:
        """Return the ``(CPUs, GPUs)`` this configuration will ask Ray to reserve."""
        overrides = self._batch_node_overrides(graph if graph is not None else self.build_graph())
        cpus = 0.0
        gpus = 0.0
        for entry in overrides.values():
            concurrency = entry.get("concurrency", 1)
            count = concurrency if isinstance(concurrency, (int, float)) else max(concurrency)
            cpus += float(count) * float(entry.get("num_cpus", self.num_cpus))
            gpus += float(count) * float(entry.get("num_gpus", 0.0))
        return cpus, gpus

    def fit_hosted_embed_budget(self, available_cpus: int) -> None:
        """Reduce worker CPU requests to fit the host while preserving native decode GPUs."""
        import math

        graph = self.build_graph()
        while self.planned_resources(graph)[0] > available_cpus:
            cpus, _gpus = self.planned_resources(graph)
            overflow = cpus - available_cpus
            if self.num_cpus > 1:
                step = max(1.0, math.ceil(overflow / self.workers))
                self.num_cpus = max(1.0, float(self.num_cpus) - step)
                continue
            if self.workers > 1:
                self.workers -= 1
                continue
            break
        cpus, gpus = self.planned_resources(graph)
        if cpus > available_cpus:
            raise ValueError(
                f"Hosted embedding needs {cpus:g} CPUs and Ray has {available_cpus} available."
            )
        logger.info(
            "Hosted embedding Ray plan: %s workers, %s CPUs/worker, %s GPUs "
            "(%s CPUs reserved, %s available)",
            self.workers,
            self.num_cpus,
            gpus,
            cpus,
            available_cpus,
        )

    def source_dataframe(self) -> pd.DataFrame:
        """Validate configured SAFE products and return the graph input rows."""
        if not self._documents:
            raise ValueError("No SAFE products configured. Call products() before ingest().")
        rows = []
        for value in self._documents:
            paths = resolve_input_paths(value)
            if paths and is_l1b_granule_tar(paths[0]):
                logger.info("Resolved %s to %d L1B granule archives", value, len(paths))
                rows.extend({"path": str(path)} for path in paths)
                continue
            if len(paths) == 1 and is_l1b_granule_dir(paths[0]):
                rows.append({"path": str(paths[0])})
                continue
            product = SafeProduct.from_dir(paths[0] if paths else value)
            rows.append({"path": str(product.root)})
        return pd.DataFrame(rows)

    def _preflight(self) -> None:
        _ = self.config.resolved_embed_backend
        preflight_embedding(
            api_key=resolve_api_key(self.config.api_key),
            endpoint=resolve_embedding_endpoint(self.config.embedding_endpoint),
            model=resolve_embedding_model(self.config.embed_model),
        )

    def ingest(self, params: Any = None, **kwargs: Any) -> Any:
        """Preflight, build, and execute this ingestor's SAFE graph."""
        if params is not None or kwargs:
            raise TypeError("GeoIngestor.ingest() does not accept per-run overrides; configure the ingestor first.")
        from cugeo.pipeline.session_log import attach_session_log

        attach_session_log(self.log_file)
        self._preflight()
        with ingestion_run(self.config.resolved_db_uri, self.config.table_name, overwrite=self.config.overwrite):
            return self._ingest()

    def _ingest(self) -> Any:
        source = self.source_dataframe()
        products, source_files, source_bytes, tci_files, tci_bytes = collect_source_stats(
            source["path"].tolist() if "path" in getattr(source, "columns", []) else self._documents
        )
        if self.executor_factory is None:
            self._release_store_overwrite()
        executor = self.build_executor(self.build_graph())
        if self.executor_factory is not None:
            result = executor.ingest(source)
        elif self.run_mode == "inprocess":
            result = executor.ingest(source)
        else:
            from nemo_retriever.common.ray_runtime import ensure_local_ray_runtime

            ray = ensure_local_ray_runtime(self.ray_address)
            result = executor.ingest(ray.data.from_pandas(source))
        chips, embeddings, dim = summarize_result(result)
        rows_in_store, store_bytes = count_store(
            self.config.backend, self.config.resolved_db_uri, self.config.table_name
        )
        self.last_report = IngestReport(
            products=products,
            source_files=source_files,
            source_bytes=source_bytes,
            tci_files=tci_files,
            tci_bytes=tci_bytes,
            chips=chips,
            embeddings=embeddings,
            embedding_dim=dim,
            backend=self.config.backend,
            db_uri=self.config.resolved_db_uri,
            table_name=self.config.table_name,
            rows_written=embeddings,
            rows_in_store=rows_in_store,
            store_bytes=store_bytes,
        )
        return result

    def _release_store_overwrite(self) -> None:
        """Let the first fused actor of this run clear the table, then append."""
        if not self.config.overwrite:
            return
        marker = Path(self.config.resolved_db_uri).expanduser().resolve() / f".{self.config.table_name}.overwrite.lock"
        import fcntl

        marker.parent.mkdir(parents=True, exist_ok=True)
        with marker.open("a+") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                handle.truncate(0)
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


__all__ = [
    "GeoIngestor",
    "GeoRunMode",
    "IngestReport",
    "create_geo_ingestor",
]

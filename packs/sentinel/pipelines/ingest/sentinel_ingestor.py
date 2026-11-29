# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sentinel ingestion facade.

``SentinelIngestor`` owns one fused graph stage. It assigns each actor the
metadata files that actor should open. The actor then reads those files with
the selected raster backend. Ray Data only carries the path lists, so imagery stays on the device
that read it. Ray Data must not gain additional stages for this pipeline,
because those stages shuffle batches between workers.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, Self

import pandas as pd
from nemo_retriever.ingestor import ingestor

from cugeo.pipeline.clay_embed import CLAY_CHIP_SIZE
from cugeo.pipeline.ingest import DEFAULT_CUVS_URI, DEFAULT_TABLE_NAME
from cugeo.pipeline.l1b import is_l1b_granule_dir, is_l1b_granule_tar, is_l1b_metadata
from cugeo.pipeline.safe import ProductCapabilityError
from cugeo.pipeline.sentinel_pipeline import (
    DEFAULT_CLAY_BATCH_SIZE,
    DEFAULT_VIEW,
    FUSED_STAGE_NAME,
    RasterBackend,
    build_sentinel_graph,
    discover_sentinel_products,
    resolve_raster_backend,
)

logger = logging.getLogger(__name__)

SentinelRunMode = Literal["inprocess", "batch"]


def create_sentinel_ingestor(**kwargs: Any) -> SentinelIngestor:
    """Create a Sentinel ingestor."""
    return SentinelIngestor(**kwargs)


class SentinelIngestor(ingestor):
    """Execute the single fused Sentinel stage."""

    RUN_MODE = "sentinel"

    def __init__(
        self,
        *,
        run_mode: SentinelRunMode = "batch",
        view: str = DEFAULT_VIEW,
        chip_size: int = CLAY_CHIP_SIZE,
        chip_stride: int | None = None,
        chip_limit: int | None = None,
        chip_bbox: tuple[float, float, float, float] | None = None,
        max_nodata_fraction: float = 0.10,
        clay_batch_size: int = DEFAULT_CLAY_BATCH_SIZE,
        cuvs_uri: str = DEFAULT_CUVS_URI,
        cuvs_table: str = DEFAULT_TABLE_NAME,
        raster_backend: RasterBackend = "cugeo_raster",
        ray_address: str | None = None,
        batch_size: int = 1,
        workers: int = 1,
        num_cpus: float = 1,
        num_gpus: float = 1,
        show_progress: bool = True,
        executor_factory: Any | None = None,
        clay_impl: str | None = None,
        clay_precision: str | None = None,
        reference_manifest: str | None = None,
        l1b_manifest: str | None = None,
    ) -> None:
        super().__init__()
        if run_mode not in {"inprocess", "batch"}:
            raise ValueError(f"SentinelIngestor supports run modes 'inprocess' and 'batch'; got {run_mode!r}.")
        self.run_mode = run_mode
        self.view = view
        if chip_limit is not None and chip_limit < 1:
            raise ValueError("chip_limit must be positive")
        self.chip_limit = chip_limit
        self.chip_bbox = chip_bbox
        if chip_bbox is not None and (reference_manifest or l1b_manifest):
            raise ValueError("chip_bbox applies to L2A products without a manifest")
        if not 0 <= max_nodata_fraction <= 1:
            raise ValueError("max_nodata_fraction must be between 0 and 1")
        self.max_nodata_fraction = max_nodata_fraction
        self.chip_size = chip_size
        self.chip_stride = chip_stride
        self.clay_batch_size = clay_batch_size
        self.cuvs_uri = cuvs_uri
        self.cuvs_table = cuvs_table
        self.raster_backend = resolve_raster_backend(raster_backend)
        self.ray_address = ray_address
        self.batch_size = batch_size
        self.workers = max(1, int(workers))
        self.num_cpus = num_cpus
        self.num_gpus = num_gpus
        self.show_progress = show_progress
        self.executor_factory = executor_factory
        self.clay_impl = clay_impl
        self.clay_precision = clay_precision
        self.reference_manifest = reference_manifest
        self.l1b_manifest = l1b_manifest
        self.last_reads: pd.DataFrame | None = None

    def products(self, products: str | Path | Sequence[str | Path]) -> Self:
        """Add Sentinel products as the metadata files the selected raster backend opens."""
        values = [products] if isinstance(products, (str, Path)) else list(products)
        for value in values:
            found = discover_sentinel_products(value, allow_l1b=self.l1b_manifest is not None)
            l1bs = [p for p in found if is_l1b_granule_dir(p) or is_l1b_granule_tar(p) or is_l1b_metadata(p)]
            if self.l1b_manifest and len(l1bs) != len(found):
                raise ValueError("Use a dedicated L1B worker and store when supplying l1b_manifest")
            unsupported = [path for path in found if path.name != "MTD_MSIL2A.xml" and path not in l1bs]
            if unsupported:
                raise ProductCapabilityError(
                    f"Clay ingestion accepts only L2A SAFE products; unsupported input: {unsupported[0]}"
                )
            if l1bs:
                from cugeo.pipeline.sentinel_l1b import load_plan

                if self.chip_size != 128 or self.reference_manifest:
                    raise ValueError("L1B ingestion requires 128px chips without reference footprints")
                for source in l1bs:
                    load_plan(self.l1b_manifest, source)
            if len(found) > 1:
                logger.info("Resolved %s to %d Sentinel metadata files", value, len(found))
            self._documents.extend(str(item) for item in found)
        return self

    def files(self, documents: str | list[str]) -> Self:
        """Alias for :meth:`products`."""
        return self.products(documents)

    def chip(self, spec: Any = None, **kwargs: Any) -> Self:
        """Configure product chipping."""
        raise NotImplementedError

    def raster(self, backend: str | None = None) -> Self:
        """Configure raster decoding."""
        raise NotImplementedError

    def embed(self, params: Any = None, **kwargs: Any) -> Self:
        """Configure embedding."""
        raise NotImplementedError

    def vdb_upload(self, params: Any = None, **kwargs: Any) -> Self:
        """Configure the vector-store sink."""
        raise NotImplementedError

    def build_graph(self) -> Any:
        """Build the single fused Sentinel stage."""
        return build_sentinel_graph(
            view=self.view,
            chip_size=self.chip_size,
            chip_stride=self.chip_stride,
            chip_limit=self.chip_limit,
            chip_bbox=self.chip_bbox,
            max_nodata_fraction=self.max_nodata_fraction,
            clay_batch_size=self.clay_batch_size,
            cuvs_uri=self.cuvs_uri,
            cuvs_table=self.cuvs_table,
            raster_backend=self.raster_backend,
            clay_impl=self.clay_impl,
            clay_precision=self.clay_precision,
            reference_manifest=self.reference_manifest,
            l1b_manifest=self.l1b_manifest,
        )

    def build_executor(self, graph: Any) -> Any:
        """Build an executor that runs the fused stage as one actor."""
        if self.executor_factory is not None:
            return self.executor_factory(graph)
        if self.run_mode == "inprocess":
            from nemo_retriever.graph import InprocessExecutor

            return InprocessExecutor(graph, show_progress=self.show_progress)

        from nemo_retriever.graph import RayDataExecutor

        return RayDataExecutor(
            graph,
            ray_address=self.ray_address,
            batch_size=self.batch_size,
            num_cpus=self.num_cpus,
            num_gpus=self.num_gpus,
            node_overrides=self._fused_node_overrides(),
        )

    def _fused_node_overrides(self) -> dict[str, dict[str, Any]]:
        """Give the only stage the whole worker budget.

        Each actor owns one file list. Ray Data's default of two tasks in flight
        lets the first ready actor take every list, after which the idle actors
        are removed and their GPUs sit unused.
        """
        import ray.data

        return {
            FUSED_STAGE_NAME: {
                "concurrency": self.workers,
                "compute": ray.data.ActorPoolStrategy(
                    size=self.workers,
                    max_tasks_in_flight_per_actor=1,
                ),
                "num_cpus": float(self.num_cpus),
                "num_gpus": float(self.num_gpus),
            }
        }

    def planned_resources(self, graph: Any | None = None) -> tuple[float, float]:
        """Return the ``(CPUs, GPUs)`` reserved for the fused actor."""
        del graph
        return float(self.workers) * float(self.num_cpus), float(self.workers) * float(self.num_gpus)

    def configured_files(self) -> list[str]:
        """Return the SAFE metadata files the native reader will open, in discovery order."""
        if not self._documents:
            raise ValueError("No Sentinel products configured. Call products() before ingest().")
        return list(self._documents)

    def file_assignments(self) -> list[list[str]]:
        """Return one file list per actor.

        Batch mode round-robins files across the GPU workers. In-process mode
        keeps every file on the single local reader.
        """
        workers = self.workers if self.run_mode == "batch" else 1
        return assign_files(self.configured_files(), workers)

    def source_dataframe(self) -> pd.DataFrame:
        """Return one graph row per actor, each row holding that actor's files."""
        return pd.DataFrame({"files": self.file_assignments()})

    def ingest(self, params: Any = None, **kwargs: Any) -> pd.DataFrame:
        """Run the fused CUDA reader and retain its per-product counts."""
        if params is not None or kwargs:
            raise TypeError("SentinelIngestor.ingest() does not accept per-run overrides.")
        from cugeo.pipeline.vectorstore import ingestion_run

        with ingestion_run(self.cuvs_uri, self.cuvs_table, overwrite=False):
            return self._ingest()

    def _ingest(self) -> pd.DataFrame:
        source = self.source_dataframe()
        executor = self.build_executor(self.build_graph())
        if self.executor_factory is not None or self.run_mode == "inprocess":
            result = executor.ingest(source)
        else:
            from nemo_retriever.common.ray_runtime import ensure_local_ray_runtime

            ray = ensure_local_ray_runtime(self.ray_address)
            # One block is one actor task. Each block is that actor's file list,
            # and the actor opens those files itself. Splitting further would
            # turn sequential product reads back into per-file Ray tasks.
            block_count = len(source)
            file_count = sum(len(group) for group in source["files"])
            logger.info(
                "Assigning %d files to %d actors (%d GPU workers configured)",
                file_count,
                block_count,
                self.workers,
            )
            dataset = ray.data.from_pandas(source, override_num_blocks=block_count)
            result = executor.ingest(dataset)
        frame = result if isinstance(result, pd.DataFrame) else pd.DataFrame(result)
        self.last_reads = frame
        return frame


def assign_files(files: Sequence[str], workers: int) -> list[list[str]]:
    """Round-robin *files* into ``min(workers, len(files))`` non-empty lists."""
    if workers < 1:
        raise ValueError(f"worker count must be positive; got {workers}.")
    if not files:
        return []
    count = min(int(workers), len(files))
    buckets: list[list[str]] = [[] for _ in range(count)]
    for index, path in enumerate(files):
        buckets[index % count].append(path)
    return buckets


__all__ = [
    "SentinelIngestor",
    "SentinelRunMode",
    "assign_files",
    "create_sentinel_ingestor",
]

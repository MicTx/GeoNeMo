# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Single-stage Sentinel ingestion.

The whole Sentinel pipeline is one fused stage, ``SentinelFusedOperator``.
JPEG2000 decoding, GPU slicing, batched Clay embedding, and the cuVS fragment
write run on ``SentinelCudaIoActor`` so pixels and vectors stay on the CUDA
device that produced them. Do not add downstream Ray Data stages for those
steps: Ray Data would serialize the batches and shuffle them off that device.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Sequence
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from nemo_retriever.operators.abstract_operator import AbstractOperator

from cugeo.pipeline.clay_embed import (
    CLAY_CHIP_SIZE,
    CLAY_HF_FILE,
    CLAY_HF_REPO,
    CLAY_VECTOR_DIM,
    ClayEncoder,
)
from cugeo.pipeline.l1b import is_l1b_granule_dir, is_l1b_granule_tar, is_l1b_metadata
from cugeo.pipeline.safe import ProductCapabilityError, SafeProduct

FUSED_STAGE_NAME = "SentinelFusedOperator"
DEFAULT_VIEW = "10m"
DEFAULT_CLAY_BATCH_SIZE = 64
RasterBackend = Literal["cugeo_raster"]
RASTER_BACKENDS: tuple[RasterBackend, ...] = ("cugeo_raster",)
_METADATA_NAMES = {"MTD_MSIL1C.xml", "MTD_MSIL2A.xml"}
_SKIP_WALK_DIRS = frozenset({"AUX_DATA", "HTML", "IMG_DATA", "QI_DATA", "rep_info"})
READ_COLUMNS = (
    "path",
    "metadata_path",
    "dataset",
    "raster_backend",
    "view",
    "height",
    "width",
    "count",
    "dtype",
    "device_id",
    "nbytes",
    "chips",
    "chip_size",
    "clay_batch_size",
    "embedding_batches",
    "embeddings",
    "embedding_nbytes",
    "cuvs_rows",
)


def is_sentinel_metadata(path: Path) -> bool:
    """Return whether *path* is a Sentinel-2 SAFE metadata entry point."""
    return path.name in _METADATA_NAMES


def discover_sentinel_products(product: str | Path, *, allow_l1b: bool = False) -> list[Path]:
    """Return the SAFE metadata file for each product under *product*.

    A metadata file is returned unchanged. A SAFE directory or granule directory
    becomes that directory's metadata file. A corpus whose metadata lives
    several directories down, such as ``uuid/granule/*.xml``, becomes one file
    per granule.
    """
    path = Path(product).expanduser().resolve()
    if path.is_file():
        if is_l1b_metadata(path) or is_l1b_granule_tar(path):
            if allow_l1b:
                return [path]
            raise ProductCapabilityError("Clay supports only L2A SAFE products; L1B geometry is unsupported")
        if is_sentinel_metadata(path):
            return [path]
        raise ValueError(f"{path} is not Sentinel-2 SAFE metadata.")
    if not path.is_dir():
        raise ValueError(f"Sentinel product does not exist: {path}")

    if allow_l1b and is_l1b_granule_dir(path):
        return [path]
    found = _metadata_under(path)
    if allow_l1b:
        from cugeo.pipeline.l1b import resolve_input_paths

        archives = [p for p in resolve_input_paths(path) if is_l1b_granule_tar(p)]
        granules = sorted({p.parent for p in path.rglob("*MTD_L1B_GR*.xml")})
        found.extend(archives)
        found.extend(granules)
    if not found and is_l1b_granule_dir(path):
        raise ProductCapabilityError("Clay supports only L2A SAFE products; L1B geometry is unsupported")
    if not found:
        raise ValueError(f"{path} does not contain Sentinel-2 metadata.")
    by_parent: dict[Path, list[Path]] = {}
    for item in found:
        by_parent.setdefault(item if item.is_dir() or is_l1b_granule_tar(item) else item.parent, []).append(item)
    products: list[Path] = []
    for parent, items in sorted(by_parent.items()):
        if len(items) != 1:
            raise ValueError(f"{parent} contains multiple Sentinel metadata files.")
        products.append(items[0].resolve())
    return products


def resolve_sentinel_metadata(product: str | Path) -> Path:
    """Resolve one product directory or metadata file to one Sentinel XML."""
    path = Path(product).expanduser().resolve()
    products = discover_sentinel_products(path)
    if len(products) != 1:
        raise ValueError(f"{path} contains {len(products)} Sentinel products; pass one granule or SAFE directory.")
    return products[0]


def resolve_raster_backend(value: str) -> RasterBackend:
    """Validate a fused-pipeline raster backend name."""
    backend = value.strip().lower()
    if backend not in RASTER_BACKENDS:
        raise ValueError(f"Unknown raster backend {value!r}; expected one of {', '.join(RASTER_BACKENDS)}")
    return backend  # type: ignore[return-value]


class SentinelCudaIoActor:
    """Chip and embed one Sentinel product on the CUDA device that owns the actor.

    Ray Data runs :class:`SentinelFusedOperator` as the actor for the fused
    pipeline. L2A and explicitly configured L1B products use ten-band loaders with bounded
    Clay batches. This avoids launching one
    JPEG2000 decoder per chip. Each batch is appended to the cuVS store before
    its device memory is released. The checkpoint is loaded once per long-lived
    actor. Chips and vectors stay off the Ray DataFrame.
    """

    def __init__(
        self,
        chip_size: int = CLAY_CHIP_SIZE,
        clay_batch_size: int = DEFAULT_CLAY_BATCH_SIZE,
        encoder: Any | None = None,
        cuvs_uri: str = "./cuvs_store",
        cuvs_table: str = "sentinel2_chips",
        store: Any | None = None,
        raster_backend: RasterBackend = "cugeo_raster",
        clay_impl: str | None = None,
        clay_precision: str | None = None,
        chip_stride: int | None = None,
        chip_limit: int | None = None,
        chip_bbox: tuple[float, float, float, float] | None = None,
        max_nodata_fraction: float = 0.10,
        reference_manifest: str | None = None,
        l1b_manifest: str | None = None,
    ) -> None:
        if chip_size < 1:
            raise ValueError(f"chip size must be positive; got {chip_size}.")
        if clay_batch_size < 1:
            raise ValueError(f"Clay batch size must be positive; got {clay_batch_size}.")
        if chip_limit is not None and chip_limit < 1:
            raise ValueError("chip_limit must be positive")
        self.chip_limit = chip_limit
        self.chip_bbox = chip_bbox
        if chip_bbox is not None and (reference_manifest or l1b_manifest):
            raise ValueError("chip_bbox applies to L2A products without a manifest")
        if not 0 <= max_nodata_fraction <= 1:
            raise ValueError("max_nodata_fraction must be between 0 and 1")
        self.max_nodata_fraction = max_nodata_fraction
        self.chip_size = int(chip_size)
        self.chip_stride = self.chip_size if chip_stride is None else int(chip_stride)
        if not 1 <= self.chip_stride <= self.chip_size:
            raise ValueError("chip stride must be between 1 and chip size")
        self.clay_batch_size = int(clay_batch_size)
        self.clay_impl = clay_impl
        self.reference_manifest = reference_manifest
        self.l1b_manifest = l1b_manifest
        if reference_manifest:
            if self.chip_size != 256 or clay_impl not in (None, "pytorch"):
                raise ValueError("Reference footprints require 256px chips and the PyTorch encoder")
            if clay_precision not in (None, "fp32"):
                raise ValueError("Reference footprints require fp32 precision")
            self.clay_impl = "pytorch"
            clay_precision = "fp32"
        self.cuvs_uri = cuvs_uri
        self.cuvs_table = cuvs_table
        self.store = store
        self.raster_backend = resolve_raster_backend(raster_backend)
        if encoder is not None and clay_precision is not None and encoder.precision != clay_precision:
            raise ValueError("Injected encoder precision must match clay_precision")
        self.encoder = encoder or ClayEncoder(
            chip_size=self.chip_size, device="cuda", impl=self.clay_impl, precision=clay_precision
        )
        if reference_manifest and self.encoder.impl != "pytorch":
            raise ValueError("Reference footprints require the PyTorch encoder")

    def read_files(self, files: Sequence[str | Path], *, view: str = DEFAULT_VIEW) -> list[dict[str, Any]]:
        """Read files in order, closing shared L1B stream/LUT owners when the list ends."""
        with ExitStack() as resources:
            self._l1b_workload = (resources, {})
            try:
                from cugeo.pipeline.sentinel_l1b import prepare_l1b

                prepare_l1b(self, files, resources, self._l1b_workload[1])
                return [self.read(path, view=view) for path in files]
            finally:
                self._l1b_workload = None

    def read(self, product: str | Path, *, view: str = DEFAULT_VIEW) -> dict[str, Any]:
        """Chip and embed one metadata file, returning counts rather than arrays.

        *product* is the SAFE metadata file. The actor does not search a directory
        for that file; the ingestor assigns the paths before the stage runs.
        """
        if view != "10m":
            raise ValueError("Clay spectral embedding uses a 10m output grid.")
        metadata_path = Path(product).expanduser().resolve()
        if is_l1b_granule_tar(metadata_path) or is_l1b_granule_dir(metadata_path) or is_l1b_metadata(metadata_path):
            from cugeo.pipeline.sentinel_l1b import read_l1b

            return read_l1b(self, metadata_path)
        if not metadata_path.is_file() or not is_sentinel_metadata(metadata_path):
            raise ValueError(f"{metadata_path} is not a Sentinel-2 SAFE metadata file.")
        if metadata_path.name != "MTD_MSIL2A.xml":
            raise ProductCapabilityError("Clay ingestion requires an L2A SAFE product (MTD_MSIL2A.xml)")
        from cugeo.pipeline.sentinel_l2a import read_l2a

        with self._vector_store().product_transaction():
            return read_l2a(self, metadata_path)

    def _embed_batch(
        self,
        chips: list[Any],
        times: list[tuple[float, ...]],
        latlons: list[tuple[float, ...]],
        gsds: list[float],
        centers: list[tuple[int, int, float, float]],
        *,
        metadata_path: Path,
        sensing_time: str,
        page_start: int,
        reference_records: list[dict] | None = None,
        product: Any | None = None,
        source_metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        product = product or SafeProduct.from_dir(metadata_path)
        datacube = self.encoder.prepare_cuda_batch(chips, times=times, latlons=latlons, gsds=gsds)
        batch_size = len(chips)
        chips.clear()
        times.clear()
        latlons.clear()
        gsds.clear()

        vectors = self.encoder.encode_cuda_batch(datacube)
        if tuple(vectors.shape) != (batch_size, CLAY_VECTOR_DIM):
            raise ValueError(
                f"Clay returned vectors with shape {tuple(vectors.shape)}; expected ({batch_size}, {CLAY_VECTOR_DIM})."
            )
        embedding_nbytes = int(vectors.numel() * vectors.element_size())
        host_vectors = host_embeddings(vectors)
        rows = cuvs_payload_rows(
            centers,
            metadata_path=metadata_path,
            sensing_time=sensing_time,
            page_start=page_start,
            chip_size=self.chip_size,
            chip_stride=self.chip_stride,
            product=product,
        )
        if metadata_path.name == "MTD_MSIL2A.xml" or source_metadata is not None:
            for row in rows:
                content = json.loads(row["metadata_json"])
                content.update(source_metadata or {})
                content.update(
                    precision=self.encoder.precision,
                    encoder_impl=self.encoder.impl,
                    vector_normalization="l2",
                    gsd_encoding=10.0,
                )
                row["metadata_json"] = json.dumps(content)
                row.update(preprocessing=content["preprocessing"], precision=self.encoder.precision)
        if reference_records is not None:
            from cugeo.pipeline.clay_reference import PROFILE

            for row, reference in zip(rows, reference_records, strict=True):
                content = json.loads(row["metadata_json"])
                content.pop("chip_stride", None)
                content.pop("chip_overlap", None)
                content.update(
                    cell_id=reference["cell_id"],
                    bbox=reference["bbox"],
                    preprocessing=PROFILE,
                    precision="fp32",
                    vector_normalization="l2",
                    gsd_encoding=10.0,
                )
                row["metadata_json"] = json.dumps(content)
                row.update(cell_id=reference["cell_id"], preprocessing=PROFILE, precision="fp32")
        for row in rows:
            content = json.loads(row["metadata_json"])
            # Include product identity: cell IDs alone repeat between acquisitions.
            location = content.get("cell_id") or f"r{row['chip_row']}_c{row['chip_col']}_s{self.chip_size}"
            row["chip_id"] = f"{product.discriminator}:{location}"
            content["chip_id"] = row["chip_id"]
            contract = {
                "version": 1,
                "model_repo": getattr(self.encoder, "repo_id", CLAY_HF_REPO),
                "model_file": getattr(self.encoder, "filename", CLAY_HF_FILE),
                "sensor": content.get("sensor", "sentinel-2-l2a"),
                "preprocessing": content["preprocessing"],
                "precision": getattr(self.encoder, "precision", "bf16"),
                "encoder_impl": getattr(self.encoder, "impl", self.clay_impl),
                "chip_size": self.chip_size,
                "vector_dim": CLAY_VECTOR_DIM,
                "vector_normalization": "l2",
            }
            if source_metadata is not None:
                contract["l1b_recipe"] = source_metadata["l1b_recipe"]
            row["embedding_contract"] = json.dumps(contract, sort_keys=True)
            content["embedding_contract"] = row["embedding_contract"]
            row["metadata_json"] = json.dumps(content)
        written = int(self._vector_store().append_vectors(host_vectors, rows)["written"])
        if written != batch_size:
            raise ValueError(f"cuVS wrote {written} embeddings; the Clay batch contained {batch_size}.")
        del datacube, vectors, host_vectors
        centers.clear()
        return {
            "embeddings": batch_size,
            "embedding_nbytes": embedding_nbytes,
            "cuvs_rows": written,
        }

    def _vector_store(self) -> Any:
        """Open the shared cuVS store on first write."""
        if self.store is None:
            from cugeo.pipeline.vectorstore.cuvs_store import CuvsVDB

            self.store = CuvsVDB(uri=self.cuvs_uri, table_name=self.cuvs_table, vector_dim=CLAY_VECTOR_DIM)
        return self.store


class SentinelFusedOperator(AbstractOperator):
    """The only Ray Data stage in the Sentinel ingestion pipeline."""

    #: Keep the summary rows as pandas so Ray does not rebuild them through Arrow.
    PRESERVE_PANDAS_OUTPUT = True

    def __init__(
        self,
        view: str = DEFAULT_VIEW,
        chip_size: int = CLAY_CHIP_SIZE,
        chip_stride: int | None = None,
        chip_limit: int | None = None,
        chip_bbox: tuple[float, float, float, float] | None = None,
        max_nodata_fraction: float = 0.10,
        clay_batch_size: int = DEFAULT_CLAY_BATCH_SIZE,
        cuvs_uri: str = "./cuvs_store",
        cuvs_table: str = "sentinel2_chips",
        raster_backend: RasterBackend = "cugeo_raster",
        clay_impl: str | None = None,
        clay_precision: str | None = None,
        reference_manifest: str | None = None,
        l1b_manifest: str | None = None,
    ) -> None:
        super().__init__(
            view=view,
            chip_size=chip_size,
            chip_stride=chip_stride,
            chip_limit=chip_limit,
            chip_bbox=chip_bbox,
            max_nodata_fraction=max_nodata_fraction,
            clay_batch_size=clay_batch_size,
            cuvs_uri=cuvs_uri,
            cuvs_table=cuvs_table,
            raster_backend=raster_backend,
            clay_impl=clay_impl,
            clay_precision=clay_precision,
            reference_manifest=reference_manifest,
            l1b_manifest=l1b_manifest,
        )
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
        self.clay_impl = clay_impl
        self.clay_precision = clay_precision
        self.reference_manifest = reference_manifest
        self.l1b_manifest = l1b_manifest
        self.reader = SentinelCudaIoActor(
            chip_size=chip_size,
            chip_stride=chip_stride,
            chip_limit=chip_limit,
            chip_bbox=chip_bbox,
            max_nodata_fraction=max_nodata_fraction,
            clay_batch_size=clay_batch_size,
            cuvs_uri=cuvs_uri,
            cuvs_table=cuvs_table,
            raster_backend=self.raster_backend,
            clay_impl=clay_impl,
            clay_precision=clay_precision,
            reference_manifest=reference_manifest,
            l1b_manifest=l1b_manifest,
        )

    def preprocess(self, data: Any, **kwargs: Any) -> Any:
        return data

    def process(self, data: Any, **kwargs: Any) -> Any:
        files = file_paths_from_batch(data)
        if not files:
            return pd.DataFrame(columns=list(READ_COLUMNS))
        return pd.DataFrame(self.reader.read_files(files, view=self.view), columns=list(READ_COLUMNS))

    def postprocess(self, data: Any, **kwargs: Any) -> Any:
        return data


def build_sentinel_graph(
    *,
    view: str = DEFAULT_VIEW,
    chip_size: int = CLAY_CHIP_SIZE,
    chip_stride: int | None = None,
    chip_limit: int | None = None,
    chip_bbox: tuple[float, float, float, float] | None = None,
    max_nodata_fraction: float = 0.10,
    clay_batch_size: int = DEFAULT_CLAY_BATCH_SIZE,
    cuvs_uri: str = "./cuvs_store",
    cuvs_table: str = "sentinel2_chips",
    raster_backend: RasterBackend = "cugeo_raster",
    clay_impl: str | None = None,
    clay_precision: str | None = None,
    reference_manifest: str | None = None,
    l1b_manifest: str | None = None,
) -> Any:
    """Build the one-stage graph. There is deliberately no downstream stage."""
    from nemo_retriever.graph import Graph

    return Graph() >> SentinelFusedOperator(
        view=view,
        chip_size=chip_size,
        chip_stride=chip_stride,
        chip_limit=chip_limit,
        chip_bbox=chip_bbox,
        max_nodata_fraction=max_nodata_fraction,
        clay_batch_size=clay_batch_size,
        cuvs_uri=cuvs_uri,
        cuvs_table=cuvs_table,
        raster_backend=raster_backend,
        clay_impl=clay_impl,
        clay_precision=clay_precision,
        reference_manifest=reference_manifest,
        l1b_manifest=l1b_manifest,
    )


def host_embeddings(vectors: Any) -> np.ndarray:
    """Copy one Clay batch to a contiguous float32 host array."""
    if isinstance(vectors, np.ndarray):
        return np.ascontiguousarray(vectors, dtype=np.float32)
    detach = getattr(vectors, "detach", None)
    if callable(detach):
        vectors = detach()
    cpu = getattr(vectors, "cpu", None)
    if callable(cpu):
        vectors = cpu()
    numpy = getattr(vectors, "numpy", None)
    if callable(numpy):
        return np.ascontiguousarray(numpy(), dtype=np.float32)
    device_to_host = getattr(vectors, "get", None)
    if callable(device_to_host):
        return np.ascontiguousarray(device_to_host(), dtype=np.float32)
    return np.ascontiguousarray(np.asarray(vectors), dtype=np.float32)


def cuvs_payload_rows(
    centers: Sequence[tuple[int, int, float, float]],
    *,
    metadata_path: Path,
    sensing_time: str,
    page_start: int,
    chip_size: int,
    chip_stride: int | None = None,
    product: SafeProduct | None = None,
) -> list[dict[str, Any]]:
    """Build the filterable payload stored beside each Clay embedding."""
    product = product or SafeProduct.from_dir(metadata_path)
    rows: list[dict[str, Any]] = []
    for offset, (row, col, lat, lon) in enumerate(centers):
        content = {
            "type": "sentinel-2-chip",
            "chip_id": f"{product.discriminator}:r{row}_c{col}_s{chip_size}",
            "product_uri": product.product_uri,
            "tile_id": product.tile_id,
            "page_number": page_start + offset,
            "center_lat": lat,
            "center_lon": lon,
            "chip_row": row,
            "chip_col": col,
            "chip_size": chip_size,
            "gsd": 10.0,
            "view": "10m",
            "sensing_time": sensing_time,
        }
        if chip_stride is not None:
            content.update(chip_stride=chip_stride, chip_overlap=chip_size - chip_stride)
        if metadata_path.name == "MTD_MSIL2A.xml":
            from cugeo.pipeline.sentinel_l2a import CLAY_BANDS

            content.update(
                sensor="sentinel-2-l2a",
                bands=list(CLAY_BANDS),
                preprocessing="clay-v1.5-cog-dn-native-grid-bilinear-v1",
                wavelengths_unit="micrometres",
            )
        rows.append(
            {
                "chip_id": content["chip_id"],
                "text": "",
                "source_id": str(metadata_path),
                "source_name": metadata_path.name,
                "content_type": "sentinel-2-chip",
                "page_number": page_start + offset,
                "metadata_json": json.dumps(content),
                "center_lat": lat,
                "center_lon": lon,
                "chip_row": row,
                "chip_col": col,
                "chip_size": chip_size,
                "gsd": 10.0,
                "view": "10m",
                "sensing_time": sensing_time,
            }
        )
    return rows


def file_paths_from_batch(data: Any) -> list[str]:
    """Flatten one actor batch into the metadata files that actor should open.

    The ingestor puts each actor's assignment in a ``files`` cell. A ``path``
    column is accepted so a single-file frame can still drive the stage.
    """
    if not isinstance(data, pd.DataFrame) or data.empty:
        return []
    if "files" in data.columns:
        paths: list[str] = []
        for assignment in data["files"].tolist():
            paths.extend(_coerce_file_paths(assignment))
        return paths
    if "path" in data.columns:
        return [str(path) for path in data["path"].tolist()]
    return []


def _coerce_file_paths(value: object) -> list[str]:
    if value is None or isinstance(value, (str, Path)):
        return [] if value is None else [str(value)]
    if isinstance(value, Iterable):
        return [str(item) for item in value]
    return [str(value)]


def chip_origins(height: int, width: int, size: int, stride: int | None = None) -> list[tuple[int, int]]:
    """Return top-left corners of fully contained ``size`` windows.

    Partial edge windows are dropped so every chip is square and the same size
    Clay will consume.
    """
    if size < 1:
        raise ValueError(f"chip size must be positive; got {size}.")
    stride = size if stride is None else stride
    if not 1 <= stride <= size:
        raise ValueError("chip stride must be between 1 and chip size")
    return [(row, col) for row in range(0, height - size + 1, stride) for col in range(0, width - size + 1, stride)]


def _metadata_under(root: Path) -> list[Path]:
    found: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(name for name in dirnames if name not in _SKIP_WALK_DIRS)
        for name in filenames:
            candidate = Path(dirpath, name)
            if is_sentinel_metadata(candidate):
                found.append(candidate)
    return found

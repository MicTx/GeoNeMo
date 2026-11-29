# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""NIM image-ingestion graph and preview row utilities. Clay uses sentinel_pipeline."""

from __future__ import annotations

import base64
import logging
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from nemo_retriever.operators.abstract_operator import AbstractOperator
from PIL import Image

from cugeo.pipeline.chipper import Chip, ChipSpec, iter_chips
from cugeo.pipeline.ingest import (
    DEFAULT_TABLE_NAME,
    DEFAULT_VECTOR_DIM,
    default_db_uri,
    resolve_api_key,
    resolve_embedding_endpoint,
    resolve_embedding_model,
    tag_nim_embeddings,
)
from cugeo.pipeline.safe import SafeProduct
from cugeo.pipeline.vectorstore import DEFAULT_BACKEND

logger = logging.getLogger(__name__)

GRAPH_NAME = "sentinel2-chip-embed"
FUSED_STAGE_NAME = "GeoFusedActor"

#: Columns of the page-row schema shared with the stock PDF/image extractors.
PAGE_COLUMNS = (
    "path",
    "page_number",
    "source_id",
    "text",
    "page_image",
    "images",
    "tables",
    "charts",
    "infographics",
    "metadata",
)


class Sentinel2ChipOperator(AbstractOperator):
    """Expand SAFE product paths into one embeddable page row per chip.

    Input is a DataFrame with a ``path`` column pointing at SAFE product
    directories. Output matches the page-row schema that the rest of the
    NeMo Retriever graph expects, with chip geolocation carried in
    ``metadata["custom_content"]``.
    """

    #: Nested ``page_image`` / ``metadata`` dicts must stay pandas object
    #: columns. Arrow conversion in Ray Data would drop or split them.
    PRESERVE_PANDAS_OUTPUT = True

    def __init__(self, spec: ChipSpec | None = None) -> None:
        resolved = spec or ChipSpec()
        super().__init__(spec=resolved)
        self.spec = resolved

    def preprocess(self, data: Any, **kwargs: Any) -> Any:
        return data

    def process(self, data: Any, **kwargs: Any) -> Any:
        if not isinstance(data, pd.DataFrame) or data.empty:
            return pd.DataFrame(columns=list(PAGE_COLUMNS))

        rows: list[dict[str, Any]] = []
        for _, row in data.iterrows():
            product_path = row.get("path")
            if not product_path:
                continue
            from cugeo.pipeline.l1b import page_rows_for_l1b

            l1b_rows = page_rows_for_l1b(product_path, self.spec)
            if l1b_rows is not None:
                rows.extend(l1b_rows)
                continue
            product = SafeProduct.from_dir(str(product_path))
            rows.extend(self._rows_for_product(product))

        if not rows:
            return pd.DataFrame(columns=list(PAGE_COLUMNS))
        return pd.DataFrame(rows)

    def postprocess(self, data: Any, **kwargs: Any) -> Any:
        return data

    def _rows_for_product(self, product: SafeProduct) -> list[dict[str, Any]]:
        return [
            page_row_from_chip(product, chip, array, page_number=index)
            for index, (chip, array) in enumerate(iter_chips(product, self.spec), start=1)
        ]


class RequireEmbeddingsOperator(AbstractOperator):
    """Stop before the VDB sink unless every input row has a usable embedding."""

    #: See every embedded row before failing, not one Ray block at a time.
    REQUIRES_GLOBAL_BATCH = True
    PRESERVE_PANDAS_OUTPUT = True

    def preprocess(self, data: Any, **kwargs: Any) -> Any:
        return data

    def process(self, data: Any, **kwargs: Any) -> Any:
        count = count_embedded_rows(data)
        rows = len(data) if isinstance(data, pd.DataFrame) else None
        if not count or (rows is not None and count != rows):
            rows = rows if rows is not None else "all"
            raise RuntimeError(
                f"Embedding produced {count} usable vectors for {rows} SAFE chip rows; "
                "the vector store was not modified."
            )
        return data

    def postprocess(self, data: Any, **kwargs: Any) -> Any:
        return data


def _png_b64(array) -> str:
    buffer = BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def page_row_from_chip(
    product: SafeProduct,
    chip: Chip,
    array,
    *,
    page_number: int,
    extra_content: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build one embeddable page row for a georeferenced chip."""
    content = {"type": "image", **chip.as_record()}
    if extra_content:
        content.update(extra_content)
    return {
        "path": f"{product.root}#{chip.chip_id}",
        "page_number": page_number,
        "source_id": chip.chip_id,
        # Satellite chips carry no glyphs; the image is the content.
        "text": "",
        "page_image": {
            "image_b64": _png_b64(array),
            "encoding": "png",
            "orig_shape_hw": (array.shape[0], array.shape[1]),
        },
        "images": [],
        "tables": [],
        "charts": [],
        "infographics": [],
        "metadata": {
            "has_text": False,
            "needs_ocr_for_text": False,
            "source_path": str(product.root),
            "error": None,
            # content_metadata is the channel that survives into the
            # vector DB and comes back out as a hit's `metadata`;
            # custom_content alone would be dropped on the way in.
            "content_metadata": content,
            "custom_content": chip.as_record(),
        },
    }


@dataclass(frozen=True)
class GeoPipelineConfig:
    chip: ChipSpec
    raster_backend: str | None = None
    db_uri: str | None = None
    table_name: str = DEFAULT_TABLE_NAME
    overwrite: bool = True
    api_key: str | None = None
    embedding_endpoint: str | None = None
    embed_model: str | None = None
    embed_backend: str | None = "nim"
    backend: str = DEFAULT_BACKEND
    vector_dim: int | None = None

    @property
    def resolved_db_uri(self) -> str:
        return self.db_uri or default_db_uri(self.backend)

    @property
    def resolved_embed_backend(self) -> str:
        backend = self.embed_backend or "nim"
        if backend != "nim":
            raise ValueError("RGB Clay ingestion was removed. Use SentinelIngestor or cugeo-pipeline pipeline for L2A.")
        return backend

    @property
    def resolved_raster_backend(self) -> str:
        from cugeo.pipeline.rasterize import resolve_raster_backend

        return resolve_raster_backend(self.raster_backend)

    @property
    def resolved_vector_dim(self) -> int:
        if self.vector_dim is not None:
            return self.vector_dim
        return DEFAULT_VECTOR_DIM


class GeoFusedActor(AbstractOperator):
    """Decode chips and send them to the separate hosted NIM workflow."""

    PRESERVE_PANDAS_OUTPUT = True

    def __init__(self, config: GeoPipelineConfig) -> None:
        super().__init__(config=config)
        self.config = config
        _ = config.resolved_embed_backend
        self._store = None

    def preprocess(self, data: Any, **kwargs: Any) -> Any:
        return data

    def process(self, data: Any, **kwargs: Any) -> Any:
        if not isinstance(data, pd.DataFrame) or data.empty or "path" not in data.columns:
            return pd.DataFrame(columns=["path", "source_id", "metadata"])
        return self._process_nim(data)

    def postprocess(self, data: Any, **kwargs: Any) -> Any:
        return data

    def _process_nim(self, data: pd.DataFrame) -> pd.DataFrame:
        """Run hosted embedding in this actor, then drop pixel payloads."""
        from nemo_retriever.common.modality.content_transforms import collapse_content_to_page_rows
        from nemo_retriever.common.params.models import EmbedParams
        from nemo_retriever.operators.embed.operators import _BatchEmbedActor

        from cugeo.pipeline.rasterize import Sentinel2RasterOperator

        spec = self.config.chip
        frame = Sentinel2RasterOperator(spec, backend=self.config.resolved_raster_backend).run(data)
        # NeMo's image embedder consumes the PNG through its collapsed image column.
        frame = collapse_content_to_page_rows(frame, modality="image", content_columns=())
        model = resolve_embedding_model(self.config.embed_model)
        embedded = _BatchEmbedActor(
            params=EmbedParams(
                embed_modality="image",
                embed_granularity="page",
                api_key=resolve_api_key(self.config.api_key),
                embedding_endpoint=resolve_embedding_endpoint(self.config.embedding_endpoint),
                model_name=model,
                embed_model_name=model,
            )
        ).run(frame)
        embedded_count = count_embedded_rows(embedded, vector_dim=self.config.resolved_vector_dim)
        if not embedded_count or embedded_count != len(frame):
            raise RuntimeError(
                f"Embedding produced {embedded_count} usable vectors for {len(frame)} SAFE chip rows; "
                "the vector store was not modified."
            )
        embedded = tag_nim_embeddings(
            embedded, model=model, endpoint=resolve_embedding_endpoint(self.config.embedding_endpoint),
            vector_dim=self.config.resolved_vector_dim,
            preprocessing=nim_tci_preprocessing(spec),
        )
        self._upload_embeddings(embedded)
        if "page_image" in embedded.columns:
            embedded = embedded.drop(columns=["page_image"])
        return embedded

    def _upload_embeddings(self, embedded: pd.DataFrame) -> None:
        """Write a batch, completing the run's initial overwrite before any actor appends."""
        import fcntl

        from nemo_retriever.operators.vdb import IngestVdbOperator

        from cugeo.pipeline.vectorstore import build_vdb, vdb_kwargs_for

        if self._store is not None:
            IngestVdbOperator(vdb=self._store).run(embedded)
            return

        def write_first_batch(*, overwrite: bool) -> None:
            store = build_vdb(
                self.config.backend,
                **vdb_kwargs_for(
                    self.config.backend,
                    uri=self.config.resolved_db_uri,
                    table_name=self.config.table_name,
                    vector_dim=self.config.resolved_vector_dim,
                    overwrite=overwrite,
                ),
            )
            IngestVdbOperator(vdb=store).run(embedded)
            if self.config.backend == "lancedb":
                store.overwrite = False
            self._store = store

        if not self.config.overwrite:
            write_first_batch(overwrite=False)
            return
        root = Path(self.config.resolved_db_uri).expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True)
        marker = root / f".{self.config.table_name}.overwrite.lock"
        with marker.open("a+") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                handle.seek(0)
                already = handle.read().strip() == "done"
                write_first_batch(overwrite=not already)
                if not already:
                    handle.seek(0)
                    handle.truncate()
                    handle.write("done")
                    handle.flush()
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def nim_tci_preprocessing(spec: ChipSpec) -> dict:
    """Describe the RGB pixels sent to the NIM from a TCI chip."""
    return {
        "source": "sentinel-tci", "encoding": "rgb-png", "size": spec.size,
        "stretch": spec.stretch,
        "stretch_percentiles": list(spec.stretch_percentiles) if spec.stretch else None,
    }


def build_geo_graph(config: GeoPipelineConfig):
    """Assemble the single-actor Sentinel-2 ingestion graph."""
    from nemo_retriever.graph import Graph

    return Graph() >> GeoFusedActor(config)


def count_embedded_rows(rows: Any, *, vector_dim: int | None = None) -> int | None:
    """Count rows carrying a usable embedding, or ``None`` if the shape is unfamiliar.

    The graph reports the rows it processed, not the rows the vector store kept,
    so a total embedding failure otherwise looks identical to a clean run.
    """

    def has_embedding(row: Any) -> bool:
        if isinstance(row, dict):
            if row.get("error"):
                return False
            for key in ("embedding", "vector"):
                value = row.get(key)
                if isinstance(value, (list, tuple, np.ndarray)):
                    try:
                        with np.errstate(over="ignore", invalid="ignore"):
                            vector = np.asarray(value, dtype=np.float32)
                        if (
                            vector.ndim == 1 and vector.size > 0
                            and (vector_dim is None or vector.size == vector_dim)
                            and np.isfinite(vector).all()
                        ):
                            return True
                    except (TypeError, ValueError):
                        continue
            metadata = row.get("metadata")
            if isinstance(metadata, dict):
                return has_embedding(metadata)
        return False

    if isinstance(rows, pd.DataFrame):
        if rows.empty:
            return 0
        candidates = [column for column in ("metadata", "embedding", "vector") if column in rows.columns]
        if not candidates:
            return None
        return sum(
            1 for _, row in rows.iterrows() if any(has_embedding({column: row[column]}) for column in candidates)
        )
    if isinstance(rows, list):
        flat = [item for entry in rows for item in (entry if isinstance(entry, list) else [entry])]
        if not flat:
            return 0
        if not all(isinstance(item, dict) for item in flat):
            return None
        return sum(1 for item in flat if has_embedding(item))
    return None


def register(registry=None) -> None:
    """Register the graph blueprint so it can be built by name."""
    from nemo_retriever.graph.graph_pipeline_registry import default_registry

    target = registry or default_registry
    target.register_graph(
        GRAPH_NAME,
        lambda: build_geo_graph(GeoPipelineConfig(chip=ChipSpec())),
        description="Sentinel-2 SAFE -> cugeo-raster windows -> georeferenced chips -> NIM embeddings -> cuVS",
        version="0.1.0",
        tags=["geospatial", "sentinel-2", "image"],
    )

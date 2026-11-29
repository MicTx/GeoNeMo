# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""End-of-run totals for SAFE ingestion: files, embeddings, and store rows."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cugeo.pipeline.l1b import is_l1b_granule_dir
from cugeo.pipeline.pipeline import count_embedded_rows
from cugeo.pipeline.safe import SafeProduct


@dataclass
class IngestReport:
    """Totals printed once at the end of ``nim-pipeline`` / ``GeoIngestor.ingest``."""

    products: list[str] = field(default_factory=list)
    source_files: int = 0
    source_bytes: int = 0
    tci_files: int = 0
    tci_bytes: int = 0
    chips: int | None = None
    embeddings: int | None = None
    embedding_dim: int | None = None
    backend: str = ""
    db_uri: str = ""
    table_name: str = ""
    rows_written: int | None = None
    rows_in_store: int | None = None
    store_bytes: int | None = None

    def format(self) -> str:
        """Return a fixed-width summary for stdout."""
        lines = [
            "============================================================",
            "Ingest summary",
            "============================================================",
            _row("Products", str(len(self.products))),
            _row("Source files", f"{self.source_files}  ({_format_bytes(self.source_bytes)})"),
            _row("TCI files", f"{self.tci_files}  ({_format_bytes(self.tci_bytes)})"),
            _row("Chips produced", _count(self.chips)),
            _row("Embeddings", _embeddings_cell(self.embeddings, self.embedding_dim)),
            _row("Vector store", f"{self.backend}  {self.db_uri}::{self.table_name}"),
            _row("Rows written", _count(self.rows_written)),
            _row("Rows in store", _count(self.rows_in_store)),
            _row("Store size", _format_bytes(self.store_bytes) if self.store_bytes is not None else "n/a"),
        ]
        lines.append("============================================================")
        return "\n".join(lines)


def collect_source_stats(product_paths: Sequence[str | Path]) -> tuple[list[str], int, int, int, int]:
    """Count SAFE imagery, L1B directory files, or archive bytes; TCI is separate."""
    products: list[str] = []
    source_files = 0
    source_bytes = 0
    tci_files = 0
    tci_bytes = 0
    for value in product_paths:
        path = Path(value).expanduser()
        if path.is_file() and path.name.endswith(".tar"):
            products.append(str(path.resolve()))
            source_files += 1
            source_bytes += path.stat().st_size
            continue
        if is_l1b_granule_dir(path):
            products.append(str(path.resolve()))
            files = [child for child in path.rglob("*") if child.is_file()]
            source_files += len(files)
            source_bytes += sum(child.stat().st_size for child in files)
            continue
        try:
            product = SafeProduct.from_dir(value)
        except Exception:
            products.append(str(Path(value).expanduser().resolve()))
            continue
        products.append(str(product.root))
        tci_path = product.tci_path
        image_files = {*product.image_files.values(), tci_path}
        for path in image_files:
            if not path.is_file():
                continue
            size = path.stat().st_size
            source_files += 1
            source_bytes += size
            if path == tci_path:
                tci_files += 1
                tci_bytes += size
    return products, source_files, source_bytes, tci_files, tci_bytes


def embedding_dim(rows: Any) -> int | None:
    """Return the width of the first usable embedding, if any."""
    for vector in _iter_embeddings(rows):
        return len(vector)
    return None


def summarize_result(rows: Any) -> tuple[int | None, int | None, int | None]:
    """Return ``(chip rows, embedding count, embedding dim)`` from graph output."""
    chips = len(rows) if hasattr(rows, "__len__") else None
    return chips, count_embedded_rows(rows), embedding_dim(rows)


def _iter_embeddings(rows: Any):
    def take(value: Any) -> list[Any] | None:
        if isinstance(value, dict):
            for key in ("embedding", "vector"):
                item = value.get(key)
                if isinstance(item, (list, tuple)) and item:
                    return list(item)
            metadata = value.get("metadata")
            if isinstance(metadata, dict):
                return take(metadata)
        return None

    if hasattr(rows, "iterrows"):
        for _, row in rows.iterrows():
            found = take(row.to_dict())
            if found is not None:
                yield found
    elif isinstance(rows, list):
        for item in rows:
            found = take(item)
            if found is not None:
                yield found


def _format_bytes(size: int) -> str:
    if size < 1024:
        return f"{size} B"
    value = float(size)
    for unit in ("KiB", "MiB", "GiB", "TiB"):
        value /= 1024.0
        if value < 1024.0 or unit == "TiB":
            return f"{value:.2f} {unit}"
    return f"{size} B"


def _count(value: int | None) -> str:
    return "n/a" if value is None else str(value)


def _embeddings_cell(count: int | None, dim: int | None) -> str:
    if count is None:
        return "n/a"
    if dim:
        return f"{count}  (dim {dim})"
    return str(count)


def _row(label: str, value: str) -> str:
    return f"{label:<22} {value}"


__all__ = [
    "IngestReport",
    "collect_source_stats",
    "summarize_result",
]

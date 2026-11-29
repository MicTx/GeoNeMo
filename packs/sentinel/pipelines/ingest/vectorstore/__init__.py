# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pluggable vector-store backends.

``cuvs`` is the default: GPU ANN on CUDA 13 (CAGRA, or brute force below
50k rows). ``lancedb`` remains the CPU fallback. See
:mod:`cugeo.pipeline.vectorstore.cuvs_store`.

Both are exposed to NeMo Retriever the same way: as a ``VDB`` instance passed
via ``vdb=`` to ``IngestVdbOperator`` / ``RetrieveVdbOperator``, which avoids
touching the upstream backend factory.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Any

BACKENDS = ("cuvs", "lancedb")

DEFAULT_BACKEND = "cuvs"


class ConcurrentIngestionError(RuntimeError):
    """A table has an incompatible active ingestion run."""


@contextmanager
def ingestion_run(uri: str, table_name: str, *, overwrite: bool):
    """Hold a host-local table lease through ingestion completion.

    Append runs share the lease; overwrite excludes every high-level ingestion
    run. Lock files retain their inode across runs. Low-level VDB writes retain
    their separate per-publication locking contract.
    """
    import fcntl

    root = Path(uri).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / f".{table_name}.ingest.lock").open("a+") as handle:
        mode = fcntl.LOCK_EX if overwrite else fcntl.LOCK_SH
        try:
            fcntl.flock(handle.fileno(), mode | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ConcurrentIngestionError(
                f"Table {root / table_name} has an incompatible active ingestion run"
            ) from exc
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def build_vdb(backend: str = DEFAULT_BACKEND, **kwargs: Any):
    """Construct a ``VDB`` instance for *backend*."""
    if backend == "lancedb":
        from nemo_retriever.common.vdb.lancedb import LanceDB

        return LanceDB(**kwargs)
    if backend == "cuvs":
        from cugeo.pipeline.vectorstore.cuvs_store import CuvsVDB

        return CuvsVDB(**kwargs)
    raise ValueError(f"Unknown backend {backend!r}; expected one of {', '.join(BACKENDS)}")


def vdb_kwargs_for(backend: str, *, uri: str, table_name: str, vector_dim: int, **extra: Any) -> dict[str, Any]:
    """Normalize store location kwargs across backends.

    The two backends happen to agree on these three names today; this keeps the
    call sites from assuming that stays true.
    """
    kwargs: dict[str, Any] = {"uri": uri, "table_name": table_name, "vector_dim": vector_dim}
    kwargs.update(extra)
    return kwargs


def count_store(backend: str, uri: str, table_name: str) -> tuple[int | None, int | None]:
    """Return table rows and local on-disk bytes, including retained versions.

    Missing local tables return zeros; unavailable statistics return None.
    """
    if backend == "cuvs":
        root = Path(uri).expanduser().resolve() / table_name
        if not root.is_dir():
            return 0, 0
        manifest_path = root / "manifest.json"
        rows = 0
        if manifest_path.is_file():
            import json

            rows = int(json.loads(manifest_path.read_text(encoding="utf-8")).get("rows") or 0)
        return rows, _directory_size(root)
    if backend == "lancedb":
        root = Path(uri).expanduser().resolve()
        if not root.exists():
            return 0, 0
        try:
            import lancedb

            db = lancedb.connect(str(root))
            if table_name not in db.table_names():
                return 0, 0
            table = db.open_table(table_name)
            rows = int(table.count_rows())
            table_root = Path(table.uri.removeprefix("file://"))
            return rows, _directory_size(table_root) if table_root.is_dir() else None
        except Exception:
            return None, None
    return None, None


def _directory_size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    total = 0
    for child in path.rglob("*"):
        if child.is_file():
            total += child.stat().st_size
    return total


__all__ = ["BACKENDS", "DEFAULT_BACKEND", "build_vdb", "count_store", "vdb_kwargs_for"]

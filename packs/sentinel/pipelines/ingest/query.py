# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stored-chip vector retrieval with geospatial hit metadata."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from cugeo.pipeline.clay_embed import CLAY_VECTOR_DIM
from cugeo.pipeline.ingest import DEFAULT_TABLE_NAME, default_db_uri
from cugeo.pipeline.vectorstore import DEFAULT_BACKEND, build_vdb, vdb_kwargs_for


class QueryError(ValueError):
    """Raised when a stored chip cannot be resolved for retrieval."""


@dataclass(frozen=True)
class GeoHit:
    """A retrieved chip with its location resolved back to the ground."""

    rank: int
    score: float
    chip_id: str
    chip_file: str
    center_lon: float
    center_lat: float
    sensing_date: str
    mgrs_tile: str
    bbox_wkt: str
    source_id: str = ""
    source_name: str = ""
    chip_row: int | None = None
    chip_col: int | None = None
    chip_size: int | None = None
    gsd: float | None = None
    view: str = ""
    sensing_time: str = ""

    @property
    def map_url(self) -> str:
        if not self.center_lat and not self.center_lon:
            return ""
        return f"https://www.openstreetmap.org/#map=13/{self.center_lat:.5f}/{self.center_lon:.5f}"

    def __str__(self) -> str:
        return (
            f"{self.rank:>2}. {self.chip_id}  score={self.score:.4f}  "
            f"({self.center_lat:.4f}, {self.center_lon:.4f})  {self.map_url}"
        )


def search(
    *,
    chip_id: str,
    top_k: int = 5,
    db_uri: str | None = None,
    table_name: str = DEFAULT_TABLE_NAME,
    backend: str = DEFAULT_BACKEND,
    vector_dim: int = CLAY_VECTOR_DIM,
    where: str | None = None,
) -> list[GeoHit]:
    """Return up to *top_k* chips ranked by similarity to a unique stored chip.

    The cuVS store must match *vector_dim* (1024 for Clay). ``where`` filters
    candidates using pandas query syntax; it does not restrict chip lookup.
    Missing or duplicate chip IDs raise :class:`QueryError`.
    """
    from cugeo.pipeline.session_log import attach_session_log

    attach_session_log()
    if backend != "cuvs":
        raise QueryError("Stored-chip queries require a cuVS store")
    if not chip_id:
        raise QueryError("A stored chip_id is required")
    store_kwargs = vdb_kwargs_for(
        backend,
        uri=str(db_uri or default_db_uri(backend)),
        table_name=table_name,
        vector_dim=vector_dim,
    )
    vdb = build_vdb(backend, **store_kwargs)
    retrieve_kwargs: dict[str, Any] = {"top_k": top_k}
    if where:
        retrieve_kwargs["where"] = where
    from cugeo.pipeline.vectorstore.cuvs_store import StoredChipError

    try:
        hits = vdb.retrieval_for_chip(chip_id, **retrieve_kwargs)
    except StoredChipError as exc:
        raise QueryError(str(exc)) from exc
    return [_to_geo_hit(rank, hit) for rank, hit in enumerate(hits, start=1)]


def _hit_score(hit: Any) -> float:
    """Prefer a native similarity score; otherwise convert LanceDB L2 ``_distance``.

    For L2-normalized embeddings, ``cosine = 1 - d/2``.
    """
    score = _attr(hit, "score")
    if score is None:
        score = _attr(hit, "_score")
    if score is not None:
        return float(score)
    distance = _attr(hit, "_distance")
    if distance is not None:
        return 1.0 - float(distance) / 2.0
    return 0.0


def _to_geo_hit(rank: int, hit: Any) -> GeoHit:
    metadata = _content_metadata(hit)
    source = _attr(hit, "source")
    source = source if isinstance(source, dict) else {}
    sensing_time = str(metadata.get("sensing_time") or metadata.get("sensing_date") or "")
    return GeoHit(
        rank=rank,
        score=_hit_score(hit),
        chip_id=str(metadata.get("chip_id") or ""),
        chip_file=str(metadata.get("chip_file") or metadata.get("chip_id") or ""),
        center_lon=_float(metadata.get("center_lon")),
        center_lat=_float(metadata.get("center_lat")),
        sensing_date=str(metadata.get("sensing_date") or sensing_time),
        mgrs_tile=str(metadata.get("mgrs_tile", "")),
        bbox_wkt=str(metadata.get("bbox_wkt", "")),
        source_id=str(source.get("source_id") or _attr(hit, "source_id") or ""),
        source_name=str(source.get("source_name") or metadata.get("source_name") or ""),
        chip_row=_int_or_none(metadata.get("chip_row")),
        chip_col=_int_or_none(metadata.get("chip_col")),
        chip_size=_int_or_none(metadata.get("chip_size")),
        gsd=_float_or_none(metadata.get("gsd")),
        view=str(metadata.get("view") or ""),
        sensing_time=sensing_time,
    )


def _attr(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _content_metadata(hit: Any) -> dict[str, Any]:
    """Dig the sidecar geo fields out of a retrieval hit.

    Hit shapes vary by retrieval mode, so both the flattened and the nested
    ``metadata.content_metadata`` layouts are checked.
    """
    markers = {
        "chip_id",
        "chip_file",
        "center_lat",
        "center_lon",
        "chip_row",
        "chip_col",
        "bbox_wkt",
    }
    for candidate in (_attr(hit, "content_metadata"), _attr(hit, "metadata"), hit):
        if isinstance(candidate, dict):
            if markers.intersection(candidate):
                return candidate
            nested = candidate.get("content_metadata")
            if isinstance(nested, dict) and markers.intersection(nested):
                return nested
            encoded = candidate.get("metadata_json")
            if isinstance(encoded, str):
                try:
                    parsed = json.loads(encoded)
                except json.JSONDecodeError:
                    parsed = {}
                if isinstance(parsed, dict) and markers.intersection(parsed):
                    return parsed
    return {}


def _float(value: Any) -> float:
    return _float_or_none(value) or 0.0


def _float_or_none(value: Any) -> float | None:
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _int_or_none(value: Any) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None

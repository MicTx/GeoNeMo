# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Projection adapters from canonical artifacts to query models."""

from __future__ import annotations

import json
import re
from datetime import datetime
from typing import Any

from .artifacts import KnowledgeArtifact
from .catalog import PostgresArtifactCatalog


class ReviewStateProjector:
    name = "review-state"
    version = "1"

    def __init__(self, catalog: PostgresArtifactCatalog) -> None:
        self.catalog = catalog

    def project(self, artifact: KnowledgeArtifact) -> None:
        if artifact.metadata.get("document_type") != "review":
            return
        review = (artifact.metadata.get("extensions") or {}).get("gkb.review/v1")
        if not isinstance(review, dict):
            raise ValueError("review artifact is missing extensions.gkb.review/v1")
        self.catalog.apply_review(
            str(review.get("target_artifact_id") or ""),
            str(review.get("state") or ""),
            review_artifact_id=artifact.artifact_id,
            reviewer=str(review.get("reviewer") or artifact.metadata["source"]["name"]),
            created_at=datetime.fromisoformat(
                str(artifact.metadata["created_at"]).replace("Z", "+00:00")
            ),
        )




class ArtifactSearchProjector:
    """Project only the stable cross-skill search spine from canonical Markdown."""

    name = "artifact-search"
    version = "1"

    def __init__(self, catalog: PostgresArtifactCatalog) -> None:
        self.catalog = catalog

    def _diagnostic(self, conn: Any, artifact_id: str, code: str, message: str) -> None:
        conn.execute(
            """
            INSERT INTO gkb_artifact_diagnostics (
                artifact_id, projection, code, message
            ) VALUES (%s, %s, %s, %s)
            ON CONFLICT DO NOTHING
            """,
            (artifact_id, self.name, code, message[:2000]),
        )

    def project(self, artifact: KnowledgeArtifact) -> None:
        self.catalog.verify_schema()
        browse_ready = getattr(self.catalog, "browse_schema_ready", lambda: False)()
        metadata = artifact.metadata
        valid_time = metadata.get("valid_time") or {}
        source = metadata["source"]
        geometry = metadata.get("geometry")
        from psycopg.types.json import Jsonb

        geometry_sql = "NULL"
        geometry_params: list[Any] = []
        srid = 4326
        if geometry:
            crs = str(geometry.get("crs") or "EPSG:4326")
            match = re.fullmatch(r"EPSG:(\d+)", crs, flags=re.IGNORECASE)
            if match:
                srid = int(match.group(1))
                clean_geometry = {key: value for key, value in geometry.items() if key != "crs"}
                geometry_sql = "ST_Transform(ST_SetSRID(ST_GeomFromGeoJSON(%s), %s), 4326)"
                geometry_params = [json.dumps(clean_geometry), srid]

        with self.catalog._connect() as conn:
            conn.execute(
                f"""
                INSERT INTO gkb_artifact_search (
                    artifact_id, content_hash, schema_version, project_id, visibility,
                    document_type, review_state, kind, title, summary, source, confidence,
                    created_at, committed_at, valid_from, valid_to, geometry,
                    original_geometry, canonical_markdown, metadata, parser_version, indexed_at
                )
                SELECT %s, %s, %s, %s, %s, %s, a.review_state, %s, %s, %s, %s, %s,
                       %s, a.committed_at, %s, %s, {geometry_sql}, %s, %s, %s, %s, now()
                FROM gkb_artifacts a WHERE a.artifact_id = %s
                ON CONFLICT (artifact_id) DO UPDATE SET
                    content_hash = EXCLUDED.content_hash,
                    schema_version = EXCLUDED.schema_version,
                    project_id = EXCLUDED.project_id,
                    visibility = EXCLUDED.visibility,
                    document_type = EXCLUDED.document_type,
                    review_state = EXCLUDED.review_state,
                    kind = EXCLUDED.kind,
                    title = EXCLUDED.title,
                    summary = EXCLUDED.summary,
                    source = EXCLUDED.source,
                    confidence = EXCLUDED.confidence,
                    created_at = EXCLUDED.created_at,
                    committed_at = EXCLUDED.committed_at,
                    valid_from = EXCLUDED.valid_from,
                    valid_to = EXCLUDED.valid_to,
                    geometry = EXCLUDED.geometry,
                    original_geometry = EXCLUDED.original_geometry,
                    canonical_markdown = EXCLUDED.canonical_markdown,
                    metadata = EXCLUDED.metadata,
                    parser_version = EXCLUDED.parser_version,
                    indexed_at = now()
                """,
                (
                    artifact.artifact_id,
                    artifact.content_hash,
                    artifact.schema_version,
                    metadata["project_id"],
                    metadata["visibility"],
                    metadata["document_type"],
                    metadata["kind"],
                    metadata["title"],
                    metadata["summary"],
                    Jsonb(source),
                    float(metadata["confidence"]),
                    metadata["created_at"],
                    valid_time.get("from"),
                    valid_time.get("to"),
                    *geometry_params,
                    Jsonb(geometry) if geometry else None,
                    artifact.markdown,
                    Jsonb(metadata),
                    self.version,
                    artifact.artifact_id,
                ),
            )
            conn.execute(
                "DELETE FROM gkb_artifact_relations WHERE artifact_id = %s",
                (artifact.artifact_id,),
            )
            relations = [
                (str(target), "derived_from", 1.0) for target in metadata.get("derived_from") or []
            ]
            relations += [
                (str(target), "supersedes", 1.0) for target in metadata.get("supersedes") or []
            ]
            relations += [
                (
                    str(item["target"]),
                    str(item.get("type") or "assoc"),
                    float(item.get("confidence", 1.0)),
                )
                for item in metadata.get("relations") or []
            ]
            for target, relation_type, confidence in relations:
                conn.execute(
                    """
                    INSERT INTO gkb_artifact_relations (
                        artifact_id, target_artifact_id, relation_type, confidence,
                        content_hash
                    ) VALUES (%s, %s, %s, %s, %s)
                    ON CONFLICT (artifact_id, target_artifact_id, relation_type)
                    DO UPDATE SET confidence = EXCLUDED.confidence,
                                  content_hash = EXCLUDED.content_hash
                    """,
                    (
                        artifact.artifact_id,
                        target,
                        relation_type,
                        confidence,
                        artifact.content_hash,
                    ),
                )
                exists = conn.execute(
                    "SELECT 1 FROM gkb_artifacts WHERE artifact_id = %s",
                    (target,),
                ).fetchone()
                if not exists:
                    self._diagnostic(
                        conn,
                        artifact.artifact_id,
                        "missing_relation_target",
                        f"{relation_type} target does not exist: {target}",
                    )
            cycle = conn.execute(
                """
                WITH RECURSIVE walk(target) AS (
                    SELECT target_artifact_id
                    FROM gkb_artifact_relations
                    WHERE artifact_id = %s
                      AND relation_type IN ('derived_from', 'supersedes')
                    UNION
                    SELECT r.target_artifact_id
                    FROM gkb_artifact_relations r
                    JOIN walk w ON r.artifact_id = w.target
                    WHERE r.relation_type IN ('derived_from', 'supersedes')
                )
                SELECT 1 FROM walk WHERE target = %s LIMIT 1
                """,
                (artifact.artifact_id, artifact.artifact_id),
            ).fetchone()
            if cycle:
                self._diagnostic(
                    conn,
                    artifact.artifact_id,
                    "relation_cycle",
                    "derived_from or supersedes relation forms a cycle",
                )
            if geometry and not geometry_params:
                self._diagnostic(
                    conn,
                    artifact.artifact_id,
                    "unsupported_crs",
                    f"geometry CRS cannot be normalized: {geometry.get('crs')}",
                )
            if browse_ready:
                from .browse import compact_row

                indexed = conn.execute(
                    """
                    UPDATE gkb_artifact_search s
                    SET browse_summary = %s || jsonb_build_object('committed_at', a.committed_at),
                        browse_sequence = coalesce(a.commit_sequence, 0)
                    FROM gkb_artifacts a WHERE s.artifact_id = %s
                        AND a.artifact_id = s.artifact_id AND s.browse_summary IS NULL
                    RETURNING a.project_id
                """,
                    (Jsonb(compact_row(artifact).model_dump(mode="json")), artifact.artifact_id),
                ).fetchone()
                if indexed:
                    conn.execute(
                        "UPDATE gkb_projects SET indexed_count = indexed_count + 1 "
                        "WHERE project_id = %s",
                        (indexed[0],),
                    )
                conn.execute(
                    """
                    UPDATE gkb_artifact_outbox SET browse_ready = true
                    WHERE artifact_id = %s AND content_hash = %s AND NOT browse_ready
                """,
                    (artifact.artifact_id, artifact.content_hash),
                )
        self.catalog.refresh_review_state(artifact.artifact_id)




class CompositeProjector:
    name = "default"
    version = "1"

    def __init__(self, *projectors) -> None:
        self.projectors = projectors

    def project(self, artifact: KnowledgeArtifact) -> None:
        for projector in self.projectors:
            projector.project(artifact)

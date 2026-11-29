# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Canonical artifact query contract over rebuildable projections."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal, Protocol, runtime_checkable

import yaml

from geonemo.core.error_reporting import ErrorReporter, Severity

from .artifacts import KnowledgeArtifact
from .catalog import PostgresArtifactCatalog
from .repository import KnowledgeRepository, _safe_component


@dataclass(frozen=True)
class ArtifactQuery:
    text: str | None = None
    project_id: str | None = None
    bbox: tuple[float, float, float, float] | None = None
    when_from: datetime | None = None
    when_to: datetime | None = None
    created_from: datetime | None = None
    created_to: datetime | None = None
    sort: Literal[
        "auto",
        "project_created_desc",
        "relevance",
        "created_desc",
        "created_asc",
    ] = "auto"
    limit: int = 20
    ranking: Literal["lexical"] = "lexical"

    def __post_init__(self) -> None:
        """Normalize and validate all callers, including host-local workflows."""

        for name in ("when_from", "when_to", "created_from", "created_to"):
            value = getattr(self, name)
            if value is None:
                continue
            normalized = (
                value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)
            )
            object.__setattr__(self, name, normalized)
        if self.when_from and self.when_to and self.when_to < self.when_from:
            raise ValueError("when_to must not precede when_from")
        if self.created_from and self.created_to and self.created_to < self.created_from:
            raise ValueError("created_to must not precede created_from")
        if self.ranking != "lexical":
            raise ValueError("unsupported GKB ranking")
        if self.sort not in {
            "auto",
            "project_created_desc",
            "relevance",
            "created_desc",
            "created_asc",
        }:
            raise ValueError("unsupported GKB sort")
        if self.bbox is not None:
            west, south, east, north = self.bbox
            if not (-180 <= west <= 180 and -180 <= east <= 180):
                raise ValueError("bbox longitude must be between -180 and 180")
            if not (-90 <= south <= 90 and -90 <= north <= 90):
                raise ValueError("bbox latitude must be between -90 and 90")
            if east < west or north < south:
                raise ValueError("bbox maximums must not precede minimums")


@dataclass(frozen=True)
class KnowledgeHit:
    artifact_id: str
    markdown: str
    metadata: dict[str, Any]
    score: float
    access_path: str
    matched_sections: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    relations: list[dict[str, Any]] = field(default_factory=list)
    physical_locator: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "artifact_id": self.artifact_id,
            "markdown": self.markdown,
            "metadata": self.metadata,
            "score": self.score,
            "access_path": self.access_path,
            "matched_sections": list(self.matched_sections),
            "warnings": list(self.warnings),
            "relations": list(self.relations),
            "physical_locator": self.physical_locator,
        }


@runtime_checkable
class KnowledgeReader(Protocol):
    """Stable, storage-agnostic read interface for skills and agents."""

    def search(self, query: ArtifactQuery) -> list[KnowledgeHit]: ...

    def get(self, artifact_id: str) -> KnowledgeArtifact | None: ...


class CanonicalKnowledgeReader:
    """Projection-first reader that always resolves to canonical Markdown."""

    def __init__(
        self,
        repository: KnowledgeRepository,
        *,
        catalog: PostgresArtifactCatalog | None = None,
        error_reporter: ErrorReporter | None = None,
    ) -> None:
        self.repository = repository
        self.catalog = catalog
        self.error_reporter = error_reporter

    def _warn(self, exc: BaseException, operation: str) -> None:
        if self.error_reporter is not None:
            self.error_reporter.capture(
                exc,
                component="gkb",
                operation=operation,
                severity=Severity.WARNING,
            )

    def get(self, artifact_id: str) -> KnowledgeArtifact | None:
        return self.repository.get(artifact_id)

    def search(self, query: ArtifactQuery) -> list[KnowledgeHit]:
        if self.catalog is not None and self._projections_are_current():
            try:
                return PostgresArtifactQuery(
                    self.catalog,
                    self.repository,
                    error_reporter=self.error_reporter,
                ).search(query)
            except Exception as exc:  # noqa: BLE001 - filesystem fallback is contractual
                self._warn(exc, "query:postgres_fallback")
        hits = FilesystemArtifactQuery(self.repository).search(query)
        return hits

    def _projections_are_current(self) -> bool:
        root = getattr(self.repository, "root", None)
        if root is None or self.catalog is None:
            return False
        try:
            state_path = root / "GKB_STATE.yaml"
            state = (
                yaml.safe_load(state_path.read_text(encoding="utf-8"))
                if state_path.is_file()
                else {}
            ) or {}
            committed = int(state.get("latest_committed_sequence") or 0)
            projected = self.catalog.latest_completed_sequence()
            orphan_count = getattr(self.repository, "catalog_orphan_count", lambda: 0)()
            return (
                projected >= committed
                and not state.get("catalog_reconciliation_required")
                and orphan_count == 0
            )
        except Exception as exc:  # noqa: BLE001
            self._warn(exc, "query:projection_freshness")
            return False


class PostgresArtifactQuery:
    """Search stable common projections and resolve every hit to canonical bytes."""

    def __init__(
        self,
        catalog: PostgresArtifactCatalog,
        repository: KnowledgeRepository,
        *,
        error_reporter: ErrorReporter | None = None,
    ) -> None:
        self.catalog = catalog
        self.repository = repository
        self.error_reporter = error_reporter

    def search(self, query: ArtifactQuery) -> list[KnowledgeHit]:
        self.catalog.verify_schema()
        predicates: list[str] = []
        params: list[Any] = []
        score = "0.0"
        ranking_warnings: list[str] = []
        if query.text:
            predicates.append("search_tsv @@ websearch_to_tsquery('english', %s)")
            params.append(query.text)
            score = "ts_rank_cd(search_tsv, websearch_to_tsquery('english', %s))"
            score_params = [query.text]
        else:
            score_params = []
        if query.project_id:
            predicates.append("project_id = %s")
            params.append(query.project_id)
        if query.bbox:
            predicates.append("geometry && ST_MakeEnvelope(%s, %s, %s, %s, 4326)")
            params.extend(query.bbox)
        if query.when_from or query.when_to:
            predicates.append("tstzrange(valid_from, valid_to, '[]') && tstzrange(%s, %s, '[]')")
            params.extend((query.when_from, query.when_to))
        if query.created_from:
            predicates.append("created_at >= %s")
            params.append(query.created_from)
        if query.created_to:
            predicates.append("created_at <= %s")
            params.append(query.created_to)
        order_by = {
            "auto": (
                "CASE WHEN document_type = 'summary' THEN 0 ELSE 1 END, "
                "score DESC, created_at DESC, artifact_id"
            ),
            "relevance": "score DESC, created_at DESC, artifact_id",
            "project_created_desc": "project_id, created_at DESC, artifact_id",
            "created_desc": "created_at DESC, artifact_id",
            "created_asc": "created_at ASC, artifact_id",
        }[query.sort]
        where = " AND ".join(predicates) if predicates else "TRUE"
        with self.catalog._connect() as conn:
            conn.execute("SET LOCAL statement_timeout = '2000ms'")
            rows = conn.execute(
                f"""
                SELECT artifact_id, content_hash, metadata, {score} AS score
                FROM gkb_artifact_search
                WHERE {where}
                ORDER BY {order_by}
                LIMIT %s
                """,  # noqa: S608 - predicates are fixed fragments, values are parameters
                (*score_params, *params, query.limit),
            ).fetchall()
        ids = [str(row[0]) for row in rows]
        with self.catalog._connect() as conn:
            conn.execute("SET LOCAL statement_timeout = '2000ms'")
            relation_rows = (
                conn.execute(
                    """
                    SELECT artifact_id, target_artifact_id, relation_type, confidence
                    FROM gkb_artifact_relations
                    WHERE artifact_id = ANY(%s)
                       OR target_artifact_id = ANY(%s)
                    """,
                    (ids, ids),
                ).fetchall()
                if ids
                else []
            )
        relations: dict[str, list[dict[str, Any]]] = {}
        for source, target, relation_type, confidence in relation_rows:
            source = str(source)
            target = str(target)
            relation_type = str(relation_type)
            if source in ids:
                relations.setdefault(source, []).append(
                    {
                        "target": target,
                        "type": relation_type,
                        "confidence": float(confidence),
                    }
                )
            if target in ids and relation_type in {"supersedes", "derived_from"}:
                relations.setdefault(target, []).append(
                    {
                        "target": source,
                        "type": (
                            "superseded_by" if relation_type == "supersedes" else "derived_into"
                        ),
                        "confidence": float(confidence),
                    }
                )
        row_metadata = {str(row[0]): dict(row[2]) for row in rows}
        by_subject: dict[tuple[str, str], list[str]] = {}
        for artifact_id, metadata in row_metadata.items():
            subject = str(
                metadata.get("normalized_subject") or metadata.get("subject") or ""
            ).strip()
            if subject and metadata.get("document_type") == "finding":
                by_subject.setdefault(
                    (str(metadata.get("project_id") or ""), subject),
                    [],
                ).append(artifact_id)
        for artifact_ids in by_subject.values():
            for source in artifact_ids:
                superseded = {
                    str(item["target"])
                    for item in relations.get(source, [])
                    if item["type"] == "supersedes"
                }
                for target in artifact_ids:
                    if source == target:
                        continue
                    target_superseded = {
                        str(item["target"])
                        for item in relations.get(target, [])
                        if item["type"] == "supersedes"
                    }
                    if target not in superseded and source not in target_superseded:
                        relations.setdefault(source, []).append(
                            {
                                "target": target,
                                "type": "potential_competitor",
                                "confidence": 0.0,
                            }
                        )
        hits: list[KnowledgeHit] = []
        for artifact_id, expected_hash, _metadata, rank in rows:
            artifact = self.repository.get(str(artifact_id))
            if artifact is None:
                continue
            warnings: list[str] = []
            if artifact.content_hash != str(expected_hash):
                warnings.append("projection content hash is stale; canonical bytes returned")
            warnings.extend(ranking_warnings)
            hits.append(
                KnowledgeHit(
                    artifact_id=artifact.artifact_id,
                    markdown=artifact.markdown,
                    metadata=artifact.metadata,
                    score=float(rank or 0.0),
                    access_path="postgres_projection",
                    matched_sections=_matching_sections(
                        artifact.markdown,
                        query.text,
                    ),
                    warnings=warnings,
                    relations=relations.get(artifact.artifact_id, []),
                    physical_locator=_physical_locator(self.repository, artifact.artifact_id),
                )
            )
        return hits


class FilesystemArtifactQuery:
    """Reduced-ranking, database-independent search over canonical artifacts."""

    def __init__(self, repository: KnowledgeRepository) -> None:
        self.repository = repository

    @staticmethod
    def _geometry_bbox(metadata: dict[str, Any]) -> tuple[float, float, float, float] | None:
        geometry = metadata.get("geometry") or {}
        numbers: list[tuple[float, float]] = []

        def visit(value: Any) -> None:
            if (
                isinstance(value, list)
                and len(value) >= 2
                and isinstance(value[0], (int, float))
                and isinstance(value[1], (int, float))
            ):
                numbers.append((float(value[0]), float(value[1])))
            elif isinstance(value, list):
                for item in value:
                    visit(item)

        visit(geometry.get("coordinates"))
        if not numbers:
            return None
        xs, ys = zip(*numbers, strict=True)
        return min(xs), min(ys), max(xs), max(ys)

    def search(self, query: ArtifactQuery) -> list[KnowledgeHit]:
        needle = query.text.casefold() if query.text else None
        selected = []
        locators = {}
        seen: set[str] = set()
        for artifact, locator in self._candidates(query.project_id):
            if artifact.artifact_id in seen:
                continue
            seen.add(artifact.artifact_id)
            if needle and needle not in artifact.markdown.casefold():
                continue
            metadata = artifact.metadata
            if query.bbox:
                bounds = self._geometry_bbox(metadata)
                if bounds is None:
                    continue
                minx, miny, maxx, maxy = bounds
                qminx, qminy, qmaxx, qmaxy = query.bbox
                if maxx < qminx or qmaxx < minx or maxy < qminy or qmaxy < miny:
                    continue
            valid_time = metadata.get("valid_time") or {}
            start_raw = valid_time.get("from")
            end_raw = valid_time.get("to")
            start = (
                datetime.fromisoformat(str(start_raw).replace("Z", "+00:00")) if start_raw else None
            )
            end = datetime.fromisoformat(str(end_raw).replace("Z", "+00:00")) if end_raw else None
            if query.when_from and end and end < query.when_from:
                continue
            if query.when_to and start and start > query.when_to:
                continue
            created = datetime.fromisoformat(str(metadata.get("created_at")).replace("Z", "+00:00"))
            if query.created_from and created < query.created_from:
                continue
            if query.created_to and created > query.created_to:
                continue
            selected.append(artifact)
            locators[artifact.artifact_id] = locator

        def created_timestamp(artifact: KnowledgeArtifact) -> float:
            return datetime.fromisoformat(
                str(artifact.metadata.get("created_at")).replace("Z", "+00:00")
            ).timestamp()

        if query.sort == "created_asc":
            selected.sort(
                key=lambda artifact: (
                    created_timestamp(artifact),
                    artifact.artifact_id,
                )
            )
        elif query.sort == "project_created_desc":
            selected.sort(
                key=lambda artifact: (
                    str(artifact.metadata.get("project_id") or ""),
                    -created_timestamp(artifact),
                    artifact.artifact_id,
                )
            )
        elif query.sort == "auto":
            selected.sort(
                key=lambda artifact: (
                    0 if artifact.metadata.get("document_type") == "summary" else 1,
                    -created_timestamp(artifact),
                    artifact.artifact_id,
                )
            )
        else:
            selected.sort(
                key=lambda artifact: (
                    -created_timestamp(artifact),
                    artifact.artifact_id,
                )
            )
        selected = selected[: query.limit]
        relations = {
            artifact.artifact_id: _artifact_relations(artifact.metadata) for artifact in selected
        }
        selected_ids = set(relations)
        for source, items in list(relations.items()):
            for item in list(items):
                target = str(item["target"])
                if target not in selected_ids:
                    continue
                if item["type"] in {"supersedes", "derived_from"}:
                    relations[target].append(
                        {
                            "target": source,
                            "type": (
                                "superseded_by" if item["type"] == "supersedes" else "derived_into"
                            ),
                            "confidence": item["confidence"],
                        }
                    )
        by_subject: dict[tuple[str, str], list[Any]] = {}
        for artifact in selected:
            subject = str(
                artifact.metadata.get("normalized_subject")
                or artifact.metadata.get("subject")
                or ""
            ).strip()
            if subject and artifact.metadata.get("document_type") == "finding":
                by_subject.setdefault(
                    (str(artifact.metadata.get("project_id") or ""), subject),
                    [],
                ).append(artifact)
        supersession = {
            identity: {str(item["target"]) for item in items if item["type"] == "supersedes"}
            for identity, items in relations.items()
        }
        for artifacts in by_subject.values():
            for artifact in artifacts:
                superseded = supersession[artifact.artifact_id]
                for other in artifacts:
                    if other.artifact_id == artifact.artifact_id:
                        continue
                    other_superseded = supersession[other.artifact_id]
                    if (
                        other.artifact_id not in superseded
                        and artifact.artifact_id not in other_superseded
                    ):
                        relations[artifact.artifact_id].append(
                            {
                                "target": other.artifact_id,
                                "type": "potential_competitor",
                                "confidence": 0.0,
                            }
                        )
        warning = (
            "filesystem fallback used; semantic ranking is unavailable and spatial "
            "matching uses geometry envelopes"
        )
        return [
            KnowledgeHit(
                artifact_id=artifact.artifact_id,
                markdown=artifact.markdown,
                metadata=artifact.metadata,
                score=0.0,
                access_path="filesystem_fallback",
                warnings=[warning],
                matched_sections=_matching_sections(
                    artifact.markdown,
                    query.text,
                ),
                relations=relations.get(artifact.artifact_id, []),
                physical_locator=_physical_locator(
                    self.repository,
                    artifact.artifact_id,
                    locator=locators[artifact.artifact_id],
                ),
            )
            for artifact in selected[: query.limit]
        ]

    def _candidates(self, project_id: str | None):
        """Yield summary views, recent loose files, then deeper packed history."""

        root = getattr(self.repository, "root", None)
        if root is not None:
            project = _safe_component(project_id, field="project_id") if project_id else "*"
            for path in sorted(
                root.glob(f"projects/{project}/days/*/*/*/summaries/**/*.md"),
                reverse=True,
            ):
                try:
                    from .repository import LooseFile

                    yield KnowledgeArtifact.parse(path.read_text(encoding="utf-8")), LooseFile(path)
                except (OSError, ValueError):
                    continue
        if hasattr(self.repository, "iter_located_artifacts"):
            yield from self.repository.iter_located_artifacts(project_id=project_id)
        else:
            for artifact in self.repository.iter_artifacts(project_id=project_id):
                yield artifact, None


def _artifact_relations(metadata: dict[str, Any]) -> list[dict[str, Any]]:
    relations = [
        {
            "target": str(item["target"]),
            "type": str(item["type"]),
            "confidence": float(1.0 if item.get("confidence") is None else item["confidence"]),
        }
        for item in metadata.get("relations") or []
        if isinstance(item, dict) and item.get("target") and item.get("type")
    ]
    relations.extend(
        {
            "target": str(target),
            "type": "derived_from",
            "confidence": 1.0,
        }
        for target in metadata.get("derived_from") or metadata.get("lineage") or []
    )
    relations.extend(
        {
            "target": str(target),
            "type": "supersedes",
            "confidence": 1.0,
        }
        for target in metadata.get("supersedes") or []
    )
    return relations


def _matching_sections(markdown: str, text: str | None) -> list[str]:
    if not text:
        return []
    terms = [term.casefold() for term in re.findall(r"[\w-]+", text) if len(term) > 1]
    if not terms:
        return []
    headings = list(re.finditer(r"(?m)^#{1,6}\s+(.+?)\s*$", markdown))
    matches: list[str] = []
    for index, heading in enumerate(headings):
        end = headings[index + 1].start() if index + 1 < len(headings) else len(markdown)
        body = markdown[heading.start() : end].casefold()
        if any(term in body for term in terms):
            matches.append(heading.group(1).strip())
    return matches


def _physical_locator(
    repository: KnowledgeRepository,
    artifact_id: str,
    *,
    locator=None,
) -> dict[str, Any] | None:
    if locator is None:
        locator = repository.locate(artifact_id)
    if locator is None:
        return None
    return {
        "kind": "pack_range" if hasattr(locator, "offset") else "loose_file",
        "uri": locator.uri(),
        "path": str(locator.path),
        **(
            {
                "offset": locator.offset,
                "length": locator.length,
            }
            if hasattr(locator, "offset")
            else {}
        ),
    }

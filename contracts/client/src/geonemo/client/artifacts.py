# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Portable canonical Markdown artifacts for the Geospatial Knowledge Base.

Markdown bytes are the durable identity boundary. Typed drafts are an authoring
convenience; service indexes and database rows are rebuildable projections.
"""

from __future__ import annotations

import hashlib
import math
import re
import secrets
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal

import yaml

from ._models import MAX_PUBLIC_TEXT_LENGTH, bounded_gkb_json

DocumentType = Literal["finding", "summary", "review"]
Visibility = Literal["private", "shared", "public"]
Kind = Literal["observation", "inference", "assertion"]

_CROCKFORD = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
_REQUIRED_HEADINGS = ("## Finding", "## Evidence", "## Limitations")
_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_KINDS = {"observation", "inference", "assertion"}
_DOCUMENT_TYPES = {"finding", "summary", "review"}
_VISIBILITIES = {"private", "shared", "public"}


class UnsafeArtifactIdentifierError(ValueError):
    """An artifact or project identifier is unsafe for canonical storage."""


def _parse_utc(
    value: Any,
    *,
    field_name: str,
    allow_none: bool = False,
) -> datetime | None:
    if value is None and allow_none:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be an RFC3339 timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{field_name} must be an RFC3339 timestamp") from exc
    if parsed.tzinfo is None:
        raise ValueError(f"{field_name} must include a timezone")
    if parsed.utcoffset() != UTC.utcoffset(parsed):
        raise ValueError(f"{field_name} must be expressed in UTC")
    return parsed.astimezone(UTC)


def _validate_geometry(geometry: Any) -> None:
    if geometry is None:
        return
    if not isinstance(geometry, dict):
        raise ValueError("geometry must be a GeoJSON mapping")
    geometry_type = geometry.get("type")
    allowed = {
        "Point",
        "MultiPoint",
        "LineString",
        "MultiLineString",
        "Polygon",
        "MultiPolygon",
    }
    if geometry_type not in allowed or "coordinates" not in geometry:
        raise ValueError("geometry must have a supported GeoJSON type and coordinates")

    def position(value: Any) -> bool:
        return (
            isinstance(value, list)
            and len(value) >= 2
            and all(isinstance(item, (int, float)) for item in value)
            and all(math.isfinite(float(item)) for item in value)
        )

    def positions(value: Any, *, minimum: int = 1) -> bool:
        return (
            isinstance(value, list)
            and len(value) >= minimum
            and all(position(item) for item in value)
        )

    coordinates = geometry["coordinates"]
    valid = {
        "Point": lambda: position(coordinates),
        "MultiPoint": lambda: positions(coordinates),
        "LineString": lambda: positions(coordinates, minimum=2),
        "MultiLineString": lambda: (
            isinstance(coordinates, list)
            and bool(coordinates)
            and all(positions(line, minimum=2) for line in coordinates)
        ),
        "Polygon": lambda: (
            isinstance(coordinates, list)
            and bool(coordinates)
            and all(positions(ring, minimum=4) and ring[0] == ring[-1] for ring in coordinates)
        ),
        "MultiPolygon": lambda: (
            isinstance(coordinates, list)
            and bool(coordinates)
            and all(
                isinstance(polygon, list)
                and bool(polygon)
                and all(positions(ring, minimum=4) and ring[0] == ring[-1] for ring in polygon)
                for polygon in coordinates
            )
        ),
    }[str(geometry_type)]()
    if not valid:
        raise ValueError(f"geometry coordinates are invalid for {geometry_type}")
    if geometry.get("crs") is not None and not isinstance(geometry["crs"], (str, dict)):
        raise ValueError("geometry.crs must be a string or mapping")


def _validate_metadata(metadata: dict[str, Any]) -> None:
    if str(metadata.get("gkb_schema")) != "1.0":
        raise ValueError("unsupported gkb_schema; expected '1.0'")
    for key in ("artifact_id", "project_id"):
        if not _SAFE_ID.fullmatch(str(metadata.get(key) or "")):
            raise UnsafeArtifactIdentifierError(f"{key} must be a filename-safe identifier")
    if metadata.get("kind") not in _KINDS:
        raise ValueError(f"kind must be one of {sorted(_KINDS)}")
    if metadata.get("document_type") not in _DOCUMENT_TYPES:
        raise ValueError(f"document_type must be one of {sorted(_DOCUMENT_TYPES)}")
    if metadata.get("visibility") not in _VISIBILITIES:
        raise ValueError(f"visibility must be one of {sorted(_VISIBILITIES)}")
    for key in ("title", "summary"):
        if not isinstance(metadata.get(key), str) or not metadata[key].strip():
            raise ValueError(f"{key} must be non-empty text")
    if "\n" in metadata["title"]:
        raise ValueError("title must be a single line")
    _parse_utc(metadata.get("created_at"), field_name="created_at")
    valid_time = metadata.get("valid_time")
    if valid_time is not None:
        if not isinstance(valid_time, dict) or set(valid_time) - {"from", "to"}:
            raise ValueError("valid_time must contain only from/to")
        start = _parse_utc(
            valid_time.get("from"),
            field_name="valid_time.from",
            allow_none=True,
        )
        end = _parse_utc(
            valid_time.get("to"),
            field_name="valid_time.to",
            allow_none=True,
        )
        if start and end and end < start:
            raise ValueError("valid_time.to must not precede valid_time.from")
    _validate_geometry(metadata.get("geometry"))
    measures = metadata.get("measures")
    if measures is not None and not isinstance(measures, dict):
        raise ValueError("measures must be a mapping")
    for name, measure in (measures or {}).items():
        if not str(name).strip():
            raise ValueError("measure names must be non-empty")
        if isinstance(measure, dict):
            if "value" not in measure:
                raise ValueError(f"measure {name!r} mapping must contain value")
            for field_name in ("unit", "method"):
                if measure.get(field_name) is not None and not isinstance(measure[field_name], str):
                    raise ValueError(f"measure {name!r}.{field_name} must be text")
    evidence = metadata.get("evidence")
    if evidence is not None:
        if not isinstance(evidence, list):
            raise ValueError("evidence must be a list")
        for item in evidence:
            if not isinstance(item, dict) or not str(item.get("uri") or "").strip():
                raise ValueError("each evidence item must contain a non-empty uri")
    relations = metadata.get("relations")
    if relations is not None:
        if not isinstance(relations, list):
            raise ValueError("relations must be a list")
        for item in relations:
            if (
                not isinstance(item, dict)
                or not _SAFE_ID.fullmatch(str(item.get("target") or ""))
                or not str(item.get("type") or "").strip()
            ):
                raise ValueError("each relation must contain a safe target and type")
            confidence = item.get("confidence", 1.0)
            if not isinstance(confidence, (int, float)) or not 0 <= float(confidence) <= 1:
                raise ValueError("relation confidence must be between 0 and 1")
    for key in ("place_names", "tags"):
        value = metadata.get(key)
        if value is not None and (
            not isinstance(value, list)
            or any(not isinstance(item, str) or not item.strip() for item in value)
        ):
            raise ValueError(f"{key} must be a list of non-empty text values")
    for key in ("derived_from", "supersedes"):
        value = metadata.get(key)
        if value is not None and (
            not isinstance(value, list) or any(not _SAFE_ID.fullmatch(str(item)) for item in value)
        ):
            raise ValueError(f"{key} must be a list of safe artifact identifiers")
    if metadata.get("run") is not None and not isinstance(metadata["run"], dict):
        raise ValueError("run must be a mapping")
    extensions = metadata.get("extensions")
    if extensions is not None:
        if not isinstance(extensions, dict):
            raise ValueError("extensions must be a mapping")
        for namespace, value in extensions.items():
            if (
                not isinstance(namespace, str)
                or "/" not in namespace
                or not isinstance(value, dict)
            ):
                raise ValueError("extensions must map namespaced string keys to mappings")


def _encode_crockford(value: int, length: int) -> str:
    chars = ["0"] * length
    for index in range(length - 1, -1, -1):
        chars[index] = _CROCKFORD[value & 31]
        value >>= 5
    return "".join(chars)


def new_artifact_id(now_ms: int | None = None) -> str:
    """Return a sortable, filename-safe ``gkb_<ULID>`` identifier."""

    timestamp = int(time.time() * 1000) if now_ms is None else int(now_ms)
    if timestamp < 0 or timestamp >= 2**48:
        raise ValueError("ULID timestamp must fit in 48 bits")
    randomness = int.from_bytes(secrets.token_bytes(10), "big")
    return f"gkb_{_encode_crockford(timestamp, 10)}{_encode_crockford(randomness, 16)}"


def stable_artifact_id(scope: str) -> str:
    """Return a deterministic identifier for retry-safe generated artifacts."""

    value = int.from_bytes(hashlib.sha256(scope.encode("utf-8")).digest()[:16], "big")
    return f"gkb_{_encode_crockford(value, 26)}"


def normalize_markdown(text: str) -> str:
    """Normalize canonical bytes without rewriting prose or YAML values."""

    if not isinstance(text, str):
        raise TypeError("markdown must be text")
    return text.replace("\r\n", "\n").replace("\r", "\n").rstrip() + "\n"


def content_hash(markdown: str) -> str:
    """Hash normalized canonical Markdown bytes with SHA-256."""

    return hashlib.sha256(normalize_markdown(markdown).encode("utf-8")).hexdigest()


def validate_artifact_id(artifact_id: str) -> str:
    """Validate and return an artifact identifier safe for a URL path segment."""

    if not isinstance(artifact_id, str) or not _SAFE_ID.fullmatch(artifact_id):
        raise UnsafeArtifactIdentifierError("artifact_id must be a safe canonical identifier")
    return artifact_id


@dataclass(frozen=True)
class Source:
    """The tool or system that produced an artifact, with an optional version."""

    name: str
    version: str | None = None

    def to_dict(self) -> dict[str, str]:
        """Return ``name`` and, if set, ``version`` as a dict."""
        result = {"name": self.name}
        if self.version:
            result["version"] = self.version
        return result


@dataclass(frozen=True)
class EvidenceRef:
    """Evidence for a finding: a URI with an optional role, SHA-256 and media type."""

    uri: str
    role: str | None = None
    media_type: str | None = None
    sha256: str | None = None

    def to_dict(self) -> dict[str, str]:
        """Return the reference as a dict, leaving out unset fields."""
        result = {"uri": self.uri}
        if self.role:
            result["role"] = self.role
        if self.sha256:
            result["sha256"] = self.sha256
        if self.media_type:
            result["media_type"] = self.media_type
        return result


@dataclass(frozen=True)
class Measure:
    """A measured value with an optional unit and method."""

    value: Any
    unit: str | None = None
    method: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return the measure as a dict, leaving out unset fields."""
        result = {"value": self.value}
        if self.unit:
            result["unit"] = self.unit
        if self.method:
            result["method"] = self.method
        return result


@dataclass
class ArtifactDraft:
    """A knowledge artifact under construction.

    ``render`` produces its canonical Markdown (YAML front matter plus ``Finding``, ``Evidence`` and
    ``Limitations`` sections) and validates it.
    """

    kind: Kind
    title: str
    summary: str
    source: Source
    confidence: float
    finding: str
    evidence: list[EvidenceRef] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    artifact_id: str = field(default_factory=new_artifact_id)
    document_type: DocumentType = "finding"
    project_id: str = "default"
    visibility: Visibility = "private"
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    valid_time: dict[str, str | None] | None = None
    geometry: dict[str, Any] | None = None
    place_names: list[str] = field(default_factory=list)
    subject: str | None = None
    measures: dict[str, Measure | Any] = field(default_factory=dict)
    derived_from: list[str] = field(default_factory=list)
    supersedes: list[str] = field(default_factory=list)
    relations: list[dict[str, Any]] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    run: dict[str, Any] | None = None
    extensions: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> list[str]:
        """Return errors from the canonical raw-Markdown validator."""

        try:
            KnowledgeArtifact.parse(self._render_unvalidated())
        except (AttributeError, TypeError, ValueError) as exc:
            return [str(exc)]
        return []

    def render(self) -> str:
        """Render and validate canonical Markdown."""

        markdown = self._render_unvalidated()
        KnowledgeArtifact.parse(markdown)
        return markdown

    def to_artifact(self) -> KnowledgeArtifact:
        """Render the draft and parse it into a ``KnowledgeArtifact``.

        Raises:
            ValueError: If the rendered Markdown is not a valid artifact.
        """
        return KnowledgeArtifact.from_draft(self)

    def _render_unvalidated(self) -> str:
        created = self.created_at
        if created.tzinfo is None:
            created = created.replace(tzinfo=UTC)
        metadata: dict[str, Any] = {
            "gkb_schema": "1.0",
            "artifact_id": self.artifact_id,
            "document_type": self.document_type,
            "kind": self.kind,
            "project_id": self.project_id,
            "visibility": self.visibility,
            "title": self.title.strip(),
            "summary": self.summary.strip(),
            "source": self.source.to_dict(),
            "created_at": created.astimezone(UTC).isoformat().replace("+00:00", "Z"),
            "confidence": float(self.confidence),
        }
        optional = {
            "valid_time": self.valid_time,
            "geometry": self.geometry,
            "place_names": self.place_names or None,
            "subject": self.subject,
            "measures": {
                key: value.to_dict() if isinstance(value, Measure) else value
                for key, value in self.measures.items()
            }
            or None,
            "evidence": [item.to_dict() for item in self.evidence] or None,
            "derived_from": self.derived_from or None,
            "supersedes": self.supersedes or None,
            "relations": self.relations or None,
            "tags": self.tags or None,
            "run": self.run,
            "extensions": self.extensions or None,
        }
        metadata.update({key: value for key, value in optional.items() if value is not None})

        frontmatter = yaml.safe_dump(
            metadata,
            sort_keys=False,
            allow_unicode=True,
            default_flow_style=False,
        ).strip()
        evidence_lines = [
            f"- `{item.uri}`" + (f" — {item.role}" if item.role else "") for item in self.evidence
        ] or ["Unknown or not supplied."]
        limitation_lines = [f"- {item}" for item in self.limitations] or [
            "Unknown or not supplied."
        ]
        body = [
            "---",
            frontmatter,
            "---",
            "",
            f"# {self.title.strip()}",
            "",
            "## Finding",
            "",
            self.finding.strip(),
            "",
            "## Evidence",
            "",
            *evidence_lines,
            "",
            "## Limitations",
            "",
            *limitation_lines,
        ]
        return normalize_markdown("\n".join(body))


@dataclass(frozen=True)
class KnowledgeArtifact:
    """A validated canonical artifact: its Markdown, content hash, schema version and parsed front
    matter.
    """

    artifact_id: str
    markdown: str
    content_hash: str
    schema_version: str
    metadata: dict[str, Any]

    @classmethod
    def from_draft(cls, draft: ArtifactDraft) -> KnowledgeArtifact:
        """Render a draft and parse the result.

        Raises:
            TypeError: If ``draft`` is not an ``ArtifactDraft``.
            ValueError: If the rendered Markdown is not a valid artifact.
        """
        if not isinstance(draft, ArtifactDraft):
            raise TypeError("draft must be an ArtifactDraft")
        return cls.parse(draft.render())

    @classmethod
    def parse(cls, markdown: str) -> KnowledgeArtifact:
        """Parse and validate canonical Markdown (YAML front matter, then the body).

        Args:
            markdown: Artifact Markdown; it is normalized before hashing.

        Returns:
            The ``KnowledgeArtifact``.

        Raises:
            ValueError: If the Markdown is too large, lacks valid front matter or fails the artifact
                schema.
        """
        canonical = normalize_markdown(markdown)
        if len(canonical.encode("utf-8")) > MAX_PUBLIC_TEXT_LENGTH:
            raise ValueError("canonical Markdown exceeds the size limit")
        lines = canonical.splitlines()
        if not lines or lines[0] != "---":
            raise ValueError("artifact must begin with YAML front matter")
        try:
            end = lines.index("---", 1)
        except ValueError as exc:
            raise ValueError("artifact front matter is not terminated") from exc
        metadata = yaml.load(
            "\n".join(lines[1:end]), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader)
        )
        if not isinstance(metadata, dict):
            raise ValueError("artifact front matter must be a mapping")
        required = {
            "gkb_schema",
            "artifact_id",
            "document_type",
            "kind",
            "project_id",
            "visibility",
            "title",
            "summary",
            "source",
            "created_at",
            "confidence",
        }
        missing = sorted(required - set(metadata))
        if missing:
            raise ValueError(f"artifact front matter missing: {', '.join(missing)}")
        bounded_gkb_json(metadata)
        _validate_metadata(metadata)
        body = "\n".join(lines[end + 1 :])
        title_heading = f"# {metadata['title']}"
        if title_heading not in body.splitlines():
            raise ValueError("body title must match front matter title")
        missing_headings = [heading for heading in _REQUIRED_HEADINGS if heading not in body]
        if missing_headings:
            raise ValueError(f"artifact body missing: {', '.join(missing_headings)}")
        try:
            confidence = float(metadata["confidence"])
        except (TypeError, ValueError) as exc:
            raise ValueError("confidence must be numeric") from exc
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("confidence must be between 0 and 1")
        source = metadata["source"]
        if not isinstance(source, dict) or not str(source.get("name", "")).strip():
            raise ValueError("source.name must be non-empty")
        for heading, next_heading in (
            ("Finding", "Evidence"),
            ("Evidence", "Limitations"),
            ("Limitations", None),
        ):
            if not _body_section(canonical, heading, next_heading):
                if heading == "Finding":
                    raise ValueError("finding must be non-empty")
                raise ValueError(f"{heading} section must be non-empty")
        return cls(
            artifact_id=str(metadata["artifact_id"]),
            markdown=canonical,
            content_hash=content_hash(canonical),
            schema_version=str(metadata["gkb_schema"]),
            metadata=metadata,
        )


def draft_from_dict(value: dict[str, Any]) -> ArtifactDraft:
    """Parse a JSON-compatible draft supplied by a client or importer."""

    source_raw = value.get("source")
    if isinstance(source_raw, str):
        source = Source(source_raw)
    elif isinstance(source_raw, dict):
        source = Source(str(source_raw.get("name", "")), source_raw.get("version"))
    else:
        source = Source("")
    evidence: list[EvidenceRef] = []
    for item in value.get("evidence") or []:
        if isinstance(item, str):
            evidence.append(EvidenceRef(item))
        elif isinstance(item, dict):
            evidence.append(
                EvidenceRef(
                    uri=str(item.get("uri", "")),
                    role=item.get("role"),
                    media_type=item.get("media_type"),
                    sha256=item.get("sha256"),
                )
            )
    created = value.get("created_at")
    if isinstance(created, str):
        created_at = datetime.fromisoformat(created.replace("Z", "+00:00"))
    elif isinstance(created, datetime):
        created_at = created
    else:
        created_at = datetime.now(UTC)
    return ArtifactDraft(
        artifact_id=str(value.get("artifact_id") or new_artifact_id()),
        document_type=value.get("document_type", "finding"),
        kind=value.get("kind", "observation"),
        project_id=str(value.get("project_id") or "default"),
        visibility=value.get("visibility", "private"),
        title=str(value.get("title") or ""),
        summary=str(value.get("summary") or ""),
        source=source,
        created_at=created_at,
        confidence=float(value.get("confidence", 0.7)),
        finding=str(value.get("finding") or ""),
        evidence=evidence,
        limitations=[str(item) for item in (value.get("limitations") or [])],
        valid_time=value.get("valid_time"),
        geometry=value.get("geometry"),
        place_names=[str(item) for item in (value.get("place_names") or [])],
        subject=value.get("subject"),
        measures=dict(value.get("measures") or {}),
        derived_from=[str(item) for item in (value.get("derived_from") or [])],
        supersedes=[str(item) for item in (value.get("supersedes") or [])],
        relations=list(value.get("relations") or []),
        tags=[str(item) for item in (value.get("tags") or [])],
        run=value.get("run"),
        extensions=dict(value.get("extensions") or {}),
    )


def _body_section(markdown: str, heading: str, next_heading: str | None = None) -> str:
    start_token = f"## {heading}"
    if start_token not in markdown:
        return ""
    body = markdown.split(start_token, 1)[1]
    if next_heading and f"## {next_heading}" in body:
        body = body.split(f"## {next_heading}", 1)[0]
    return body.strip()


__all__ = [
    "ArtifactDraft",
    "DocumentType",
    "EvidenceRef",
    "Kind",
    "KnowledgeArtifact",
    "Measure",
    "Source",
    "UnsafeArtifactIdentifierError",
    "Visibility",
    "content_hash",
    "draft_from_dict",
    "new_artifact_id",
    "normalize_markdown",
    "stable_artifact_id",
    "validate_artifact_id",
]

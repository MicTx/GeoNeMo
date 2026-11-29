# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only adapters for canonical GKB and authoritative catalog source revisions.

Resolvers and access policies are supplied by Services. Neither adapter accepts a
client path, exposes a backend locator, writes canonical content, or performs inference.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime

from .contracts import RetrievalError, SourceRevision, canonical, identity
from .selection import source_page


def _digest(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise RetrievalError("UNVERIFIED_SOURCE", "source requires a verified SHA-256 revision")
    return value


class GkbSources:
    def __init__(self, repository, *, allowed, catalog=None, scopes=()):
        self.repository, self.allowed = repository, allowed
        self.catalog, self.scopes = catalog, frozenset(scopes)

    def watermark(self, scope):
        if scope not in self.scopes or self.catalog is None:
            raise RetrievalError("DISABLED_CAPABILITY", "GKB selection is not enabled")
        # Canonical registration failures are already recorded by the GKB writer.
        # They must not become a falsely complete embedding inventory.
        import yaml

        path = self.repository.root / "GKB_STATE.yaml"
        try:
            with path.open("rb") as stream:
                raw = stream.read(65537)
            if len(raw) > 65536:
                raise ValueError("registration state exceeds budget")
            state = yaml.safe_load(raw) or {}
            if not isinstance(state, dict):
                raise ValueError("registration state is not a mapping")
        except (OSError, ValueError, yaml.YAMLError):
            raise RetrievalError(
                "SOURCE_UNAVAILABLE", "GKB registration state is unavailable"
            ) from None
        if state.get("catalog_reconciliation_required") or state.get("unregistered_artifact_count"):
            raise RetrievalError("SOURCE_UNAVAILABLE", "canonical GKB registration is pending")
        return identity("source_watermark", ["gkb", scope, self.catalog.source_watermark(scope)])

    def scan(self, selection, *, after="", limit=256):
        if (
            selection.authority != "gkb"
            or selection.scope not in self.scopes
            or self.catalog is None
        ):
            raise RetrievalError("DISABLED_CAPABILITY", "GKB selection is not enabled")
        if not 1 <= limit <= 256:
            raise ValueError("source scan exceeds page budget")
        identifiers = self.catalog.source_page(selection.scope, after=after, limit=limit)
        return source_page(selection, identifiers, resolve=self.source, limit=limit)

    def _artifact(self, artifact_id):
        artifact = self.repository.get(artifact_id)
        if artifact is None or not self.allowed(artifact):
            raise RetrievalError("SOURCE_UNAVAILABLE", "canonical GKB source is unavailable")
        return artifact

    @staticmethod
    def _revision(artifact):
        metadata = {
            key: artifact.metadata[key]
            for key in ("project_id", "title", "document_type", "kind", "visibility")
            if key in artifact.metadata
        }
        return SourceRevision(
            "gkb",
            artifact.artifact_id,
            _digest(artifact.content_hash),
            "text/markdown",
            canonical(metadata),
        )

    def source(self, artifact_id):
        return self._revision(self._artifact(artifact_id))

    def read(self, source, *, max_bytes):
        artifact = self._artifact(source.source_id)
        if self._revision(artifact) != source:
            raise RetrievalError("STALE_SOURCE", "canonical GKB revision differs")
        content = artifact.markdown.encode("utf-8")
        if len(content) > max_bytes:
            raise RetrievalError("BUDGET_EXHAUSTED", "canonical GKB content exceeds budget")
        if hashlib.sha256(content).hexdigest() != source.revision:
            raise RetrievalError("UNVERIFIED_SOURCE", "canonical GKB checksum differs")
        return content

    def eligible(self, sources, *, historical):
        if len(sources) > 1000:
            raise ValueError("source authority batch exceeds limit")
        result = set()
        for source in sources:
            artifact = self.repository.get(source.source_id)
            # GKB IDs identify immutable canonical artifacts; a changed digest
            # under that ID is never relabeled as an authorized historical copy.
            if (
                source.authority == "gkb"
                and artifact is not None
                and self.allowed(artifact)
                and self._revision(artifact) == source
            ):
                result.add(source.id)
        return result


class CatalogSources:
    def __init__(self, catalogs, *, allowed, read_content, scopes=()):
        self.catalogs, self.allowed, self.read_content = catalogs, allowed, read_content
        self.scopes = frozenset(scopes)

    def watermark(self, scope):
        if scope not in self.scopes:
            raise RetrievalError("DISABLED_CAPABILITY", "catalog selection is not enabled")
        return identity(
            "source_watermark", ["catalog", scope, self.catalogs(scope).source_watermark()]
        )

    def scan(self, selection, *, after="", limit=256):
        if selection.authority != "catalog" or selection.scope not in self.scopes:
            raise RetrievalError("DISABLED_CAPABILITY", "catalog selection is not enabled")
        if not 1 <= limit <= 256:
            raise ValueError("source scan exceeds page budget")
        rows = self.catalogs(selection.scope).workflow_records(after_id=after or None, limit=limit)
        records = {row.id: row for row in rows}

        def resolve(identifier):
            row = records[identifier]
            if not self.allowed(selection.scope, row):
                raise RetrievalError("SOURCE_UNAVAILABLE", "catalog source is unavailable")
            return self._revision(selection.scope, row)

        return source_page(selection, [row.id for row in rows], resolve=resolve, limit=limit)

    @staticmethod
    def _key(source_id):
        try:
            parts = json.loads(source_id)
        except (TypeError, ValueError) as exc:
            raise ValueError("catalog source ID must identify collection and record") from exc
        if (
            not isinstance(parts, list)
            or len(parts) != 2
            or not all(isinstance(x, str) and 0 < len(x) <= 1024 for x in parts)
        ):
            raise ValueError("catalog source ID must identify collection and record")
        return parts

    @staticmethod
    def _revision(collection, record):
        payload = record.payload
        # Explicit public scientific metadata only. Private paths, source URIs,
        # provider configuration and arbitrary imported payloads stay in Services.
        metadata = {
            key: payload[key]
            for key in (
                "sensor",
                "platform",
                "modality",
                "product",
                "acquired_start",
                "acquired_end",
                "geo_crs",
                "geo_transform",
                "raster_width",
                "raster_height",
                "geo_footprint",
            )
            if key in payload
        }
        for key in ("acquired_start", "acquired_end"):
            if isinstance(metadata.get(key), datetime):
                metadata[key] = metadata[key].isoformat()
        metadata["collection"] = collection
        return SourceRevision(
            "catalog",
            canonical([collection, record.id]),
            _digest(payload.get("source_checksum")),
            payload.get("media_type") or "application/octet-stream",
            canonical(metadata),
        )

    def _record(self, collection, record_id):
        rows = self.catalogs(collection).get_records([record_id])
        if not rows or not self.allowed(collection, rows[0]):
            raise RetrievalError("SOURCE_UNAVAILABLE", "catalog source is unavailable")
        return rows[0]

    def source(self, collection, record_id):
        return self._revision(collection, self._record(collection, record_id))

    def read(self, source, *, max_bytes):
        collection, record_id = self._key(source.source_id)
        record = self._record(collection, record_id)
        if self._revision(collection, record) != source:
            raise RetrievalError("STALE_SOURCE", "catalog revision differs")
        content = self.read_content(collection, record, max_bytes=max_bytes)
        if not isinstance(content, bytes) or len(content) > max_bytes:
            raise RetrievalError("BUDGET_EXHAUSTED", "catalog content exceeds byte budget")
        if hashlib.sha256(content).hexdigest() != source.revision:
            raise RetrievalError("UNVERIFIED_SOURCE", "catalog content checksum differs")
        if self._revision(collection, self._record(collection, record_id)) != source:
            raise RetrievalError("STALE_SOURCE", "catalog revision changed during read")
        return content

    def eligible(self, sources, *, historical):
        if len(sources) > 1000:
            raise ValueError("source authority batch exceeds limit")
        groups, result = {}, set()
        for source in sources:
            if source.authority == "catalog":
                collection, record_id = self._key(source.source_id)
                groups.setdefault(collection, []).append((source, record_id))
        for collection, members in groups.items():
            records = {
                row.id: row
                for row in self.catalogs(collection).get_records(
                    list(dict.fromkeys(record_id for _, record_id in members))
                )
            }
            for source, record_id in members:
                record = records.get(record_id)
                if record and self.allowed(collection, record):
                    if historical or self._revision(collection, record) == source:
                        result.add(source.id)
        return result

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded adapters for existing authoritative catalog records and canonical GKB.

These adapters describe explicit source membership. They do not copy canonical
source bytes, claim an unbounded installation scan, or require embeddings.
"""

from __future__ import annotations

import re
from datetime import UTC, date, datetime

from geonemo.client.catalog import public_catalog_metadata
from geonemo.client.layers import LayerRecord, content_id

from .contracts import LayerError


def selection(layer, namespace, principal):
    value = layer.extensions.get(namespace)
    if not isinstance(value, dict):
        raise LayerError("INVALID_SOURCE", "layer requires a typed source selection")
    target = "project_id" if namespace == "geonemo.gkb-source/v1" else "collection"
    name = value.get(target)
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", name):
        raise LayerError("INVALID_SOURCE", "source selection requires a safe project or collection")
    key = "artifact_ids" if namespace == "geonemo.gkb-source/v1" else "record_ids"
    ids = value.get(key)
    if (
        not isinstance(ids, list)
        or not 1 <= len(ids) <= 1000
        or (
            any(not isinstance(x, str) or not x or len(x) > 4096 for x in ids)
            or len(ids) != len(set(ids))
        )
    ):
        raise LayerError("INVALID_SOURCE", "source selection requires unique bounded member IDs")
    if principal.deployment_id:
        grant = principal.grant or {}
        if namespace == "geonemo.gkb-source/v1":
            if value.get("project_id") != grant.get("project_id"):
                raise LayerError("FORBIDDEN", "source project is outside workload scope")
        elif value.get("collection") not in grant.get("collections", []):
            raise LayerError("FORBIDDEN", "source collection is outside workload scope")
    return value, ids


def native_json(value):
    if isinstance(value, datetime):
        if value.tzinfo is None:
            raise LayerError("INVALID_SOURCE", "authoritative source times require a timezone")
        return value.astimezone(UTC).isoformat().replace("+00:00", "Z")
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, dict):
        return {key: native_json(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [native_json(child) for child in value]
    return value


class CatalogLayerAdapter:
    authority = "catalog"
    capabilities = frozenset(
        {
            "enumerate",
            "exact_read",
            "attribute_query",
            "spatial_query",
            "temporal_query",
            "lexical_query",
        }
    )

    def __init__(self, runtime):
        self.runtime = runtime

    def validate_descriptor(self, layer, principal):
        selection(layer, "geonemo.catalog-source/v1", principal)

    @staticmethod
    def _id(source_id):
        return content_id("catalog-member", source_id)

    def page(self, layer, principal, *, after, limit):
        config, ids = selection(layer, "geonemo.catalog-source/v1", principal)
        selected = sorted((self._id(i), i) for i in ids if self._id(i) > after)[:limit]
        catalog = self.runtime.catalog_for_collection(config["collection"])
        hits = {h.id: h for h in catalog.get_records([source for _, source in selected])}
        if len(hits) != len(selected):
            raise LayerError("SOURCE_UNAVAILABLE", "required catalog members are unavailable")
        return [self._record(layer, hits[source]) for _, source in selected]

    def _record(self, layer, hit):
        metadata = public_catalog_metadata(hit.payload)
        properties = native_json(
            {
                **metadata,
                "geometry": hit.payload.get("geo_footprint"),
                "acquired_start": hit.payload.get("acquired_start"),
                "acquired_end": hit.payload.get("acquired_end"),
            }
        )
        key = self._id(hit.id)
        return LayerRecord(
            collection_id=layer.collection_id,
            layer_id=layer.id,
            layer_version=layer.version_id,
            id=key,
            source_id=key,
            source_revision=content_id("catalog-revision", properties),
            properties=properties,
        )

    def read(self, layer, principal, record_id, revision_id=None):
        config, ids = selection(layer, "geonemo.catalog-source/v1", principal)
        source = next((i for i in ids if self._id(i) == record_id), None)
        if source is None:
            raise LayerError("NOT_FOUND", "source member is not selected by this layer")
        hits = self.runtime.catalog_for_collection(config["collection"]).get_records([source])
        if not hits:
            raise LayerError("NOT_FOUND", "catalog source record is unavailable")
        record = self._record(layer, hits[0])
        if revision_id is not None and record.revision_id != revision_id:
            raise LayerError("STALE_SOURCE", "historical catalog revision is unavailable")
        return record

    def watermark(self, layer, principal):
        # Fixed membership is identified by the descriptor, but individual
        # external records can change. Exact revision validation remains required.
        selection(layer, "geonemo.catalog-source/v1", principal)
        return layer.version_id


class GkbLayerAdapter:
    retains_revisions = True
    authority = "gkb"
    capabilities = frozenset(
        {
            "enumerate",
            "exact_read",
            "attribute_query",
            "spatial_query",
            "temporal_query",
            "lexical_query",
        }
    )

    def __init__(self, runtime):
        self.runtime = runtime

    def validate_descriptor(self, layer, principal):
        selection(layer, "geonemo.gkb-source/v1", principal)

    def page(self, layer, principal, *, after, limit):
        _, ids = selection(layer, "geonemo.gkb-source/v1", principal)
        selected = sorted(i for i in ids if i > after)[:limit]
        return [self.read(layer, principal, key) for key in selected]

    def read(self, layer, principal, record_id, revision_id=None):
        config, ids = selection(layer, "geonemo.gkb-source/v1", principal)
        if record_id not in ids:
            raise LayerError("NOT_FOUND", "artifact is not selected by this layer")
        artifact = self.runtime.knowledge_reader.get(record_id)
        if artifact is None or artifact.metadata.get("project_id", "default") != config.get(
            "project_id"
        ):
            raise LayerError(
                "NOT_FOUND", "canonical artifact is unavailable in this source project"
            )
        metadata = artifact.metadata
        record = LayerRecord(
            collection_id=layer.collection_id,
            layer_id=layer.id,
            layer_version=layer.version_id,
            id=record_id,
            source_id=record_id,
            source_revision=artifact.content_hash,
            properties={
                "text": artifact.markdown,
                "title": metadata.get("title"),
                "geometry": metadata.get("geometry"),
                "created_at": metadata.get("created_at"),
                "kind": metadata.get("kind"),
                "subject": metadata.get("subject"),
                "extensions": metadata.get("extensions", {}),
            },
        )
        if revision_id is not None and record.revision_id != revision_id:
            raise LayerError("STALE_SOURCE", "canonical artifact revision is unavailable")
        return record

    def watermark(self, layer, principal):
        selection(layer, "geonemo.gkb-source/v1", principal)
        return layer.version_id

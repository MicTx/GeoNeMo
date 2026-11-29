# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reviewed semantic documents over exact layer schemas, independent of vectors."""

from geonemo.client.layers import OntologyDocument, OntologyView

from .contracts import LayerError
from .fields import schema_at


class OntologyService:
    scope = "collection-ontology"

    def __init__(self, registry, layers, *, authorize):
        self.registry, self.layers, self.authorize = registry, layers, authorize

    def validate(self, principal, document, *, mappings=None, versions=None):
        for mapping in document.mappings if mappings is None else mappings:
            if (
                versions is not None
                and versions.get((mapping.collection_id, mapping.layer_id)) != mapping.layer_version
            ):
                raise LayerError(
                    "INCOMPLETE_SNAPSHOT", "snapshot does not include the mapped layer revision"
                )
            layer = self.layers.descriptor(
                principal,
                mapping.collection_id,
                mapping.layer_id,
                version=mapping.layer_version if versions is not None else None,
            )
            if layer.version_id != mapping.layer_version:
                raise LayerError("STALE_MAPPING", "mapping does not identify the current schema")
            field = schema_at(layer.data_schema, mapping.field)
            if field is None or field is False:
                raise LayerError("INVALID_MAPPING", "mapping field must be declared in the schema")
            field = {} if field is True else field
            if mapping.crs is not None and field.get("x-geonemo-crs", mapping.crs) != mapping.crs:
                raise LayerError("INVALID_MAPPING", "mapping CRS differs from its declared schema")
            if mapping.time_basis is not None and field.get("format") != "date-time":
                raise LayerError("INVALID_MAPPING", "temporal meaning requires a date-time field")

    def propose(self, principal, document: OntologyDocument):
        self.authorize(principal, "propose")
        self.validate(principal, document)
        with self.registry.transaction(self.scope) as tx:
            previous = tx.get(self.scope, "ontology", document.version_id)
            if previous is None:
                previous = OntologyView(
                    version_id=document.version_id, status="proposed", document=document
                ).model_dump(mode="json")
                tx.put(self.scope, "ontology", document.version_id, previous)
        return OntologyView.model_validate(previous)

    def get(self, principal, version_id, *, published=False):
        self.authorize(principal, "read")
        with self.registry.transaction(self.scope) as tx:
            raw = tx.get(self.scope, "ontology", version_id)
        if raw is None or (published and raw["status"] != "published"):
            raise LayerError("NOT_FOUND", "reviewed ontology version is unavailable")
        view = OntologyView.model_validate(raw)
        # Re-admit all sources before exposing mappings of restricted datasets.
        for collection_id, layer_id in sorted(
            {(m.collection_id, m.layer_id) for m in view.document.mappings}
        ):
            self.layers.descriptor(principal, collection_id, layer_id)
        return view

    def publish(self, principal, version_id):
        self.authorize(principal, "publish")
        view = self.get(principal, version_id)
        self.validate(principal, view.document)
        reviewer = principal if isinstance(principal, str) else principal.user_id
        with self.registry.transaction(self.scope) as tx:
            raw = tx.get(self.scope, "ontology", version_id)
            if raw["status"] != "published":
                raw.update(status="published", reviewed_by=reviewer)
                tx.put(self.scope, "ontology", version_id, raw)
        return OntologyView.model_validate(raw)

    def list(self, principal, *, after="", limit=20):
        self.authorize(principal, "read")
        if not 1 <= limit <= 100:
            raise LayerError("BUDGET_EXHAUSTED", "ontology page exceeds bounds")
        with self.registry.transaction(self.scope) as tx:
            rows = tx.page(self.scope, "ontology", after=after, limit=limit)
        result = []
        for key, raw in rows:
            if raw["status"] != "published":
                continue
            try:
                result.append(self.get(principal, key, published=True))
            except LayerError as exc:
                if exc.code not in {"FORBIDDEN", "NOT_FOUND"}:
                    raise
        return result, rows[-1][0] if len(rows) == limit else None

    def resolve(self, principal, version_id, term):
        document = self.get(principal, version_id, published=True).document
        matches = [
            c
            for c in document.concepts
            if term.casefold()
            in {c.id.casefold(), c.name.casefold(), *(s.casefold() for s in c.synonyms)}
        ]
        if len(matches) != 1:
            raise LayerError("AMBIGUOUS_CONCEPT", "term requires an explicit reviewed concept")
        return matches[0]

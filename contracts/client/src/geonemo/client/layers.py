# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Portable generic collection contracts; no source or vector-store implementation."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from typing import Annotated, Any, Literal

from pydantic import Field, field_validator, model_validator

from ._models import WireModel, bounded_json

LayerId = Annotated[
    str, Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
]
Text = Annotated[str, Field(min_length=1, max_length=256)]


def content_id(kind: str, value: Any) -> str:
    """Return ``{kind}_`` followed by the SHA-256 of ``value`` as canonical JSON."""
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return kind + "_" + hashlib.sha256(encoded.encode()).hexdigest()


class LayerAsset(WireModel):
    """A file attached to a layer record, identified by ID, media type, digest and size; it carries
    no
    backend locator.
    """

    id: LayerId
    media_type: Text
    content_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    byte_length: int = Field(ge=0)
    role: Text = "data"
    # An admitted source adapter resolves this asset ID; no public backend locator.


class CollectionLayer(WireModel):
    """A layer of a collection: its schema, authority, policy and capabilities."""

    collection_id: LayerId
    id: LayerId
    name: Text
    data_kind: Text
    schema_version: Text
    data_schema: dict[str, Any]
    authority: LayerId
    policy_ref: Text
    capabilities: list[LayerId] = Field(default_factory=list, max_length=32)
    extensions: dict[str, Any] = Field(default_factory=dict)

    @field_validator("data_schema", "extensions")
    @classmethod
    def bounded_metadata(cls, value):
        """Reject schema or extensions that exceed the JSON size limits."""
        return bounded_json(value)

    @field_validator("capabilities")
    @classmethod
    def unique_capabilities(cls, value):
        """Reject duplicate capabilities."""
        if len(value) != len(set(value)):
            raise ValueError("capabilities must be unique")
        return value

    @property
    def version_id(self) -> str:
        """A content-derived identifier of this layer definition."""
        return content_id("layer", self.model_dump(mode="json"))


class LayerRecord(WireModel):
    """One record of a layer, with its source ID and revision, properties and assets."""

    collection_id: LayerId
    layer_id: LayerId
    id: LayerId
    layer_version: Text
    source_id: str = Field(min_length=1, max_length=4096)
    source_revision: Text
    properties: dict[str, Any] = Field(default_factory=dict)
    assets: list[LayerAsset] = Field(default_factory=list, max_length=64)
    extensions: dict[str, Any] = Field(default_factory=dict)

    @field_validator("properties", "extensions")
    @classmethod
    def bounded_metadata(cls, value):
        """Reject properties or extensions that exceed the JSON size limits."""
        return bounded_json(value)

    @model_validator(mode="after")
    def unique_assets(self):
        """Reject duplicate asset IDs."""
        if len({a.id for a in self.assets}) != len(self.assets):
            raise ValueError("asset IDs must be unique within a record")
        return self

    @property
    def revision_id(self) -> str:
        """A content-derived identifier of this record revision."""
        return content_id("record", self.model_dump(mode="json"))


class LayerPage(WireModel):
    """A page of layers; pass ``next_cursor`` to continue."""

    items: list[CollectionLayer] = Field(max_length=100)
    next_cursor: str | None = None


class LayerRecordPage(WireModel):
    """A page of layer records; ``partial`` is true when the source was not fully read."""

    items: list[LayerRecord] = Field(max_length=100)
    next_cursor: str | None = None
    partial: bool = False
    layer_version: Text | None = None
    source_watermark: str | int | None = None


class SourcePin(WireModel):
    """An exact reference to one record revision of a layer version, used as evidence or as a
    derivation input.
    """

    collection_id: LayerId
    layer_id: LayerId
    record_id: LayerId
    layer_version: Text
    record_revision: Text
    role: Text = "input"
    member: dict[str, Any] = Field(default_factory=dict)

    @field_validator("member")
    @classmethod
    def bounded_member(cls, value):
        """Reject member data that exceeds the JSON size limits."""
        return bounded_json(value, max_items=256)


class DependencyManifest(WireModel):
    """The pinned inputs and recipe that produced a derived output, with the output's digest."""

    inputs: list[SourcePin] = Field(min_length=1, max_length=64)
    recipe_id: Text
    output_digest: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def unique_inputs(self):
        """Reject duplicate inputs."""
        keys = [content_id("pin", pin.model_dump(mode="json")) for pin in self.inputs]
        if len(keys) != len(set(keys)):
            raise ValueError("duplicate dependency pins")
        return self

    @property
    def id(self):
        """A content-derived identifier that does not depend on input order."""
        value = self.model_dump(mode="json")
        # Role and member are part of identity, but caller enumeration order is not.
        value["inputs"] = sorted(value["inputs"], key=lambda x: content_id("pin", x))
        return content_id("dependencies", value)


class OntologyConcept(WireModel):
    """A named concept with a description and synonyms."""

    id: LayerId
    name: Text
    description: str = Field(default="", max_length=4096)
    synonyms: list[Text] = Field(default_factory=list, max_length=32)


class PropertyMapping(WireModel):
    """Maps a concept property to a field of a layer version, with its unit, CRS and time basis."""

    concept_id: LayerId
    property_id: LayerId
    collection_id: LayerId
    layer_id: LayerId
    layer_version: Text
    field: str = Field(min_length=1, max_length=1024)
    unit: Text | None = None
    crs: Text | None = None
    time_basis: Text | None = None


class OntologyRelationship(WireModel):
    """A relation between two concepts (or their properties): ``eq``, ``intersects``, ``within`` or
    ``contains``.
    """

    id: LayerId
    source_concept: LayerId
    target_concept: LayerId
    source_property: LayerId | None = None
    target_property: LayerId | None = None
    predicate: Literal["eq", "intersects", "within", "contains"] = "eq"
    description: str = Field(default="", max_length=4096)


class OntologyDocument(WireModel):
    """An ontology: concepts, property mappings and relationships."""

    name: Text
    concepts: list[OntologyConcept] = Field(min_length=1, max_length=128)
    mappings: list[PropertyMapping] = Field(default_factory=list, max_length=512)
    relationships: list[OntologyRelationship] = Field(default_factory=list, max_length=128)
    provenance: dict[str, Any] = Field(default_factory=dict)

    @field_validator("provenance")
    @classmethod
    def bounded_provenance(cls, value):
        """Reject provenance that exceeds the JSON size limits."""
        return bounded_json(value, max_items=256)

    @model_validator(mode="after")
    def consistent_references(self):
        """Reject references to unknown concepts and duplicate mappings."""
        concepts = {c.id for c in self.concepts}
        if len(concepts) != len(self.concepts):
            raise ValueError("concept IDs must be unique")
        if any(m.concept_id not in concepts for m in self.mappings):
            raise ValueError("mapping references an unknown concept")
        if len({r.id for r in self.relationships}) != len(self.relationships):
            raise ValueError("relationship IDs must be unique")
        if any(
            r.source_concept not in concepts or r.target_concept not in concepts
            for r in self.relationships
        ):
            raise ValueError("relationship references an unknown concept")
        keys = [(m.concept_id, m.property_id, m.collection_id, m.layer_id) for m in self.mappings]
        if len(keys) != len(set(keys)):
            raise ValueError("ambiguous duplicate property mapping")
        return self

    @property
    def version_id(self):
        """A content-derived identifier of this ontology version."""
        return content_id("ontology", self.model_dump(mode="json"))


class OntologyView(WireModel):
    """A stored ontology version with its status and reviewer."""

    version_id: Text
    status: Text
    document: OntologyDocument
    reviewed_by: Text | None = None


class ConceptPredicate(WireModel):
    """A condition on a concept property: ``eq``, ``in``, ``gte``, ``lte`` or ``exists``."""

    property_id: LayerId
    op: str = Field(pattern=r"^(eq|in|gte|lte|exists)$")
    value: Any
    unit: Text | None = None

    @field_validator("value")
    @classmethod
    def bounded_value(cls, value):
        """Reject values that exceed the JSON size limits."""
        return bounded_json(value, max_items=128)


class OntologyPage(WireModel):
    """A page of ontology versions; pass ``next_cursor`` to continue."""

    items: list[OntologyView] = Field(max_length=100)
    next_cursor: Text | None = None


class SemanticQuery(WireModel):
    """A concept query against an ontology version, with predicates, optional spatial, temporal,
    lexical, related and vector conditions, and scan and time limits.
    """

    ontology_version: Text
    concept: Text
    predicates: list[ConceptPredicate] = Field(default_factory=list, max_length=16)
    max_records: int = Field(default=1000, ge=1, le=1000)
    limit: int = Field(default=20, ge=1, le=100)
    require_complete: bool = False
    spatial: SpatialCondition | None = None
    temporal: TemporalCondition | None = None
    lexical: LexicalCondition | None = None
    related: list[RelatedCondition] = Field(default_factory=list, max_length=4)
    source_snapshot_id: Text | None = None
    require_current: bool = False
    max_join_pairs: int = Field(default=10000, ge=1, le=100000)
    max_seconds: float = Field(default=10, ge=0.01, le=30)
    vector: LayerVectorQuery | None = None


class SemanticResult(WireModel):
    """Evidence records for a semantic query, the source pins behind them, and whether the scan was
    ``partial`` or ``truncated``.
    """

    ontology_version: Text
    plan_id: Text
    evidence: list[LayerRecord] = Field(max_length=100)
    source_pins: list[SourcePin] = Field(max_length=100)
    scanned: int
    partial: bool
    truncated: bool
    warnings: list[Text]
    source_snapshot_id: Text | None = None
    historical: bool = False
    related_evidence: list[LayerRecord] = Field(default_factory=list, max_length=400)
    joins: list[SemanticJoin] = Field(default_factory=list, max_length=400)
    channel_scores: dict[str, dict[str, float]] = Field(default_factory=dict, max_length=100)
    coverage: dict[str, int] = Field(default_factory=dict)


class LayersClient:
    """Collections, layers, ontologies, snapshots and derived outputs.

    Every method raises ``ServicesClientError`` subclasses on transport or HTTP failure.

    Args:
        transport: Shared ``HttpTransport``.
    """

    def __init__(self, transport):
        self.transport = transport

    def _get(self, path, model, **params):
        return self.transport.request_json("GET", path, model, operation="layers", params=params)

    @staticmethod
    def _base(collection_id, layer_id=None):
        from urllib.parse import quote

        base = "/v1/catalog/collections/" + quote(collection_id, safe="") + "/layers"
        return base + "/" + quote(layer_id, safe="") if layer_id else base

    def create_collection(self, body: CollectionCreate):
        """Create a collection (``POST /v1/catalog/collections``).

        Args:
            body: Collection ID, name and description.

        Returns:
            The ``CollectionView``.

        Raises:
            ServicesConflictError: If the collection already exists.
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        return self.transport.request_json(
            "POST",
            "/v1/catalog/collections",
            CollectionView,
            operation="layers",
            json=body.model_dump(mode="json"),
        )

    def collections(self, *, after="", limit=100):
        """List collections (``GET /v1/collection-descriptors``).

        Args:
            after: Cursor from the previous page.
            limit: Page size.

        Returns:
            A ``CollectionPage``.

        Raises:
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        return self._get("/v1/collection-descriptors", CollectionPage, after=after, limit=limit)

    def register(self, body: LayerRegistration):
        """Register a layer (``POST /v1/catalog/collections/{collection_id}/layers``).

        Args:
            body: Layer descriptor and adapter.

        Returns:
            The registered ``CollectionLayer``.

        Raises:
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        return self.transport.request_json(
            "POST",
            self._base(body.descriptor.collection_id),
            CollectionLayer,
            operation="layers",
            json=body.model_dump(mode="json"),
        )

    def ingest(self, collection_id, layer_id, body: LayerRecordBatch):
        """Write records to a layer
        (``/v1/catalog/collections/{collection_id}/layers/{layer_id}/records``, ``POST``).

        Args:
            collection_id: Collection ID.
            layer_id: Layer ID.
            body: Records and optional expected watermark.

        Returns:
            The ``LayerWriteReceipt``.

        Raises:
            ServicesConflictError: If ``expected_watermark`` is stale.
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        return self.transport.request_json(
            "POST",
            self._base(collection_id, layer_id) + "/records",
            LayerWriteReceipt,
            operation="layers",
            json=body.model_dump(mode="json"),
        )

    def changes(self, collection_id, layer_id, *, after=0, limit=100):
        """Read a layer's change feed
        (``/v1/catalog/collections/{collection_id}/layers/{layer_id}/changes``).

        Args:
            collection_id: Collection ID.
            layer_id: Layer ID.
            after: Sequence to read after.
            limit: Page size.

        Returns:
            The ``LayerChanges``.

        Raises:
            ServicesNotFoundError: If the collection, layer or record does not exist.
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        return self._get(
            self._base(collection_id, layer_id) + "/changes", LayerChanges, after=after, limit=limit
        )

    def propose(self, body: OntologyDocument):
        """Propose an ontology version (``POST /v1/ontology/versions``).

        Args:
            body: The ontology document.

        Returns:
            The ``OntologyView``.

        Raises:
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        return self.transport.request_json(
            "POST",
            "/v1/ontology/versions",
            OntologyView,
            operation="layers",
            json=body.model_dump(mode="json"),
        )

    def publish(self, version_id):
        """Publish a proposed ontology version (``POST
        /v1/ontology/versions/{version_id}/publish``).

        Args:
            version_id: Version to publish.

        Returns:
            The ``OntologyView``.

        Raises:
            ServicesNotFoundError: If the version does not exist.
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        from urllib.parse import quote

        return self.transport.request_json(
            "POST",
            "/v1/ontology/versions/" + quote(version_id, safe="") + "/publish",
            OntologyView,
            operation="layers",
        )

    def snapshot(self, body: LayerSnapshotRequest):
        """Pin the current state of some layers (``POST /v1/layer-snapshots``).

        Args:
            body: Layers and limits.

        Returns:
            The ``LayerSnapshotView``.

        Raises:
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        return self.transport.request_json(
            "POST",
            "/v1/layer-snapshots",
            LayerSnapshotView,
            operation="layers",
            json=body.model_dump(mode="json"),
        )

    def get_snapshot(self, snapshot_id, *, require_current=False):
        """Read a snapshot (``GET /v1/layer-snapshots/{snapshot_id}``).

        Args:
            snapshot_id: Snapshot ID.
            require_current: Fail unless the snapshot still matches the live layers.

        Returns:
            The ``LayerSnapshotView``.

        Raises:
            ServicesNotFoundError: If the snapshot does not exist.
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        from urllib.parse import quote

        return self._get(
            "/v1/layer-snapshots/" + quote(snapshot_id, safe=""),
            LayerSnapshotView,
            require_current=require_current,
        )

    def register_derived(self, body: DerivedOutputRegistration):
        """Register a derived output (``POST /v1/derived-outputs``).

        Args:
            body: The output and the manifest of its inputs.

        Returns:
            The ``DerivedOutputView``.

        Raises:
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        return self.transport.request_json(
            "POST",
            "/v1/derived-outputs",
            DerivedOutputView,
            operation="layers",
            json=body.model_dump(mode="json"),
        )

    def derived(self, output_id):
        """Read a derived output (``GET /v1/derived-outputs/{output_id}``).

        Args:
            output_id: Output ID.

        Returns:
            The ``DerivedOutputView``.

        Raises:
            ServicesNotFoundError: If the output does not exist.
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        from urllib.parse import quote

        return self._get("/v1/derived-outputs/" + quote(output_id, safe=""), DerivedOutputView)

    def _asset_path(self, collection_id, layer_id, record_id, asset_id):
        from urllib.parse import quote

        return (
            self._base(collection_id, layer_id)
            + "/records/"
            + quote(record_id, safe="")
            + "/assets/"
            + quote(asset_id, safe="")
        )

    def upload_asset(self, collection_id, layer_id, record_id, asset_id, body: LayerAssetUpload):
        """Upload an asset of a record
        (``/v1/catalog/collections/{collection_id}/layers/{layer_id}/rec
        ords/{record_id}/assets/{asset_id}``, ``POST``).

        Args:
            collection_id: Collection ID.
            layer_id: Layer ID.
            record_id: Record ID.
            asset_id: Asset ID.
            body: Base64 content.

        Returns:
            The ``LayerAssetReceipt``.

        Raises:
            ServicesNotFoundError: If the collection, layer or record does not exist.
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        return self.transport.request_json(
            "POST",
            self._asset_path(collection_id, layer_id, record_id, asset_id),
            LayerAssetReceipt,
            operation="layers",
            json=body.model_dump(mode="json"),
        )

    def window(self, collection_id, layer_id, record_id, asset_id, body: LayerRasterWindow):
        """Read a pixel window of a raster asset
        (``/v1/catalog/collections/{collection_id}/layers/{lay
        er_id}/records/{record_id}/assets/{asset_id}/window``, ``POST``).

        Args:
            collection_id: Collection ID.
            layer_id: Layer ID.
            record_id: Record ID.
            asset_id: Asset ID.
            body: Window and bands.

        Returns:
            The ``LayerRasterResult``.

        Raises:
            ServicesNotFoundError: If the collection, layer or record does not exist.
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        return self.transport.request_json(
            "POST",
            self._asset_path(collection_id, layer_id, record_id, asset_id) + "/window",
            LayerRasterResult,
            operation="layers",
            json=body.model_dump(mode="json"),
        )

    def read_asset(self, pin: SourcePin, asset: LayerAsset):
        """Download an asset's bytes at the exact revision a pin names
        (``/v1/catalog/collections/{coll
        ection_id}/layers/{layer_id}/records/{record_id}/assets/{asset_id}``).

        Args:
            pin: The source pin naming the record and revisions.
            asset: The asset descriptor; its size and digest are verified.

        Returns:
            The asset content.

        Raises:
            ValueError: If the asset is larger than 4 MiB.
            ServicesProtocolError: If the bytes, digest or record revision do not match.
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        from .errors import ServicesProtocolError

        if asset.byte_length > 4 * 1024 * 1024:
            raise ValueError("source asset exceeds the bounded import contract")
        response = self.transport.request(
            "GET",
            self._asset_path(pin.collection_id, pin.layer_id, pin.record_id, asset.id),
            params={"record_revision": pin.record_revision, "layer_version": pin.layer_version},
            operation="layers",
        )
        content = response.content
        if (
            len(content) != asset.byte_length
            or hashlib.sha256(content).hexdigest() != asset.content_digest
            or response.headers.get("X-GeoNemo-Record-Revision") != pin.record_revision
        ):
            raise ServicesProtocolError(
                "Layer asset bytes do not match the exact source contract", operation="layers"
            )
        return content

    def bind_corpus(self, body: LayerCorpusBinding):
        """Bind a layer to a retrieval corpus (``POST /v1/layer-corpus-bindings``).

        Args:
            body: The binding.

        Returns:
            The ``LayerBindingView``.

        Raises:
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        return self.transport.request_json(
            "POST",
            "/v1/layer-corpus-bindings",
            LayerBindingView,
            operation="layers",
            json=body.model_dump(mode="json"),
        )

    def list(self, collection_id, *, after="", limit=100):
        """List a collection's layers (``GET /v1/catalog/collections/{collection_id}/layers``).

        Args:
            collection_id: Collection ID.
            after: Cursor from the previous page.
            limit: Page size.

        Returns:
            A ``LayerPage``.

        Raises:
            ServicesNotFoundError: If the collection, layer or record does not exist.
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        return self._get(self._base(collection_id), LayerPage, after=after, limit=limit)

    def get(self, collection_id, layer_id):
        """Read a layer (``/v1/catalog/collections/{collection_id}/layers/{layer_id}``).

        Args:
            collection_id: Collection ID.
            layer_id: Layer ID.

        Returns:
            The ``CollectionLayer``.

        Raises:
            ServicesNotFoundError: If the collection, layer or record does not exist.
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        return self._get(self._base(collection_id, layer_id), CollectionLayer)

    def records(self, collection_id, layer_id, *, after="", limit=100):
        """List a layer's records
        (``/v1/catalog/collections/{collection_id}/layers/{layer_id}/records``).

        Args:
            collection_id: Collection ID.
            layer_id: Layer ID.
            after: Cursor from the previous page.
            limit: Page size.

        Returns:
            A ``LayerRecordPage``.

        Raises:
            ServicesNotFoundError: If the collection, layer or record does not exist.
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        return self._get(
            self._base(collection_id, layer_id) + "/records",
            LayerRecordPage,
            after=after,
            limit=limit,
        )

    def read(self, collection_id, layer_id, record_id, *, revision_id=None, layer_version=None):
        """Read one layer record
        (``/v1/catalog/collections/{collection_id}/layers/{layer_id}/records/{record_id}``).

        Args:
            collection_id: Collection ID.
            layer_id: Layer ID.
            record_id: Record ID.
            revision_id: Read this revision instead of the latest.
            layer_version: Read under this layer version.

        Returns:
            The ``LayerRecord``.

        Raises:
            ServicesNotFoundError: If the collection, layer or record does not exist.
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        from urllib.parse import quote

        params = {
            k: v
            for k, v in {"revision_id": revision_id, "layer_version": layer_version}.items()
            if v is not None
        }
        return self._get(
            self._base(collection_id, layer_id) + "/records/" + quote(record_id, safe=""),
            LayerRecord,
            **params,
        )

    def ontologies(self, *, after="", limit=20):
        """List ontology versions (``GET /v1/ontology/versions``).

        Args:
            after: Cursor from the previous page.
            limit: Page size.

        Returns:
            An ``OntologyPage``.

        Raises:
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        return self._get("/v1/ontology/versions", OntologyPage, after=after, limit=limit)

    def ontology(self, version_id):
        """Read an ontology version (``GET /v1/ontology/versions/{version_id}``).

        Args:
            version_id: Version ID.

        Returns:
            The ``OntologyView``.

        Raises:
            ServicesNotFoundError: If the version does not exist.
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        from urllib.parse import quote

        return self._get("/v1/ontology/versions/" + quote(version_id, safe=""), OntologyView)

    def search(self, query: SemanticQuery):
        """Run a semantic query over layers (``POST /v1/ontology/search``).

        Args:
            query: The query.

        Returns:
            The ``SemanticResult``.

        Raises:
            ServicesClientError: On transport or HTTP failure, or an invalid response.
        """
        return self.transport.request_json(
            "POST",
            "/v1/ontology/search",
            SemanticResult,
            operation="layers",
            json=query.model_dump(mode="json"),
        )


class CollectionCreate(WireModel):
    """Request to create a collection."""

    id: LayerId
    name: Text
    description: str = Field(default="", max_length=4096)


class CollectionView(CollectionCreate):
    """A collection with its owner."""

    owner_id: Text


class CollectionPage(WireModel):
    """A page of collections; pass ``next_cursor`` to continue."""

    items: list[CollectionView] = Field(max_length=100)
    next_cursor: str | None = None


class LayerRegistration(WireModel):
    """Request to register a layer descriptor with an adapter."""

    descriptor: CollectionLayer
    adapter_id: LayerId = "collection-import"


class LayerRecordBatch(WireModel):
    """Up to 100 records to write; ``expected_watermark`` guards against concurrent writers."""

    items: list[LayerRecord] = Field(min_length=1, max_length=100)
    expected_watermark: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def unique_records(self):
        """Reject duplicate record IDs."""
        if len({item.id for item in self.items}) != len(self.items):
            raise ValueError("batch record IDs must be unique")
        if len(self.model_dump_json().encode()) > 6 * 1024 * 1024:
            raise ValueError("record batch exceeds byte budget")
        return self


class LayerWriteReceipt(WireModel):
    """Result of a write: the new watermark and the revision of each record."""

    collection_id: LayerId
    layer_id: LayerId
    watermark: int
    revisions: dict[str, Text] = Field(max_length=100)


class LayerChange(WireModel):
    """One change in a layer's change feed."""

    sequence: int
    record_id: LayerId
    revision_id: Text
    revoked: bool


class LayerChanges(WireModel):
    """A page of layer changes and the current watermark."""

    items: list[LayerChange] = Field(max_length=100)
    watermark: int
    next_cursor: int | None = None


class LayerAssetUpload(WireModel):
    """Asset content, base64-encoded (at most 6 MiB)."""

    content_base64: str = Field(max_length=6 * 1024 * 1024)


class LayerAssetReceipt(WireModel):
    """Digest, size and record revision of an uploaded asset."""

    asset_id: LayerId
    content_digest: str
    byte_length: int
    record_revision: Text


class LayerRasterWindow(WireModel):
    """A pixel window (at most 512 by 512) and band selection of a raster asset."""

    record_revision: Text | None = None
    layer_version: Text | None = None
    row: int = Field(ge=0)
    column: int = Field(ge=0)
    width: int = Field(ge=1, le=512)
    height: int = Field(ge=1, le=512)
    bands: list[int] = Field(default_factory=lambda: [1], min_length=1, max_length=16)

    @model_validator(mode="after")
    def bounded_components(self):
        """Require unique positive bands and at most 1,048,576 values."""
        if len(set(self.bands)) != len(self.bands) or any(b < 1 for b in self.bands):
            raise ValueError("bands must be unique positive indices")
        if self.width * self.height * len(self.bands) > 1_048_576:
            raise ValueError("raster window exceeds component budget")
        return self


class LayerRasterResult(WireModel):
    """Pixel values of a raster window with its dtype, CRS and transform."""

    record_revision: Text
    asset_id: LayerId
    content_digest: str
    width: int
    height: int
    bands: list[int]
    dtype: str
    crs: str | None
    transform: list[float] = Field(min_length=6, max_length=6)
    values: list[list[list[float | None]]]


class LayerSelection(WireModel):
    """A layer chosen by collection and layer ID."""

    collection_id: LayerId
    layer_id: LayerId


class LayerSnapshotRequest(WireModel):
    """Request to pin the current state of up to 16 layers."""

    layers: list[LayerSelection] = Field(min_length=1, max_length=16)
    max_records: int = Field(default=1000, ge=1, le=1000)
    require_retained_history: bool = True
    max_asset_bytes: int = Field(default=64 * 1024 * 1024, ge=0, le=256 * 1024 * 1024)

    @model_validator(mode="after")
    def unique_layers(self):
        """Reject duplicate layers."""
        keys = [(x.collection_id, x.layer_id) for x in self.layers]
        if len(keys) != len(set(keys)):
            raise ValueError("snapshot layers must be unique")
        return self


class SnapshotLayer(LayerSelection):
    """A layer in a snapshot, with its version and watermark."""

    layer_version: Text
    watermark: str | int
    retains_revisions: bool


class LayerSnapshot(WireModel):
    """The pinned layers and sources of a snapshot."""

    layers: list[SnapshotLayer] = Field(min_length=1, max_length=16)
    sources: list[SourcePin] = Field(max_length=1000)
    retained_history: bool
    derived_outputs: list[Text] = Field(default_factory=list, max_length=1024)
    asset_bytes: int = Field(default=0, ge=0, le=256 * 1024 * 1024)

    @property
    def id(self):
        """A content-derived identifier of the snapshot."""
        return content_id("layer-snapshot", self.model_dump(mode="json"))


class LayerSnapshotView(WireModel):
    """A stored snapshot and its ID."""

    id: Text
    manifest: LayerSnapshot


class DerivedOutputRegistration(WireModel):
    """Request to register a derived output with the manifest of its inputs."""

    output: SourcePin
    manifest: DependencyManifest


class DerivedOutputView(WireModel):
    """A registered derived output and its state; its provenance is declared by the producer."""

    id: Text
    registration: DerivedOutputRegistration
    state: Text
    reason: Text | None = None
    provenance_level: Literal["producer_declared"] = "producer_declared"


class SpatialCondition(WireModel):
    """A geometry condition (``intersects``, ``within`` or ``contains``) on a property, in a given
    CRS.
    """

    property_id: LayerId
    relation: Literal["intersects", "within", "contains"] = "intersects"
    crs: Text
    geometry: dict[str, Any]

    @field_validator("geometry")
    @classmethod
    def bounded_geometry(cls, value):
        """Reject geometry that exceeds the JSON size limits."""
        return bounded_json(value, max_items=4096)


class TemporalCondition(WireModel):
    """A time interval condition on a property; start and end must include a timezone."""

    property_id: LayerId
    time_basis: Text
    start: datetime | None = None
    end: datetime | None = None

    @model_validator(mode="after")
    def aware_interval(self):
        """Reject start or end values without a timezone."""
        if self.start is None and self.end is None:
            raise ValueError("temporal condition needs a bound")
        for key in ("start", "end"):
            value = getattr(self, key)
            if value is not None:
                if value.tzinfo is None:
                    raise ValueError("temporal bounds require timezones")
                object.__setattr__(self, key, value.astimezone(UTC))
        if self.start is not None and self.end is not None and self.start > self.end:
            raise ValueError("temporal bounds are reversed")
        return self


class LexicalCondition(WireModel):
    """A text condition on a property: all or any of the words in ``text``."""

    property_id: LayerId
    text: str = Field(min_length=1, max_length=1024)
    mode: Literal["all", "any"] = "all"

    @field_validator("text")
    @classmethod
    def bounded_terms(cls, value):
        """Require one to 64 words."""
        import re

        terms = re.findall(r"\w+", value)
        if not 1 <= len(terms) <= 64:
            raise ValueError("lexical query requires one to 64 terms")
        return value


class RelatedCondition(WireModel):
    """Conditions on records joined to the main concept by a relationship."""

    relationship_id: LayerId
    predicates: list[ConceptPredicate] = Field(default_factory=list, max_length=16)
    spatial: SpatialCondition | None = None
    temporal: TemporalCondition | None = None
    lexical: LexicalCondition | None = None


class SemanticJoin(WireModel):
    """A pair of source pins joined by a relationship."""

    relationship_id: LayerId
    source: SourcePin
    target: SourcePin


class LayerContentSelection(WireModel):
    """Which content of a layer record to bind: the record, a text field, an asset or a raster
    window.
    """

    kind: Literal["record", "text", "asset", "raster_window"] = "record"
    field: str | None = Field(default=None, min_length=1, max_length=1024)
    asset_id: LayerId | None = None
    window: LayerRasterWindow | None = None

    @model_validator(mode="after")
    def consistent_selection(self):
        """Require ``field`` only for ``text``, ``asset_id`` for ``asset`` and ``raster_window``,
        and
        ``window`` only for ``raster_window``.
        """
        if (self.field is not None) != (self.kind == "text"):
            raise ValueError("only text selection requires a field")
        if (self.asset_id is not None) != (self.kind in {"asset", "raster_window"}):
            raise ValueError("native content requires an asset ID")
        if (self.window is not None) != (self.kind == "raster_window"):
            raise ValueError("raster selection requires an explicit window")
        if self.window and (self.window.record_revision or self.window.layer_version):
            raise ValueError("source pin supplies the historical revision")
        return self


class LayerCorpusBinding(WireModel):
    """Binds a layer to a retrieval corpus, with the content selection and embedding profile."""

    corpus_id: LayerId
    collection_id: LayerId
    layer_id: LayerId
    selection: LayerContentSelection = Field(default_factory=LayerContentSelection)
    profile_id: Text
    source_snapshot_id: Text | None = None
    max_records: int = Field(default=1000, ge=1, le=1000)


class LayerVectorQuery(WireModel):
    """Vector queries against a retrieval corpus, used as a condition of a semantic query."""

    corpus_id: LayerId
    profile_id: Text
    queries: dict[Text, list[float]] = Field(min_length=1, max_length=8)
    snapshot_id: Text | None = None
    max_candidates: int = Field(default=500, ge=1, le=500)

    @field_validator("queries")
    @classmethod
    def bounded_vectors(cls, value):
        """Require finite vectors of 1 to 16,384 components."""
        import math

        if any(
            not 1 <= len(v) <= 16384 or any(not math.isfinite(x) for x in v) for v in value.values()
        ):
            raise ValueError("vectors must be bounded and finite")
        return value


class LayerBindingView(WireModel):
    """A stored corpus binding with the layer version, source IDs and watermark."""

    binding: LayerCorpusBinding
    layer_version: Text
    source_ids: list[Text] = Field(max_length=1000)
    watermark: str | int


SemanticQuery.model_rebuild()
SemanticResult.model_rebuild()

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in localhost API qualification with new task-owned synthetic collection data.

GEONEMO_TEST_TOKEN must name a dev API token with services:read, tools:execute and
ontology:publish. This never publishes canonical GKB content or invokes a provider.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import time
import uuid
from pathlib import Path
from urllib.parse import urlsplit

import httpx
import numpy as np
from rasterio.io import MemoryFile
from rasterio.transform import from_origin

from geonemo.client import GeoNeMoClient
from geonemo.client.layers import (
    CollectionCreate,
    CollectionLayer,
    LayerAsset,
    LayerAssetUpload,
    LayerRasterWindow,
    LayerRecord,
    LayerRecordBatch,
    LayerRegistration,
    LayerSelection,
    LayerSnapshotRequest,
    LexicalCondition,
    OntologyConcept,
    OntologyDocument,
    OntologyRelationship,
    PropertyMapping,
    RelatedCondition,
    SemanticQuery,
    SourcePin,
    SpatialCondition,
    TemporalCondition,
)


def qualify(origin, token):
    if urlsplit(origin).hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("development qualification requires an explicit localhost endpoint")
    origin = origin.rstrip("/")
    collection = "qualification-" + uuid.uuid4().hex[:12]
    # Targets are declared before executing. These are bounded fixture targets,
    # not production throughput or relevance claims.
    target_seconds, target_scan = 5.0, 100
    started = time.monotonic()
    with GeoNeMoClient(origin, token=token) as sdk:
        sdk.layers.create_collection(CollectionCreate(id=collection, name="Layer qualification"))
        props = {
            "scene": {"type": "string"},
            "geometry": {"type": "object", "x-geonemo-crs": "EPSG:4326"},
            "acquired_at": {"type": "string", "format": "date-time"},
            "text": {"type": "string"},
            "value": {"type": "number"},
        }
        image = CollectionLayer(
            collection_id=collection,
            id="imagery",
            name="Synthetic image",
            data_kind="geotiff",
            schema_version="v1",
            data_schema={"type": "object", "properties": props},
            authority="collection-import",
            policy_ref="collection",
            capabilities=[
                "enumerate",
                "exact_read",
                "attribute_query",
                "spatial_query",
                "temporal_query",
                "lexical_query",
                "asset_read",
                "raster_window",
            ],
        )
        image = sdk.layers.register(LayerRegistration(descriptor=image))
        with MemoryFile() as memory:
            with memory.open(
                driver="GTiff",
                width=4,
                height=4,
                count=1,
                dtype="float32",
                crs="EPSG:4326",
                transform=from_origin(10, 20, 0.01, 0.01),
                nodata=-9999,
            ) as raster:
                raster.write(np.arange(16, dtype=np.float32).reshape(1, 4, 4))
            tiff = memory.read()
        asset = LayerAsset(
            id="native",
            media_type="image/tiff",
            content_digest=hashlib.sha256(tiff).hexdigest(),
            byte_length=len(tiff),
        )
        row = LayerRecord(
            collection_id=collection,
            layer_id=image.id,
            id="scene-1",
            layer_version=image.version_id,
            source_id="fixture/scene-1",
            source_revision="v1",
            properties={
                "scene": "scene-1",
                "value": 4,
                "geometry": {"type": "Point", "coordinates": [10, 20]},
                "acquired_at": "2026-10-01T00:00:00Z",
                "text": "cargo vessel",
            },
            assets=[asset],
        )
        sdk.layers.ingest(collection, image.id, LayerRecordBatch(items=[row]))
        sdk.layers.upload_asset(
            collection,
            image.id,
            row.id,
            asset.id,
            LayerAssetUpload(content_base64=base64.b64encode(tiff).decode()),
        )
        pin = SourcePin(
            collection_id=collection,
            layer_id=image.id,
            record_id=row.id,
            layer_version=image.version_id,
            record_revision=row.revision_id,
        )
        assert sdk.layers.read_asset(pin, asset) == tiff
        window = sdk.layers.window(
            collection,
            image.id,
            row.id,
            asset.id,
            LayerRasterWindow(row=1, column=1, width=2, height=2),
        ).model_dump(mode="json")
        assert window["values"] == [[[5, 6], [9, 10]]] and window["crs"] == "EPSG:4326"
        mappings = [
            PropertyMapping(
                concept_id="scene",
                property_id=name,
                collection_id=collection,
                layer_id="imagery",
                layer_version=image.version_id,
                field=name,
                crs="EPSG:4326" if name == "geometry" else None,
                time_basis="acquisition" if name == "acquired_at" else None,
            )
            for name in props
        ]
        # The unfamiliar layer has its own schema and record shape; only the mapped
        # "scene" field is shared, so discovery cannot ride on the imagery descriptor.
        spectrometer = {
            "type": "object",
            "properties": {
                "scene": {"type": "string"},
                "wavelength_nm": {"type": "number"},
                "reflectance": {"type": "array", "items": {"type": "number"}},
            },
            "required": ["scene", "wavelength_nm", "reflectance"],
            "additionalProperties": False,
        }
        spectrum = {"scene": "scene-1", "wavelength_nm": 865.0, "reflectance": [0.12, 0.31]}
        extra = []
        for kind in ("gis-features", "tabular", "unfamiliar-spectrometer"):
            unfamiliar = kind == "unfamiliar-spectrometer"
            layer = image.model_copy(
                update={
                    "id": kind,
                    "name": kind,
                    "data_kind": kind,
                    "capabilities": ["enumerate", "exact_read", "attribute_query"],
                }
                | ({"data_schema": spectrometer} if unfamiliar else {})
            )
            layer = sdk.layers.register(LayerRegistration(descriptor=layer))
            item = row.model_copy(
                update={
                    "layer_id": kind,
                    "layer_version": layer.version_id,
                    "assets": [],
                }
                | ({"properties": spectrum} if unfamiliar else {})
            )
            sdk.layers.ingest(collection, kind, LayerRecordBatch(items=[item]))
            extra.append(layer)
            mappings.append(
                PropertyMapping(
                    concept_id="support",
                    property_id="scene",
                    collection_id=collection,
                    layer_id=kind,
                    layer_version=layer.version_id,
                    field="scene",
                )
            )
        document = OntologyDocument(
            name="Qualification concepts",
            concepts=[
                OntologyConcept(id="scene", name="Scene"),
                OntologyConcept(id="support", name="Support"),
            ],
            mappings=mappings,
            relationships=[
                OntologyRelationship(
                    id="supports",
                    source_concept="scene",
                    target_concept="support",
                    source_property="scene",
                    target_property="scene",
                )
            ],
        )
        sdk.layers.propose(document)
        sdk.layers.publish(document.version_id)
        query = SemanticQuery(
            ontology_version=document.version_id,
            concept="Scene",
            require_complete=True,
            spatial=SpatialCondition(
                property_id="geometry",
                crs="EPSG:4326",
                geometry={"type": "Point", "coordinates": [10, 20]},
            ),
            temporal=TemporalCondition(
                property_id="acquired_at", time_basis="acquisition", start="2026-10-01T00:00:00Z"
            ),
            lexical=LexicalCondition(property_id="text", text="cargo"),
            related=[RelatedCondition(relationship_id="supports")],
        )
        query_start = time.monotonic()
        result = sdk.layers.search(query)
        query_seconds = time.monotonic() - query_start
        assert [r.id for r in result.evidence] == ["scene-1"] and len(result.joins) == 1
        assert (
            not result.partial and result.scanned <= target_scan and query_seconds <= target_seconds
        )
        # Joins are existential (one supporting pair per root), so prove each
        # unembedded layer, including the unfamiliar one, is discoverable directly.
        support = sdk.layers.search(
            SemanticQuery(
                ontology_version=document.version_id, concept="Support", require_complete=True
            )
        )
        discovered = {r.layer_id: r for r in support.evidence}
        assert not support.partial and sorted(discovered) == sorted(item.id for item in extra)
        assert discovered["unfamiliar-spectrometer"].properties == spectrum
        snap = sdk.layers.snapshot(
            LayerSnapshotRequest(
                layers=[
                    LayerSelection(collection_id=collection, layer_id=item.id)
                    for item in [image, *extra]
                ]
            )
        )
        changed = row.model_copy(
            update={
                "source_revision": "v2",
                "properties": row.properties | {"text": "fishing vessel"},
            }
        )
        sdk.layers.ingest(collection, "imagery", LayerRecordBatch(items=[changed]))
        assert sdk.layers.search(query).evidence == []
        replay = sdk.layers.search(query.model_copy(update={"source_snapshot_id": snap.id}))
        assert replay.historical and replay.evidence[0] == row
        assert sdk.layers.read_asset(pin, asset) == tiff
        denial = httpx.get(origin + f"/v1/catalog/collections/{collection}/layers")
        assert denial.status_code == 401
        return {
            "collection": collection,
            "ontology_version": document.version_id,
            "source_snapshot_id": snap.id,
            "native_bytes": len(tiff),
            "native_window": window["values"],
            "query_seconds": round(query_seconds, 3),
            "query_target_seconds": target_seconds,
            "scanned": result.scanned,
            "scan_target": target_scan,
            "evidence": len(result.evidence),
            "joins": len(result.joins),
            "historical_replay": True,
            "unembedded_layers": len(discovered),
            "anonymous_status": denial.status_code,
            "total_seconds": round(time.monotonic() - started, 3),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--origin", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    proof = qualify(args.origin, os.environ["GEONEMO_TEST_TOKEN"])
    args.output.write_text(json.dumps(proof, indent=2) + "\n")
    print(json.dumps(proof, indent=2))

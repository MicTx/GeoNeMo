# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generic layer and reviewed semantic reads within the existing service boundary."""

from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, Request, Response

from geonemo.client.layers import (
    CollectionCreate,
    CollectionLayer,
    CollectionPage,
    CollectionView,
    DerivedOutputRegistration,
    DerivedOutputView,
    LayerAssetReceipt,
    LayerAssetUpload,
    LayerBindingView,
    LayerChanges,
    LayerCorpusBinding,
    LayerId,
    LayerPage,
    LayerRasterResult,
    LayerRasterWindow,
    LayerRecord,
    LayerRecordBatch,
    LayerRecordPage,
    LayerRegistration,
    LayerSnapshotRequest,
    LayerSnapshotView,
    LayerWriteReceipt,
    OntologyDocument,
    OntologyPage,
    OntologyView,
    SemanticQuery,
    SemanticResult,
)

from ..collection_layers.contracts import LayerError
from ..embedding_retrieval.contracts import RetrievalError

router = APIRouter(tags=["collection-layers"])
Cursor = Annotated[str, Query(max_length=1024, pattern=r"^[A-Za-z0-9_.-]*$")]


def configured(request, name):
    service = getattr(request.app.state.runtime, name, None)
    if service is None:
        raise HTTPException(
            503, {"code": "DISABLED_CAPABILITY", "message": "layer capability is not configured"}
        )
    return service


def invoke(operation, *args, **kwargs):
    try:
        return operation(*args, **kwargs)
    except (LayerError, RetrievalError) as exc:
        status = {
            "NOT_FOUND": 404,
            "CONFLICT": 409,
            "FORBIDDEN": 403,
            "STALE_SOURCE": 409,
            "STALE_MAPPING": 409,
            "INCOMPLETE_QUERY": 409,
            "INCOMPLETE_SNAPSHOT": 409,
            "DISABLED_CAPABILITY": 503,
            "SOURCE_UNAVAILABLE": 503,
        }.get(exc.code, 422)
        raise HTTPException(status, {"code": exc.code, "message": str(exc)}) from None
    except ValueError:
        raise HTTPException(
            422, {"code": "INVALID_CONTRACT", "message": "invalid layer query"}
        ) from None


@router.get(
    "/v1/catalog/collections/{collection_id}/layers",
    response_model=LayerPage,
    summary="List layers",
)
def layers(
    collection_id: LayerId,
    request: Request,
    after: Cursor = "",
    limit: Annotated[int, Query(ge=1, le=100)] = 100,
):
    """Lists a collection's registered layers, paged by `after` and `limit` (at most 100).
    `next_cursor` is set when more remain.
    """
    service = configured(request, "layer_service")
    rows = invoke(service.layers, request.state.principal, collection_id, after=after, limit=limit)
    more = rows and invoke(
        service.layers, request.state.principal, collection_id, after=rows[-1].id, limit=1
    )
    return LayerPage(items=rows, next_cursor=rows[-1].id if more else None)


@router.get(
    "/v1/catalog/collections/{collection_id}/layers/{layer_id}",
    response_model=CollectionLayer,
    summary="Get layer",
)
def layer(collection_id: LayerId, layer_id: LayerId, request: Request):
    """Returns one layer's descriptor. Returns 404 when the collection or layer does not exist."""
    return invoke(
        configured(request, "layer_service").descriptor,
        request.state.principal,
        collection_id,
        layer_id,
    )


@router.get(
    "/v1/catalog/collections/{collection_id}/layers/{layer_id}/records",
    response_model=LayerRecordPage,
    summary="List layer records",
)
def records(
    collection_id: LayerId,
    layer_id: LayerId,
    request: Request,
    after: Cursor = "",
    limit: Annotated[int, Query(ge=1, le=100)] = 100,
):
    """Lists a layer's current records, paged by `after` and `limit` (at most 100)."""
    return invoke(
        configured(request, "layer_service").page,
        request.state.principal,
        collection_id,
        layer_id,
        after=after,
        limit=limit,
    )


@router.get(
    "/v1/catalog/collections/{collection_id}/layers/{layer_id}/records/{record_id}",
    response_model=LayerRecord,
    summary="Get layer record",
)
def record(
    collection_id: LayerId,
    layer_id: LayerId,
    record_id: LayerId,
    request: Request,
    revision_id: LayerId | None = None,
    layer_version: LayerId | None = None,
):
    """Returns one layer record, by default its current revision. `revision_id` or `layer_version`
    selects an earlier one.
    """
    return invoke(
        configured(request, "layer_service").read,
        request.state.principal,
        collection_id,
        layer_id,
        record_id,
        revision_id=revision_id,
        layer_version=layer_version,
    )


@router.get(
    "/v1/ontology/versions/{version_id}",
    response_model=OntologyView,
    summary="Get ontology version",
)
def ontology(version_id: LayerId, request: Request):
    """Returns a published ontology version. Returns 404 for an unknown or unpublished version."""
    return invoke(
        configured(request, "ontology_service").get,
        request.state.principal,
        version_id,
        published=True,
    )


@router.post(
    "/v1/ontology/search", response_model=SemanticResult, summary="Search by ontology concept"
)
def semantic_search(body: SemanticQuery, request: Request):
    """Answers a concept query against a published ontology version. Returns evidence records, the
    source pins behind them, and whether the scan was partial or truncated. Read-only despite using
    POST.
    """
    return invoke(configured(request, "semantic_planner").search, request.state.principal, body)


@router.post(
    "/v1/catalog/collections",
    response_model=CollectionView,
    status_code=201,
    summary="Create collection",
)
def create_collection(body: CollectionCreate, request: Request):
    """Creates a collection owned by the caller. Repeating an identical request returns the existing
    collection; a different definition for the same ID returns 409. Reserved catalog collections
    also need `collections:manage`, and workload credentials cannot create collections.
    """
    storage = configured(request, "layer_service").storage
    return invoke(storage.create_collection, request.state.principal, body)


@router.get(
    "/v1/collection-descriptors",
    response_model=CollectionPage,
    summary="List collection descriptors",
)
def collections(
    request: Request, after: Cursor = "", limit: Annotated[int, Query(ge=1, le=100)] = 100
):
    """Lists collection descriptors, paged by `after` and `limit` (at most 100)."""
    storage = configured(request, "layer_service").storage
    items, cursor = invoke(storage.collections, request.state.principal, after=after, limit=limit)
    return CollectionPage(items=items, next_cursor=cursor)


@router.post(
    "/v1/catalog/collections/{collection_id}/layers",
    response_model=CollectionLayer,
    status_code=201,
    summary="Register layer",
)
def register_layer(collection_id: LayerId, body: LayerRegistration, request: Request):
    """Registers a layer descriptor in a collection. The descriptor must name the collection in the
    path (422 otherwise). Only the collection's owner may change its layers.
    """
    if body.descriptor.collection_id != collection_id:
        raise HTTPException(422, "layer must belong to the selected collection")
    return invoke(
        configured(request, "layer_service").register,
        request.state.principal,
        body.descriptor,
        body.adapter_id,
    )


@router.post(
    "/v1/catalog/collections/{collection_id}/layers/{layer_id}/records",
    response_model=LayerWriteReceipt,
    summary="Write layer records",
)
def ingest_records(
    collection_id: LayerId, layer_id: LayerId, body: LayerRecordBatch, request: Request
):
    """Writes a batch of records into a layer whose authority is the collection import. Unchanged
    records are skipped. `expected_watermark` makes the write fail with 409 when the layer changed
    in the meantime. Returns the new watermark and each record's revision.
    """
    service = configured(request, "layer_service")
    layer = invoke(service.descriptor, request.state.principal, collection_id, layer_id)
    return invoke(service.storage.write, request.state.principal, layer, body)


@router.get(
    "/v1/catalog/collections/{collection_id}/layers/{layer_id}/changes",
    response_model=LayerChanges,
    summary="List layer changes",
)
def changes(
    collection_id: LayerId,
    layer_id: LayerId,
    request: Request,
    after: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=100)] = 100,
):
    """Lists a layer's changes after the watermark `after`, up to `limit` (at most 100), so a client
    can follow a layer incrementally.
    """
    service = configured(request, "layer_service")
    layer = invoke(service.descriptor, request.state.principal, collection_id, layer_id)
    return invoke(service.storage.changes, request.state.principal, layer, after=after, limit=limit)


@router.post(
    "/v1/ontology/versions",
    response_model=OntologyView,
    status_code=201,
    summary="Propose ontology version",
)
def propose_ontology(body: OntologyDocument, request: Request):
    """Stores a proposed ontology version after validating its mappings against registered layers.
    Proposing an existing version ID returns the stored version unchanged.
    """
    return invoke(configured(request, "ontology_service").propose, request.state.principal, body)


@router.post(
    "/v1/ontology/versions/{version_id}/publish",
    response_model=OntologyView,
    summary="Publish ontology version",
)
def publish_ontology(version_id: LayerId, request: Request):
    """Revalidates a proposed ontology version and marks it published, recording the reviewer.
    Requires the `ontology:publish` scope.
    """
    return invoke(
        configured(request, "ontology_service").publish, request.state.principal, version_id
    )


@router.post(
    "/v1/catalog/collections/{collection_id}/layers/{layer_id}/records/{record_id}/assets/{asset_id}",
    response_model=LayerAssetReceipt,
    summary="Upload layer asset",
)
def upload_asset(
    collection_id: LayerId,
    layer_id: LayerId,
    record_id: LayerId,
    asset_id: LayerId,
    body: LayerAssetUpload,
    request: Request,
):
    """Stores a layer record's asset sent as base64 content. The content must match its declared
    byte length and checksum (422 otherwise).
    """
    return invoke(
        configured(request, "layer_service").assets.put,
        request.state.principal,
        collection_id,
        layer_id,
        record_id,
        asset_id,
        body,
    )


@router.get(
    "/v1/catalog/collections/{collection_id}/layers/{layer_id}/records/{record_id}/assets/{asset_id}",
    response_class=Response,
    responses={
        200: {
            "content": {
                "application/octet-stream": {"schema": {"type": "string", "format": "binary"}}
            },
            "headers": {
                "ETag": {"schema": {"type": "string"}},
                "X-GeoNemo-Record-Revision": {"schema": {"type": "string"}},
            },
        }
    },
    summary="Download layer asset",
)
def read_asset(
    collection_id: LayerId,
    layer_id: LayerId,
    record_id: LayerId,
    asset_id: LayerId,
    request: Request,
    record_revision: LayerId | None = None,
    layer_version: LayerId | None = None,
):
    """Returns an asset's bytes as an attachment, with the content digest as `ETag` and the record
    revision in `X-GeoNemo-Record-Revision`. `record_revision` and `layer_version` select an earlier
    version. Returns 404 when the content has not been imported.
    """
    row, asset, content = invoke(
        configured(request, "layer_service").assets.read,
        request.state.principal,
        collection_id,
        layer_id,
        record_id,
        asset_id,
        record_revision=record_revision,
        layer_version=layer_version,
    )
    return Response(
        content,
        media_type="application/octet-stream",
        headers={
            "Content-Disposition": f'attachment; filename="{asset.id}.bin"',
            "X-Content-Type-Options": "nosniff",
            "ETag": asset.content_digest,
            "X-GeoNemo-Record-Revision": row.revision_id,
        },
    )


@router.post(
    "/v1/catalog/collections/{collection_id}/layers/{layer_id}/records/{record_id}/assets/{asset_id}/window",
    response_model=LayerRasterResult,
    summary="Read raster window",
)
def raster_window(
    collection_id: LayerId,
    layer_id: LayerId,
    record_id: LayerId,
    asset_id: LayerId,
    body: LayerRasterWindow,
    request: Request,
):
    """Reads a pixel window of at most 512 by 512 pixels, with chosen bands, from a raster asset.
    Read-only despite using POST.
    """
    return invoke(
        configured(request, "layer_service").assets.window,
        request.state.principal,
        collection_id,
        layer_id,
        record_id,
        asset_id,
        body,
    )


@router.post(
    "/v1/layer-snapshots",
    response_model=LayerSnapshotView,
    status_code=201,
    summary="Publish layer snapshot",
)
def publish_layer_snapshot(body: LayerSnapshotRequest, request: Request):
    """Pins the selected layers at their current schema versions and watermarks as an immutable
    snapshot. Returns 503 when a source cannot satisfy `require_retained_history`.
    """
    return invoke(
        configured(request, "layer_service").snapshots.publish, request.state.principal, body
    )


@router.get(
    "/v1/layer-snapshots/{snapshot_id}",
    response_model=LayerSnapshotView,
    summary="Get layer snapshot",
)
def get_layer_snapshot(snapshot_id: LayerId, request: Request, require_current: bool = False):
    """Returns a snapshot. With `require_current=true` it fails with 409 when a pinned layer schema
    has since been superseded. Returns 422 when the snapshot fails its integrity check.
    """
    view, _ = invoke(
        configured(request, "layer_service").snapshots.get,
        request.state.principal,
        snapshot_id,
        require_current=require_current,
    )
    return view


@router.post(
    "/v1/derived-outputs",
    response_model=DerivedOutputView,
    status_code=201,
    summary="Register derived output",
)
def register_derived_output(body: DerivedOutputRegistration, request: Request):
    """Declares that a layer record was derived from exact source records. The output digest must
    match the record's content, dependency cycles are rejected, and a source may carry at most 64
    declarations.
    """
    return invoke(
        configured(request, "layer_service").derived_outputs.register, request.state.principal, body
    )


@router.get(
    "/v1/derived-outputs/{output_id}",
    response_model=DerivedOutputView,
    summary="Get derived output",
)
def derived_output(output_id: LayerId, request: Request):
    """Returns a derived-output declaration with its current state, which becomes `stale` when a
    source changed or disappeared.
    """
    return invoke(
        configured(request, "layer_service").derived_outputs.get, request.state.principal, output_id
    )


@router.post(
    "/v1/layer-corpus-bindings",
    response_model=LayerBindingView,
    summary="Bind layer snapshot to corpus",
)
def bind_layer_corpus(body: LayerCorpusBinding, request: Request):
    """Binds a layer snapshot to a retrieval corpus so its records can be searched. Returns 503 when
    the retrieval profile is not enabled and 422 when its embedding space is incompatible.
    """
    return invoke(
        configured(request, "layer_service").retrieval_bridge.bind, request.state.principal, body
    )


@router.get(
    "/v1/layer-corpus-bindings/{corpus_id}",
    response_model=LayerBindingView,
    summary="Get layer corpus binding",
)
def layer_corpus_binding(corpus_id: LayerId, request: Request):
    """Returns the layer binding of a retrieval corpus. Returns 404 when the corpus has none."""
    return invoke(
        configured(request, "layer_service").retrieval_bridge.get,
        request.state.principal,
        corpus_id,
    )


@router.get("/v1/layer-corpus-bindings/{corpus_id}/coverage", summary="Get layer corpus coverage")
def layer_corpus_coverage(corpus_id: LayerId, request: Request):
    """Reports how much of the bound layer source the corpus covers: source and searchable-vector
    counts, sources missing a space, whether the source has moved ahead (`source_lag`) and the
    corpus's recent jobs.
    """
    return invoke(
        configured(request, "layer_service").retrieval_bridge.coverage,
        request.state.principal,
        corpus_id,
    )


@router.get("/v1/ontology/versions", response_model=OntologyPage, summary="List ontology versions")
def ontology_versions(
    request: Request, after: Cursor = "", limit: Annotated[int, Query(ge=1, le=100)] = 20
):
    """Lists published ontology versions, paged by `after` and `limit` (at most 100, default 20)."""
    items, cursor = invoke(
        configured(request, "ontology_service").list,
        request.state.principal,
        after=after,
        limit=limit,
    )
    return OntologyPage(items=items, next_cursor=cursor)

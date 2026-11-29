# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Narrow adapter over the typed GeoNemo Services client."""

from __future__ import annotations

import asyncio
import math
import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from typing import Any, Protocol, runtime_checkable

from geonemo_services_client import (
    ArtifactQuery,
    CatalogFacetRequest,
    CatalogSearchRequest,
    CollectionRecordRef,
    GeoNemoServicesClient,
    KnowledgeArtifact,
    MediaInspection,
    draft_from_dict,
    idempotency_key_for,
)


class ServicesCapabilityError(RuntimeError):
    """A required typed Services client capability is unavailable."""


@dataclass(frozen=True, slots=True)
class MediaAsset:
    collection: str
    record_id: str
    content: bytes
    media_type: str
    sha256: str
    file_name: str
    media_role: str | None
    asset_id: str
    contract_version: str
    georeferencing_method: str
    metadata: dict[str, Any]

    def evidence(self) -> dict[str, Any]:
        return {
            "collection": self.collection,
            "record_id": self.record_id,
            "media_type": self.media_type,
            "sha256": self.sha256,
            "byte_size": len(self.content),
            "media_role": self.media_role,
            "asset_id": self.asset_id,
            "media_contract_version": self.contract_version,
            "georeferencing_method": self.georeferencing_method,
            "metadata": self.metadata,
        }


@runtime_checkable
class GeoNemoServicesAdapter(Protocol):
    """Only persistent service-plane operations needed by the agent."""

    async def retrieval(
        self, project_id: str, operation: str, *args: Any, **kwargs: Any
    ) -> dict[str, Any]: ...

    async def ready(self) -> tuple[bool, str]: ...

    async def vessel_report(self, project_id: str, run_id: str) -> dict[str, Any]: ...

    async def collection_work_get(
        self, project_id: str, instance_id: str, workflow_id: str, work_id: str
    ) -> dict[str, Any]: ...

    async def regional_begin(
        self, project_id: str, instance_id: str, workflow_id: str, *, assignment_token: str
    ) -> dict[str, Any]: ...

    async def regional_report_begin(
        self, project_id: str, instance_id: str, workflow_id: str, *, assignment_token: str
    ) -> dict[str, Any]: ...

    async def regional_report_freeze(
        self,
        project_id: str,
        instance_id: str,
        workflow_id: str,
        *,
        assignment_token: str,
        markdown: str,
    ) -> dict[str, Any]: ...

    async def regional_report_publish(
        self, project_id: str, instance_id: str, workflow_id: str, *, assignment_token: str
    ) -> dict[str, Any]: ...

    async def regional_admit(
        self,
        project_id: str,
        instance_id: str,
        workflow_id: str,
        *,
        assignment_token: str,
        selection: dict[str, Any],
    ) -> dict[str, Any]: ...

    async def collection_work_start(
        self,
        project_id: str,
        instance_id: str,
        workflow_id: str,
        work_id: str,
        *,
        sensor: str,
        lease_epoch: int,
        assignment_token: str,
    ) -> dict[str, Any]: ...

    async def collection_work_freeze(
        self,
        project_id: str,
        instance_id: str,
        workflow_id: str,
        work_id: str,
        *,
        markdown: str,
        lease_epoch: int,
        assignment_token: str,
    ) -> dict[str, Any]: ...

    async def collection_work_publish(
        self,
        project_id: str,
        instance_id: str,
        workflow_id: str,
        work_id: str,
        *,
        lease_epoch: int,
        assignment_token: str,
    ) -> dict[str, Any]: ...

    async def catalog_search(
        self,
        project_id: str,
        *,
        collection: str,
        text: str | None,
        filters: dict[str, Any],
        bbox: tuple[float, float, float, float] | None,
        limit: int,
        cursor: str | None = None,
    ) -> dict[str, Any]: ...

    async def catalog_summary(
        self,
        project_id: str,
        *,
        collection: str,
    ) -> dict[str, Any]: ...

    async def catalog_record(
        self, project_id: str, *, collection: str, record_id: str
    ) -> dict[str, Any] | None: ...

    async def media_preview(
        self,
        project_id: str,
        *,
        collection: str,
        record_id: str,
        asset_id: str | None,
        max_bytes: int,
    ) -> MediaAsset: ...

    async def media_inspect(
        self,
        project_id: str,
        *,
        collection: str,
        record_id: str,
    ) -> dict[str, Any]: ...

    async def media_raster(
        self,
        project_id: str,
        *,
        collection: str,
        record_id: str,
        asset_id: str,
        bbox: tuple[float, float, float, float] | None,
        max_bytes: int,
    ) -> MediaAsset: ...

    async def gkb_search(
        self, project_id: str, *, text: str | None, limit: int
    ) -> dict[str, Any]: ...

    async def gkb_read(self, project_id: str, artifact_id: str) -> dict[str, Any] | None: ...

    async def gkb_publish(
        self,
        project_id: str,
        artifact: dict[str, Any],
    ) -> dict[str, Any]: ...


class ServicesAdapter:
    """Async facade that delegates all wire contracts to geonemo-services-client."""

    def __init__(
        self,
        base_url: str,
        *,
        timeout_seconds: int,
        client_factory: Callable[..., GeoNemoServicesClient] = GeoNemoServicesClient,
    ) -> None:
        self._base_url = base_url
        self._timeout = timeout_seconds
        self._client_factory = client_factory
        self._assignment_headers = {}

    def _client(
        self, project_id: str, *, timeout_seconds: int | None = None
    ) -> GeoNemoServicesClient:
        return self._client_factory(
            self._base_url,
            project_id=project_id,
            timeout=self._timeout if timeout_seconds is None else timeout_seconds,
            token=os.environ.get("GEONEMO_SERVICES_TOKEN"),
            headers=self._assignment_headers,
        )

    async def task_context(self, project_id, instance_id, task_id, assignment):
        def read():
            with self._client(project_id) as client:
                return client.execution.context(instance_id, task_id, assignment).model_dump(
                    mode="json"
                )

        result = await _offload(read)
        self._assignment_headers = {
            "X-Geonemo-Task-Id": task_id,
            "X-Geonemo-Assignment-Token": assignment.assignment_token,
            "X-Geonemo-Lease-Epoch": str(assignment.lease_epoch),
        }
        return result

    async def task_commit(self, project_id, instance_id, task_id, commit):
        def write():
            with self._client(project_id) as client:
                return client.execution.commit(instance_id, task_id, commit).model_dump(
                    mode="json"
                )

        return await _offload(write)

    async def catalog_scan(self, project_id, *, collection, cursor, filters):
        from geonemo_services_client.catalog_scan import CatalogScanRequest

        def scan():
            with self._client(project_id) as client:
                return client.catalog.scan(
                    CatalogScanRequest(
                        collection=collection,
                        cursor=cursor,
                        filters=filters,
                    )
                ).model_dump(mode="json")

        return await _offload(scan)

    async def retrieval(self, project_id, operation, *args, **kwargs):
        # This is an internal adapter, never a generic registered tool. Every
        # caller is a named scoped operation with typed public-client arguments.
        if operation not in {
            "contracts",
            "corpora",
            "sources",
            "artifacts",
            "jobs",
            "resolve_source",
            "create_corpus",
            "corpus",
            "submit",
            "job",
            "action",
            "search",
            "artifact",
            "snapshot",
        }:
            raise ValueError("unsupported retrieval operation")

        def call():
            with self._client(project_id) as client:
                return getattr(client.retrieval, operation)(*args, **kwargs).model_dump(
                    mode="json"
                )

        return await _offload(call)

    async def ready(self) -> tuple[bool, str]:
        def check() -> tuple[bool, str]:
            with self._client("geonemo-agents-readiness") as client:
                response = client.status.readiness()
                ready = bool(response.ready)
                return ready, str(response.status)

        return await _offload(check)

    async def catalog_search(
        self,
        project_id: str,
        *,
        collection: str,
        text: str | None,
        filters: dict[str, Any],
        bbox: tuple[float, float, float, float] | None,
        limit: int,
        cursor: str | None = None,
    ) -> dict[str, Any]:
        request = CatalogSearchRequest(
            collection=collection,
            text=text,
            filters=filters,
            bbox=bbox,
            limit=limit,
            cursor=cursor,
        )

        def search() -> dict[str, Any]:
            with self._client(project_id) as client:
                return client.catalog.search_page(request).model_dump(mode="json")

        return await _offload(search)

    async def collection_work_get(
        self, project_id: str, instance_id: str, workflow_id: str, work_id: str
    ) -> dict[str, Any]:
        def read() -> dict[str, Any]:
            with self._client(project_id) as client:
                return client.collection_workflows.get_work(
                    instance_id, workflow_id, work_id
                ).model_dump(mode="json")

        return await _offload(read)

    async def regional_begin(
        self, project_id: str, instance_id: str, workflow_id: str, *, assignment_token: str
    ) -> dict[str, Any]:
        def begin():
            with self._client(project_id) as client:
                return client.collection_workflows.regional_begin(
                    instance_id, workflow_id, assignment_token=assignment_token
                ).model_dump(mode="json")

        return await _offload(begin)

    async def regional_admit(
        self,
        project_id: str,
        instance_id: str,
        workflow_id: str,
        *,
        assignment_token: str,
        selection: dict[str, Any],
    ) -> dict[str, Any]:
        def admit():
            from geonemo_services_client.regional_missions import RegionalDiscoverySelection

            body = RegionalDiscoverySelection(assignment_token=assignment_token, **selection)
            with self._client(project_id) as client:
                return client.collection_workflows.regional_admit(
                    instance_id, workflow_id, body
                ).model_dump(mode="json")

        return await _offload(admit)

    async def regional_report_begin(
        self, project_id: str, instance_id: str, workflow_id: str, *, assignment_token: str
    ) -> dict[str, Any]:
        def begin():
            with self._client(project_id) as client:
                return client.collection_workflows.regional_report_begin(
                    instance_id, workflow_id, assignment_token=assignment_token
                ).model_dump(mode="json")

        return await _offload(begin)

    async def regional_report_freeze(
        self,
        project_id: str,
        instance_id: str,
        workflow_id: str,
        *,
        assignment_token: str,
        markdown: str,
    ) -> dict[str, Any]:
        def freeze():
            from geonemo_services_client.regional_missions import RegionalAssessmentPublication

            body = RegionalAssessmentPublication(
                assignment_token=assignment_token, markdown=markdown
            )
            with self._client(project_id) as client:
                return client.collection_workflows.regional_report_freeze(
                    instance_id, workflow_id, body
                ).model_dump(mode="json")

        return await _offload(freeze)

    async def regional_report_publish(
        self, project_id: str, instance_id: str, workflow_id: str, *, assignment_token: str
    ) -> dict[str, Any]:
        def publish():
            with self._client(project_id) as client:
                return client.collection_workflows.regional_report_publish(
                    instance_id, workflow_id, assignment_token=assignment_token
                )

        return await _offload(publish)

    async def collection_work_start(
        self,
        project_id: str,
        instance_id: str,
        workflow_id: str,
        work_id: str,
        *,
        sensor: str,
        lease_epoch: int,
        assignment_token: str,
    ) -> dict[str, Any]:
        def start() -> dict[str, Any]:
            with self._client(project_id) as client:
                return client.collection_workflows.start_detection(
                    instance_id,
                    workflow_id,
                    work_id,
                    sensor=sensor,
                    lease_epoch=lease_epoch,
                    assignment_token=assignment_token,
                ).model_dump(mode="json")

        return await _offload(start)

    async def collection_work_freeze(
        self,
        project_id: str,
        instance_id: str,
        workflow_id: str,
        work_id: str,
        *,
        markdown: str,
        lease_epoch: int,
        assignment_token: str,
    ) -> dict[str, Any]:
        def freeze() -> dict[str, Any]:
            with self._client(project_id) as client:
                return client.collection_workflows.freeze_publication(
                    instance_id,
                    workflow_id,
                    work_id,
                    markdown=markdown,
                    lease_epoch=lease_epoch,
                    assignment_token=assignment_token,
                ).model_dump(mode="json")

        return await _offload(freeze)

    async def collection_work_publish(
        self,
        project_id: str,
        instance_id: str,
        workflow_id: str,
        work_id: str,
        *,
        lease_epoch: int,
        assignment_token: str,
    ) -> dict[str, Any]:
        def publish() -> dict[str, Any]:
            with self._client(project_id) as client:
                return client.collection_workflows.publish(
                    instance_id,
                    workflow_id,
                    work_id,
                    lease_epoch=lease_epoch,
                    assignment_token=assignment_token,
                )

        return await _offload(publish)

    async def vessel_start(
        self,
        project_id: str,
        *,
        sensor: str,
        collection: str,
        record_id: str,
        idempotency_key: str,
    ) -> dict[str, Any]:
        def start() -> dict[str, Any]:
            with self._client(project_id) as client:
                operation = (
                    client.vessel_detection.start_sentinel1
                    if sensor == "sentinel-1"
                    else client.vessel_detection.start_sentinel2
                )
                return operation(
                    CollectionRecordRef(collection=collection, record_id=record_id),
                    idempotency_key=idempotency_key,
                ).model_dump(mode="json")

        return await _offload(start)

    async def vessel_status(self, project_id: str, run_id: str) -> dict[str, Any]:
        def status() -> dict[str, Any]:
            with self._client(project_id) as client:
                return client.vessel_detection.get_status(run_id).model_dump(mode="json")

        return await _offload(status)

    async def vessel_result(
        self, project_id: str, run_id: str, *, limit: int, cursor: str | None
    ) -> dict[str, Any]:
        def result() -> dict[str, Any]:
            with self._client(project_id) as client:
                return client.vessel_detection.get_result(
                    run_id, limit=limit, cursor=cursor
                ).model_dump(mode="json")

        return await _offload(result)

    async def vessel_cancel(self, project_id: str, run_id: str) -> dict[str, Any]:
        def cancel() -> dict[str, Any]:
            with self._client(project_id) as client:
                return client.vessel_detection.cancel(run_id).model_dump(mode="json")

        return await _offload(cancel)

    async def vessel_report(self, project_id: str, run_id: str) -> dict[str, Any]:
        def report() -> dict[str, Any]:
            # Rendering has a Services-owned 300-second limit. Ordinary catalog
            # timeouts must not abandon a legitimate report before that limit.
            with self._client(project_id, timeout_seconds=max(self._timeout, 330)) as client:
                return client.vessel_detection.render_report(run_id).model_dump(mode="json")

        return await _offload(report)

    async def publish_ship_finding(
        self, project_id: str, artifact: dict[str, Any], *, idempotency_key: str
    ) -> dict[str, Any]:
        canonical = KnowledgeArtifact.from_draft(draft_from_dict(artifact))
        if canonical.metadata["project_id"] != project_id:
            raise ServicesCapabilityError("finding project does not match host scope")

        def publish() -> dict[str, Any]:
            with self._client(project_id) as client:
                receipt = client.gkb.contribute_artifact(
                    canonical, idempotency_key=idempotency_key
                )
                return {**receipt.model_dump(mode="json"), "idempotency_key": idempotency_key}

        return await _offload(publish)

    async def saved_finding_visualization(self, project_id, artifact_id):
        def queue():
            with self._client(project_id) as client:
                return client.gkb.ship_visualization(artifact_id, queue=True).model_dump(
                    mode="json"
                )

        return await _offload(queue)

    async def catalog_summary(
        self,
        project_id: str,
        *,
        collection: str,
    ) -> dict[str, Any]:
        facets_request = CatalogFacetRequest(
            collection=collection,
            fields=("platform", "provider", "provider_collection", "modality", "sensor"),
            limit=50,
        )

        def summarize() -> dict[str, Any]:
            with self._client(project_id) as client:
                statistics = client.catalog.collection_stats(collection).model_dump(mode="json")
                source_facets = client.catalog.facets(facets_request).model_dump(mode="json")
                return {"statistics": statistics, "source_facets": source_facets}

        return await _offload(summarize)

    async def collection_layers_list(self, project_id, *, collection, after=""):
        def read():
            with self._client(project_id) as client:
                return (
                    _layers_client(client).list(collection, after=after).model_dump(mode="json")
                )

        return await _offload(read)

    async def collection_layer_read(
        self, project_id, *, collection, layer_id, record_id=None, after=""
    ):
        def read():
            with self._client(project_id) as client:
                row = (
                    _layers_client(client).read(collection, layer_id, record_id)
                    if record_id
                    else _layers_client(client).records(collection, layer_id, after=after)
                )
                return row.model_dump(mode="json")

        return await _offload(read)

    async def ontology_get(self, project_id, *, version_id):
        def read():
            with self._client(project_id) as client:
                return _layers_client(client).ontology(version_id).model_dump(mode="json")

        return await _offload(read)

    async def ontology_search(self, project_id, *, query):
        def read():
            with self._client(project_id) as client:
                layers = _layers_client(client)
                from geonemo_services_client.layers import SemanticQuery

                return layers.search(SemanticQuery.model_validate(query)).model_dump(
                    mode="json"
                )

        return await _offload(read)

    async def catalog_record(
        self, project_id: str, *, collection: str, record_id: str
    ) -> dict[str, Any] | None:
        def read() -> dict[str, Any] | None:
            with self._client(project_id) as client:
                record = client.catalog.get_record(collection, record_id)
                return record.model_dump(mode="json") if record is not None else None

        return await _offload(read)

    async def media_preview(
        self,
        project_id: str,
        *,
        collection: str,
        record_id: str,
        asset_id: str | None,
        max_bytes: int,
    ) -> MediaAsset:
        def preview() -> MediaAsset:
            with self._client(project_id) as client:
                media_client = _media_client(client)
                initial = media_client.inspect(collection, record_id, asset=asset_id)
                selected_asset = asset_id or initial.preview_asset_id
                if selected_asset is None:
                    raise ServicesCapabilityError(
                        "media inspection advertised no preview asset"
                    )
                inspection = (
                    initial
                    if initial.selected_asset_id == selected_asset
                    else media_client.inspect(collection, record_id, asset=selected_asset)
                )
                _validate_inspection(inspection, selected_asset, required_role="preview")
                content = media_client.preview(
                    collection,
                    record_id,
                    max_width=2048,
                    max_height=2048,
                    stretch="percentile",
                    max_bytes=max_bytes,
                    asset=selected_asset,
                )
                return _media_asset(collection, record_id, content, inspection, selected_asset)

        return await _offload(preview)

    async def media_inspect(
        self,
        project_id: str,
        *,
        collection: str,
        record_id: str,
    ) -> dict[str, Any]:
        def inspect() -> dict[str, Any]:
            with self._client(project_id) as client:
                inspection = _media_client(client).inspect(collection, record_id)
                return inspection.model_dump(mode="json")

        return await _offload(inspect)

    async def media_raster(
        self,
        project_id: str,
        *,
        collection: str,
        record_id: str,
        asset_id: str,
        bbox: tuple[float, float, float, float] | None,
        max_bytes: int,
    ) -> MediaAsset:
        def raster() -> MediaAsset:
            with self._client(project_id) as client:
                media_client = _media_client(client)
                inspection = media_client.inspect(collection, record_id, asset=asset_id)
                _validate_inspection(inspection, asset_id, required_role="inspection")
                x, y, width, height, output_width, output_height = _raster_window(
                    inspection, bbox
                )
                content = media_client.georeferenced_window(
                    collection,
                    record_id,
                    x=x,
                    y=y,
                    width=width,
                    height=height,
                    output_width=output_width,
                    output_height=output_height,
                    max_bytes=max_bytes,
                    asset=asset_id,
                )
                return _media_asset(collection, record_id, content, inspection, asset_id)

        return await _offload(raster)

    async def gkb_search(
        self, project_id: str, *, text: str | None, limit: int
    ) -> dict[str, Any]:
        query = ArtifactQuery(text=text, project_id=project_id, limit=limit)

        def search() -> dict[str, Any]:
            with self._client(project_id) as client:
                return client.gkb.query(query).model_dump(mode="json")

        return await _offload(search)

    async def gkb_read(self, project_id: str, artifact_id: str) -> dict[str, Any] | None:
        def read() -> dict[str, Any] | None:
            with self._client(project_id) as client:
                artifact = client.gkb.get(artifact_id)
                if artifact is None:
                    return None
                metadata = _json_value(dict(artifact.metadata))
                if not isinstance(metadata, dict):
                    raise ServicesCapabilityError("GKB artifact metadata is not an object")
                return {
                    **metadata,
                    "artifact_id": artifact.artifact_id,
                    "content_hash": artifact.content_hash,
                    "markdown": artifact.markdown,
                }

        return await _offload(read)

    async def gkb_publish(
        self,
        project_id: str,
        artifact: dict[str, Any],
    ) -> dict[str, Any]:
        if (
            not artifact.get("source")
            or not artifact.get("created_at")
            or not artifact.get("run")
        ):
            raise ServicesCapabilityError(
                "artifact drafts require host-owned source, created_at, and run fields"
            )
        canonical = KnowledgeArtifact.from_draft(
            draft_from_dict({**artifact, "project_id": project_id, "visibility": "private"})
        )
        replay_key = idempotency_key_for(canonical)

        def publish() -> dict[str, Any]:
            with self._client(project_id) as client:
                receipt = client.gkb.contribute_artifact(canonical)
                return {**receipt.model_dump(mode="json"), "idempotency_key": replay_key}

        return await _offload(publish)


def _media_client(client: Any) -> Any:
    media_client = getattr(client, "media", None)
    if media_client is None:
        raise ServicesCapabilityError(
            "the installed Services client has no typed media capability"
        )
    return media_client


def _validate_inspection(
    inspection: MediaInspection, asset_id: str, *, required_role: str
) -> None:
    if not inspection.contract_version.startswith("2."):
        raise ServicesCapabilityError("Services media contract is not compatible with 2.x")
    if inspection.selected_asset_id != asset_id:
        raise ServicesCapabilityError("Services did not bind inspection to the requested asset")
    selected = next((item for item in inspection.assets if item.id == asset_id), None)
    if selected is None or required_role not in selected.roles:
        raise ServicesCapabilityError(
            f"selected media asset does not support the {required_role} role"
        )
    if inspection.georeferencing.status != "supported":
        raise ServicesCapabilityError("selected media asset has unsupported georeferencing")


def _raster_window(
    inspection: MediaInspection,
    bbox: tuple[float, float, float, float] | None,
) -> tuple[int, int, int, int, int, int]:
    x = 0
    y = 0
    width = inspection.width
    height = inspection.height
    if bbox is not None:
        if inspection.geo_bbox is None:
            raise ServicesCapabilityError(
                "a bounded geographic request requires a media geographic envelope"
            )
        west, south, east, north = bbox
        source_west, source_south, source_east, source_north = inspection.geo_bbox
        clipped = (
            max(west, source_west),
            max(south, source_south),
            min(east, source_east),
            min(north, source_north),
        )
        if clipped[0] >= clipped[2] or clipped[1] >= clipped[3]:
            raise ServicesCapabilityError(
                "requested geometry does not intersect the media asset"
            )
        longitude_span = source_east - source_west
        latitude_span = source_north - source_south
        if longitude_span <= 0 or latitude_span <= 0:
            raise ServicesCapabilityError("media geographic envelope is invalid")
        x = max(0, math.floor((clipped[0] - source_west) / longitude_span * inspection.width))
        x_end = min(
            inspection.width,
            math.ceil((clipped[2] - source_west) / longitude_span * inspection.width),
        )
        y = max(0, math.floor((source_north - clipped[3]) / latitude_span * inspection.height))
        y_end = min(
            inspection.height,
            math.ceil((source_north - clipped[1]) / latitude_span * inspection.height),
        )
        width = max(1, x_end - x)
        height = max(1, y_end - y)
    if width * height > 16_000_000:
        raise ServicesCapabilityError(
            "selected raster window exceeds the 16-million-pixel source bound"
        )
    scale = min(1.0, math.sqrt(4_000_000 / (width * height)))
    output_width = max(1, math.floor(width * scale))
    output_height = max(1, math.floor(height * scale))
    return x, y, width, height, output_width, output_height


def _media_asset(
    collection: str,
    record_id: str,
    content: Any,
    inspection: MediaInspection,
    asset_id: str,
) -> MediaAsset:
    raw = bytes(content.content)
    if len(raw) != int(content.byte_size):
        raise ServicesCapabilityError("Services media response byte count is inconsistent")
    if content.asset_id != asset_id:
        raise ServicesCapabilityError("Services media response changed the selected asset")
    if content.media_role not in {"source", "manifest"}:
        raise ServicesCapabilityError("Services media response is not a primary raster asset")
    georeferencing = content.georeferencing_method or inspection.georeferencing.method
    if georeferencing == "unsupported":
        raise ServicesCapabilityError("Services media response has unsupported georeferencing")
    selected = next((item for item in inspection.assets if item.id == asset_id), None)
    return MediaAsset(
        collection=collection,
        record_id=record_id,
        content=raw,
        media_type=str(content.media_type),
        sha256=str(content.sha256),
        file_name=str(content.filename or f"{asset_id}.tif"),
        media_role=(str(content.media_role) if content.media_role is not None else None),
        asset_id=asset_id,
        contract_version=inspection.contract_version,
        georeferencing_method=str(georeferencing),
        metadata={
            "width": inspection.width,
            "height": inspection.height,
            "geo_bbox": inspection.geo_bbox,
            "crs": inspection.crs,
            "asset": (
                selected.model_dump(mode="json")
                if selected is not None and hasattr(selected, "model_dump")
                else {"id": asset_id}
            ),
        },
    )


async def _offload(function, /, *args, **kwargs):
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="geonemo-services")
    try:
        call = partial(function, *args, **kwargs)
        return await asyncio.get_running_loop().run_in_executor(executor, call)
    finally:
        executor.shutdown(wait=False, cancel_futures=True)


def _json_value(value: Any) -> Any:
    """Normalize typed canonical metadata without losing extension structure."""

    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    isoformat = getattr(value, "isoformat", None)
    if callable(isoformat):
        return isoformat().replace("+00:00", "Z")
    raise ServicesCapabilityError("GKB artifact metadata contains a non-JSON value")


def _layers_client(client):
    layers = getattr(client, "layers", None)
    if layers is None:
        raise ServicesCapabilityError(
            "reviewed client wheel does not provide collection layers"
        )
    return layers

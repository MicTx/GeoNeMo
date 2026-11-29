# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The maritime pack's vessel-detection tools, a tool family of the MCP server."""

from __future__ import annotations

from inspect import isawaitable
from typing import Any
from urllib.parse import unquote, urlsplit

from mcp.server.mcpserver.resources.templates import ResourceSecurityError, ResourceTemplate
from mcp.server.mcpserver.resources.types import FunctionResource

from geonemo.client._models import CollectionRecordRef
from geonemo.mcp.families import IdempotencyKey, Identifier, ResultLimit, ToolContext
from geonemo.packs.maritime.client.vessel_detection import (
    VesselDetectionClient,
    VesselDetectionResult,
    VesselDetectionRun,
    VesselDetectionVisualReport,
)

ORDER = 90
TOOL_NAMES = frozenset(
    {
        "sentinel_1_vessel_detection_start",
        "sentinel_2_vessel_detection_start",
        "vessel_detection_get_status",
        "vessel_detection_get_result",
        "vessel_detection_render_report",
        "vessel_detection_cancel",
    }
)


# The maritime skills these tools come with, in every skills catalog (geonemo.mcp.catalog).
SKILLS = frozenset(
    {
        "geonemo-sentinel-1-vessel-detection",
        "geonemo-sentinel-2-vessel-detection",
        "geonemo-ship-knowledge",
    }
)


def attach(client: Any) -> None:
    client.vessel_detection = VesselDetectionClient(transport=client.transport)


class _VesselReportResourceTemplate(ResourceTemplate):
    """Run-scoped matcher for immutable visual-report artifacts."""

    def matches(self, uri: str) -> dict[str, str | list[str]] | None:
        parsed = urlsplit(uri)
        if parsed.scheme != "vessel-report" or not parsed.netloc or parsed.query or parsed.fragment:
            return None
        path = unquote(parsed.path.lstrip("/"))
        if not path or "/" in path:
            return None
        params = {"run_id": unquote(parsed.netloc), "artifact": path}
        failed = self.security.validate(params)
        if failed is not None:
            raise ResourceSecurityError(self.uri_template, failed)
        return params

    async def create_resource(self, uri: str, params: dict[str, Any], context: Any) -> Any:
        result = self.fn(**params)
        if isawaitable(result):
            result = await result

        async def captured() -> Any:
            return result

        suffix = str(params["artifact"]).rsplit(".", 1)[-1].casefold()
        mime_type = {
            "png": "image/png",
            "md": "text/markdown",
            "html": "text/html",
            "json": "application/json",
        }.get(suffix, "application/octet-stream")
        return FunctionResource(
            uri=uri,
            name=str(params["artifact"]),
            title=self.title,
            description=self.description,
            mime_type=mime_type,
            icons=self.icons,
            annotations=self.annotations,
            meta=self.meta,
            fn=captured,
        )


def register_resources(context: ToolContext) -> None:
    """The run-scoped visual report artifacts, as one resource template."""

    async def read_visual_report_artifact(run_id: str, artifact: str) -> bytes:
        return await context.invoke(
            context.factory,
            lambda client: client.vessel_detection.get_report_artifact(run_id, artifact),
        )

    report_template_uri = "vessel-report://{run_id}/{artifact}"
    report_template = _VesselReportResourceTemplate.from_function(
        read_visual_report_artifact,
        uri_template=report_template_uri,
        name="vessel-detection-visual-report-artifacts",
        title="Vessel-detection visual report artifact",
        description="Immutable overview, candidate sheets, report, or manifest for one run.",
        mime_type="application/octet-stream",
    )
    context.server._resource_manager._templates[report_template_uri] = report_template


def register(context: ToolContext) -> None:
    server, scope = context.server, context.scope
    annotations = context.annotations

    @server.tool(
        name="sentinel_1_vessel_detection_start",
        title="Start Sentinel-1 vessel detection",
        description=(
            "Start an asynchronous vessel-detection run on one Sentinel-1 catalog record "
            "(collection, record_id). Reuse the same idempotency_key when retrying. Returns "
            "the run with its id; poll vessel_detection_get_status."
        ),
        annotations=annotations["start"],
        structured_output=True,
    )
    async def start_sentinel_1(
        collection: Identifier,
        record_id: Identifier,
        idempotency_key: IdempotencyKey,
    ) -> VesselDetectionRun:
        context.require_tool(scope, "sentinel_1_vessel_detection_start")
        context.require_collection(scope, collection)
        source = CollectionRecordRef(collection=collection, record_id=record_id)
        return await context.invoke(
            context.factory,
            lambda client: client.vessel_detection.start_sentinel1(
                source, idempotency_key=idempotency_key
            ),
        )

    @server.tool(
        name="sentinel_2_vessel_detection_start",
        title="Start Sentinel-2 vessel detection",
        description=(
            "Start an asynchronous vessel-detection run on one Sentinel-2 catalog record "
            "(collection, record_id). Reuse the same idempotency_key when retrying. Returns "
            "the run with its id; poll vessel_detection_get_status."
        ),
        annotations=annotations["start"],
        structured_output=True,
    )
    async def start_sentinel_2(
        collection: Identifier,
        record_id: Identifier,
        idempotency_key: IdempotencyKey,
    ) -> VesselDetectionRun:
        context.require_tool(scope, "sentinel_2_vessel_detection_start")
        context.require_collection(scope, collection)
        source = CollectionRecordRef(collection=collection, record_id=record_id)
        return await context.invoke(
            context.factory,
            lambda client: client.vessel_detection.start_sentinel2(
                source, idempotency_key=idempotency_key
            ),
        )

    @server.tool(
        name="vessel_detection_get_status",
        title="Get vessel-detection status",
        description=(
            "Get a vessel-detection run by run_id: its status, phase, timestamps, whether a "
            "result is available, and any error."
        ),
        annotations=annotations["read"],
        structured_output=True,
    )
    async def get_status(run_id: Identifier) -> VesselDetectionRun:
        context.require_tool(scope, "vessel_detection_get_status")
        return await context.invoke(
            context.factory, lambda client: client.vessel_detection.get_status(run_id)
        )

    @server.tool(
        name="vessel_detection_get_result",
        title="Get vessel-detection result",
        description=(
            "Get the georeferenced detections of a succeeded run, in pages of up to `limit` "
            "(default 200); continue with the returned cursor."
        ),
        annotations=annotations["read"],
        structured_output=True,
    )
    async def get_result(
        run_id: Identifier,
        limit: ResultLimit = 200,
        cursor: Identifier | None = None,
    ) -> VesselDetectionResult:
        context.require_tool(scope, "vessel_detection_get_result")
        return await context.invoke(
            context.factory,
            lambda client: client.vessel_detection.get_result(
                run_id,
                limit=limit,
                cursor=cursor,
            ),
        )

    @server.tool(
        name="vessel_detection_render_report",
        title="Render vessel-detection visual report",
        description=(
            "Render, or fetch if already rendered, the overview and candidate sheets for one "
            "succeeded Sentinel-1 or Sentinel-2 run. The only input is run_id; returns the "
            "report's artifacts, readable as vessel-report resources."
        ),
        annotations=annotations["start"],
        structured_output=True,
    )
    async def render_report(run_id: Identifier) -> VesselDetectionVisualReport:
        context.require_tool(scope, "vessel_detection_render_report")
        return await context.invoke(
            context.render_factory,
            lambda client: client.vessel_detection.render_report(run_id),
        )

    @server.tool(
        name="vessel_detection_cancel",
        title="Cancel vessel detection",
        description=(
            "Request cancellation of a queued or running run by run_id; returns the run. "
            "A run that already finished is unchanged."
        ),
        annotations=annotations["cancel"],
        structured_output=True,
    )
    async def cancel(run_id: Identifier) -> VesselDetectionRun:
        context.require_tool(scope, "vessel_detection_cancel")
        return await context.invoke(
            context.factory, lambda client: client.vessel_detection.cancel(run_id)
        )

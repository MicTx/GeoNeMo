# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One MCP endpoint for reviewed skills and scoped Services tools."""

from __future__ import annotations

import asyncio
import json
import math
import os
from collections.abc import Awaitable, Callable
from datetime import datetime
from inspect import isawaitable
from typing import Annotated, Any, Protocol
from urllib.parse import unquote, urlsplit

import httpx
from pydantic import BaseModel, Field
from starlette.requests import Request
from starlette.responses import JSONResponse

from geonemo.client import GeoNeMoClient
from geonemo.client.artifacts import KnowledgeArtifact
from geonemo.client.catalog import (
    CatalogRecord,
    CatalogSearchPageResponse,
    CatalogSearchRequest,
    CollectionList,
)
from geonemo.client.errors import ServicesClientError
from geonemo.client.gkb import GkbArtifactResponse, public_artifact_uri
from geonemo.client.layers import (
    LayerId,
    LayerPage,
    LayerRecord,
    LayerRecordPage,
    OntologyView,
    SemanticQuery,
    SemanticResult,
)
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.mcpserver.resources.templates import (
    ResourceSecurityError,
    ResourceTemplate,
)
from mcp.server.mcpserver.resources.types import FunctionResource
from mcp.types import ToolAnnotations

from .auth import services_token
from .catalog import SkillCatalog
from .families import (
    TOOLKIT_ORDER,
    IdempotencyKey,
    Identifier,
    ToolContext,
    load_families,
    tool_names,
)
from .retrieval import TOOL_NAMES as RETRIEVAL_TOOL_NAMES
from .retrieval import register as register_retrieval
from .scope import ToolScope
from .timeouts import render_read_timeout_seconds

CATALOG_TOOL_NAMES = frozenset({"catalog_list_collections", "catalog_search", "catalog_get_record"})
GKB_TOOL_NAMES = frozenset({"gkb_publish", "gkb_get_artifact"})
# The installed tool families' tools (families.py): the agent task and vessel tools today.
FAMILY_TOOL_NAMES = tool_names(load_families())
EXECUTION_TOOL_NAMES = frozenset({"catalog_scan"}) | tool_names(
    load_families(), "EXECUTION_TOOL_NAMES"
)
LAYER_TOOL_NAMES = frozenset(
    {"collection_layers_list", "collection_layer_read", "ontology_get", "ontology_search"}
)
TOOL_NAMES = (
    LAYER_TOOL_NAMES
    | FAMILY_TOOL_NAMES
    | CATALOG_TOOL_NAMES
    | GKB_TOOL_NAMES
    | EXECUTION_TOOL_NAMES
    | RETRIEVAL_TOOL_NAMES
)
CatalogLimit = Annotated[int, Field(ge=1, le=500)]
CatalogCursor = Annotated[str, Field(min_length=1, max_length=256)]
CatalogText = Annotated[str, Field(max_length=16_384)]
CatalogFilters = Annotated[dict[str, Any], Field(max_length=256)]
CatalogBbox = tuple[float, float, float, float]


class ToolClient(Protocol):
    """The client the tools call: the toolkit's areas, plus those the families attach."""

    catalog: Any
    gkb: Any

    def close(self) -> None: ...


# The old name, from when the vessel area was the server's own (#99).
VesselClient = ToolClient
ClientFactory = Callable[[], ToolClient]


class _CatalogResourceTemplate(ResourceTemplate):
    """Bounded matcher for the catalog's fixed URI grammar."""

    def matches(self, uri: str) -> dict[str, str | list[str]] | None:
        parsed = urlsplit(uri)
        if parsed.scheme != "skill" or not parsed.netloc or parsed.query or parsed.fragment:
            return None
        params = {"skill": unquote(parsed.netloc), "path": unquote(parsed.path.lstrip("/"))}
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

        return FunctionResource(
            uri=uri,
            name=self.name,
            title=self.title,
            description=self.description,
            mime_type=self.mime_type,
            icons=self.icons,
            annotations=self.annotations,
            meta=self.meta,
            fn=captured,
        )


def _default_factory(
    scope: ToolScope | None, *, render_report: bool = False, task_headers=None
) -> ClientFactory:
    endpoint = (
        scope.services_endpoint
        if scope
        else os.environ.get("GEONEMO_SERVICES_API_ENDPOINT", "http://127.0.0.1:8000")
    )
    project = scope.project_id if scope else os.environ.get("GEONEMO_MCP_PROJECT_ID", "default")
    ordinary_timeout = float(os.environ.get("GEONEMO_MCP_TOOL_TIMEOUT_SECONDS", "15"))
    if not math.isfinite(ordinary_timeout) or ordinary_timeout <= 0:
        raise ValueError("GEONEMO_MCP_TOOL_TIMEOUT_SECONDS must be positive and finite")
    timeout = httpx.Timeout(
        ordinary_timeout,
        read=render_read_timeout_seconds() if render_report else ordinary_timeout,
    )
    return lambda: _ToolClient(
        endpoint,
        project_id=project,
        timeout=timeout,
        token=services_token(endpoint),
        headers=dict(task_headers or {}),
    )


class _ToolClient(GeoNeMoClient):
    """The toolkit client plus the API areas that the installed tool families call."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        for family in load_families():
            family.attach(self)


def _safe_tool_error(exc: ServicesClientError) -> ToolError:
    code = type(exc).__name__.removeprefix("Services").removesuffix("Error").upper()
    payload = {
        "code": code or "SERVICE_ERROR",
        "message": str(exc),
        "retryable": bool(exc.retryable),
    }
    return ToolError(json.dumps(payload, sort_keys=True))


async def _invoke[T: BaseModel](
    factory: ClientFactory,
    operation: Callable[[ToolClient], T],
    *,
    in_thread: bool,
) -> T:
    def execute() -> T:
        client = factory()
        try:
            return operation(client)
        except ServicesClientError as exc:
            raise _safe_tool_error(exc) from exc
        finally:
            client.close()

    # Keep the synchronous portable client off the MCP event loop so resource
    # discovery remains responsive while a bounded API call is in flight.
    return await asyncio.to_thread(execute) if in_thread else execute()


def _require_collection(scope: ToolScope | None, collection: str) -> None:
    if (
        scope is not None
        and "*" not in scope.allowed_collections
        and collection not in scope.allowed_collections
    ):
        raise ToolError("collection is outside the deployment scope")


def _require_tool(scope: ToolScope | None, tool: str) -> None:
    if scope is not None and tool not in scope.allowed_tools:
        raise ToolError("tool is outside the deployment scope")


def _register_catalog(server: MCPServer, catalog: SkillCatalog) -> None:
    def make_skill_reader(skill_name: str) -> Callable[[], Awaitable[str]]:
        async def read_skill() -> str:
            return catalog.read(skill_name)

        return read_skill

    for skill in catalog.skills:
        read_skill = make_skill_reader(skill)
        read_skill.__name__ = f"read_{skill.replace('-', '_')}"
        server.resource(
            f"skill://{skill}/SKILL.md",
            name=skill,
            title=skill,
            description=f"Reviewed GeoNeMo agent skill: {skill}",
            mime_type="text/markdown",
        )(read_skill)

    async def read_supporting_file(skill: str, path: str) -> str:
        return catalog.read(skill, path)

    template_uri = "skill://{skill}/{+path}"
    template = _CatalogResourceTemplate.from_function(
        read_supporting_file,
        uri_template=template_uri,
        name="geonemo-skill-files",
        title="GeoNeMo skill supporting files",
        description="Progressively disclose a reviewed reference, script, card, or lock file.",
        mime_type="text/plain",
    )
    # MCPServer 2.2 has no public method for adding a pre-built template.
    server._resource_manager._templates[template_uri] = template


async def catalog_inventory(server: MCPServer, catalog: SkillCatalog) -> dict[str, Any]:
    """Describe the live MCP surface without duplicating its registrations."""

    resources = sorted(await server.list_resources(), key=lambda item: str(item.uri))
    templates = sorted(
        await server.list_resource_templates(), key=lambda item: str(item.uri_template)
    )
    tools = sorted(await server.list_tools(), key=lambda item: item.name)
    return {
        "status": "ready",
        "catalog": {
            "digest": catalog.digest,
            "skill_count": len(resources),
            "tool_count": len(tools),
            "resource_template_count": len(templates),
        },
        "resources": [item.model_dump(mode="json", by_alias=True) for item in resources],
        "resource_templates": [item.model_dump(mode="json", by_alias=True) for item in templates],
        "tools": [item.model_dump(mode="json", by_alias=True) for item in tools],
    }


def create_server(
    *,
    catalog: SkillCatalog | None = None,
    scope: ToolScope | None = None,
    client_factory: ClientFactory | None = None,
    thread_client_calls: bool = True,
    auth=None,
    token_verifier=None,
) -> MCPServer:
    selected_catalog = catalog or SkillCatalog.load()
    task_headers = {}
    factory = client_factory or _default_factory(scope, task_headers=task_headers)
    render_factory = client_factory or _default_factory(
        scope, render_report=True, task_headers=task_headers
    )
    server = MCPServer(
        auth=auth,
        token_verifier=token_verifier,
        name="geonemo-services",
        title="GeoNeMo Services",
        description="Reviewed GeoNeMo skills and scoped persistent Services tools.",
        version="1.0.0",
        instructions=(
            "Work within the immutable deployment scope and read the assigned skills. "
            "Durable sessions read their assigned task context and explicitly commit an outcome."
        ),
    )
    _register_catalog(server, selected_catalog)

    register_retrieval(
        server,
        scope,
        lambda operation: _invoke(factory, operation, in_thread=thread_client_calls),
    )

    start_annotations = ToolAnnotations(
        readOnlyHint=False,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=False,
    )
    read_annotations = ToolAnnotations(
        readOnlyHint=True,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=False,
    )
    cancel_annotations = ToolAnnotations(
        readOnlyHint=False,
        destructiveHint=True,
        idempotentHint=True,
        openWorldHint=False,
    )
    families = load_families()
    context = ToolContext(
        server=server,
        scope=scope,
        factory=factory,
        render_factory=render_factory,
        invoke=lambda client_factory, operation: _invoke(
            client_factory, operation, in_thread=thread_client_calls
        ),
        task_headers=task_headers,
        annotations={
            "start": start_annotations,
            "read": read_annotations,
            "cancel": cancel_annotations,
        },
        require_tool=_require_tool,
        require_collection=_require_collection,
    )
    for family in families:
        register_resources = getattr(family, "register_resources", None)
        if register_resources is not None:
            register_resources(context)
    for family in families:
        if family.ORDER < TOOLKIT_ORDER:
            family.register(context)

    @server.tool(
        name="catalog_scan",
        description=(
            "Walk every record of one collection in bounded keyset pages, with optional "
            "exact filters. Pass the returned cursor back unchanged to get the next page; "
            "returns the page of records and the next cursor."
        ),
        annotations=read_annotations,
        structured_output=True,
    )
    async def catalog_scan(
        collection: Identifier, cursor: str | None = None, filters: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        from geonemo.client.catalog_scan import CatalogScanRequest

        _require_tool(scope, "catalog_scan")
        _require_collection(scope, collection)
        scan = CatalogScanRequest(collection=collection, cursor=cursor, filters=filters or {})
        page = await _invoke(
            factory, lambda client: client.catalog.scan(scan), in_thread=thread_client_calls
        )
        return page.model_dump(mode="json")

    @server.tool(
        name="gkb_get_artifact",
        title="Read canonical GKB artifact",
        description=(
            "Read one canonical GKB artifact by artifact_id: its immutable Markdown, content "
            "hash, schema version and metadata, within the deployment's project scope. Search "
            "snippets are not authoritative; read the artifact to quote it."
        ),
        annotations=read_annotations,
        structured_output=True,
    )
    async def get_gkb_artifact(artifact_id: Identifier) -> GkbArtifactResponse:
        _require_tool(scope, "gkb_get_artifact")

        def operation(client):
            artifact = client.gkb.get(artifact_id)
            if artifact is None:
                raise ToolError("GKB artifact was not found")
            project = (
                scope.project_id if scope else os.environ.get("GEONEMO_MCP_PROJECT_ID", "default")
            )
            project_allowed = (
                scope.allows_gkb_project(artifact.metadata["project_id"])
                if scope is not None
                else artifact.metadata["project_id"] == project
            )
            if not project_allowed:
                raise ToolError("artifact is outside the deployment scope")
            return GkbArtifactResponse(
                artifact_id=artifact.artifact_id,
                artifact_uri=public_artifact_uri(artifact.artifact_id),
                markdown=artifact.markdown,
                content_hash=artifact.content_hash,
                schema_version=artifact.schema_version,
                metadata=artifact.metadata,
            )

        return await _invoke(factory, operation, in_thread=thread_client_calls)

    @server.tool(
        name="gkb_publish",
        title="Publish canonical GKB artifact",
        description=(
            "Publish one canonical GKB artifact. Use only on an explicit user request to "
            "publish, with the host-granted gkb.write authority, and set publication_requested "
            "to true. Pass the frozen canonical Markdown (with its artifact ID and creation "
            "time) and the same idempotency_key on every retry. Corrections append a "
            "superseding artifact. Returns a receipt and a viewer link; never invokes inference."
        ),
        annotations=start_annotations,
        structured_output=True,
    )
    async def publish_gkb_artifact(
        markdown: Annotated[str, Field(min_length=1, max_length=1_000_000)],
        idempotency_key: IdempotencyKey,
        publication_requested: bool,
    ) -> dict[str, Any]:
        _require_tool(scope, "gkb_publish")
        if not publication_requested or (
            scope is not None and "gkb.write" not in scope.capabilities
        ):
            raise ToolError(
                "publication requires an explicit request and host-granted gkb.write authority"
            )
        if scope is None:
            # External clients must hold a Services-issued publication grant.
            # Never interpret an absent deployment scope as publication authority.
            try:
                identity = await _invoke(
                    factory,
                    lambda client: client.transport.request_json(
                        "GET", "/v1/auth/me", dict, operation="publication authorization"
                    ),
                    in_thread=thread_client_calls,
                )
            except (AttributeError, ValueError) as exc:
                raise ToolError("publication requires an authenticated publication grant") from exc
            if "gkb:publish" not in identity.get("scopes", []):
                raise ToolError("publication requires an authenticated publication grant")
        try:
            artifact = KnowledgeArtifact.parse(markdown)
        except (ValueError, TypeError) as exc:
            raise ToolError("canonical artifact is invalid") from exc
        if scope is not None and not scope.allows_gkb_project(artifact.metadata["project_id"]):
            raise ToolError("artifact is outside the deployment scope")
        receipt = await _invoke(
            factory,
            lambda client: client.gkb.contribute_artifact(
                artifact, idempotency_key=idempotency_key
            ),
            in_thread=thread_client_calls,
        )
        return {
            "receipt": receipt.model_dump(mode="json"),
            "viewer_link": f"/gkb/{artifact.artifact_id}",
        }

    @server.tool(
        name="catalog_list_collections",
        title="List catalog collections",
        description=(
            "List the catalog collections this deployment scope can read. Takes no arguments; "
            "returns each collection's name and details."
        ),
        annotations=read_annotations,
        structured_output=True,
    )
    async def list_catalog_collections() -> CollectionList:
        _require_tool(scope, "catalog_list_collections")

        def operation(client: ToolClient) -> CollectionList:
            items = client.catalog.list_collections()
            if scope is not None and "*" not in scope.allowed_collections:
                items = [item for item in items if item.name in scope.allowed_collections]
            return CollectionList(items=tuple(items))

        return await _invoke(factory, operation, in_thread=thread_client_calls)

    @server.tool(
        name="catalog_search",
        title="Search catalog records",
        description=(
            "Browse or search authoritative catalog metadata with bounded filters, "
            "WGS84 geometry, UTC acquisition time, and cursor pagination. "
            'For a copied filename, use filters={"filename": "exact name"} with no text. '
            "A complete .SAFE name in text also uses exact filename matching, with no semantic "
            "fallback. Other text is literal catalog text matching. Use retrieval_search with an "
            "explicit corpus and profile for embedding similarity. "
            "Exact scalar filters support scene_id, "
            "platform, sensor, modality, product, location_id, and port. "
            "Confirm the returned identity using catalog_get_record; preserve multiple matches."
        ),
        annotations=read_annotations,
        structured_output=True,
    )
    async def search_catalog(
        collection: Identifier,
        text: CatalogText | None = None,
        filters: CatalogFilters | None = None,
        bbox: CatalogBbox | None = None,
        when_from: datetime | None = None,
        when_to: datetime | None = None,
        cursor: CatalogCursor | None = None,
        limit: CatalogLimit = 20,
    ) -> CatalogSearchPageResponse:
        _require_tool(scope, "catalog_search")
        _require_collection(scope, collection)
        request = CatalogSearchRequest(
            collection=collection,
            text=text,
            filters=filters or {},
            bbox=bbox,
            when_from=when_from,
            when_to=when_to,
            cursor=cursor,
            limit=limit,
        )
        return await _invoke(
            factory,
            lambda client: client.catalog.search_page(request),
            in_thread=thread_client_calls,
        )

    @server.tool(
        name="catalog_get_record",
        title="Get an exact catalog record",
        description=(
            "Read one catalog record by collection and record_id and return its full metadata. "
            "Private source paths are removed by the server. Fails if the record does not exist."
        ),
        annotations=read_annotations,
        structured_output=True,
    )
    async def get_catalog_record(
        collection: Identifier,
        record_id: Identifier,
    ) -> CatalogRecord:
        _require_tool(scope, "catalog_get_record")
        _require_collection(scope, collection)

        def operation(client: ToolClient) -> CatalogRecord:
            record = client.catalog.get_record(collection, record_id)
            if record is None:
                raise ToolError("catalog record was not found")
            return record

        return await _invoke(factory, operation, in_thread=thread_client_calls)

    @server.tool(
        name="collection_layers_list",
        title="List collection layers",
        description=(
            "List the generic layers of one collection: each layer's schema and the "
            "operations it supports. Pages with the `after` cursor from the previous result."
        ),
        annotations=read_annotations,
        structured_output=True,
    )
    async def collection_layers_list(collection: LayerId, after: str = "") -> LayerPage:
        _require_tool(scope, "collection_layers_list")
        _require_collection(scope, collection)
        return await _invoke(
            factory, lambda c: c.layers.list(collection, after=after), in_thread=thread_client_calls
        )

    @server.tool(
        name="collection_layer_read",
        title="Read layer records",
        description=(
            "Read records of one collection layer. With record_id, returns that one record; "
            "otherwise returns a page of the layer's records, continued with `after`."
        ),
        annotations=read_annotations,
        structured_output=True,
    )
    async def collection_layer_read(
        collection: LayerId, layer_id: LayerId, record_id: LayerId | None = None, after: str = ""
    ) -> LayerRecord | LayerRecordPage:
        _require_tool(scope, "collection_layer_read")
        _require_collection(scope, collection)
        return await _invoke(
            factory,
            lambda c: (
                c.layers.read(collection, layer_id, record_id)
                if record_id
                else c.layers.records(collection, layer_id, after=after)
            ),
            in_thread=thread_client_calls,
        )

    def ontology_scope(client, version_id):
        document = client.layers.ontology(version_id)
        for mapping in document.document.mappings:
            _require_collection(scope, mapping.collection_id)
        return document

    @server.tool(
        name="ontology_get",
        title="Read a reviewed ontology",
        description=(
            "Read one reviewed ontology version by version_id: its concepts, properties, "
            "relationships and the exact mappings to collections."
        ),
        annotations=read_annotations,
        structured_output=True,
    )
    async def ontology_get(version_id: LayerId) -> OntologyView:
        _require_tool(scope, "ontology_get")
        return await _invoke(
            factory, lambda c: ontology_scope(c, version_id), in_thread=thread_client_calls
        )

    @server.tool(
        name="ontology_search",
        title="Query reviewed concepts",
        description=(
            "Run a typed query over one ontology version's concepts. Conditions are bounded "
            "and exact; the result carries the matching evidence and what the search covered."
        ),
        annotations=read_annotations,
        structured_output=True,
    )
    async def ontology_search(query: SemanticQuery) -> SemanticResult:
        _require_tool(scope, "ontology_search")

        def execute(client):
            ontology_scope(client, query.ontology_version)
            return client.layers.search(query)

        return await _invoke(factory, execute, in_thread=thread_client_calls)

    for family in families:
        if family.ORDER >= TOOLKIT_ORDER:
            family.register(context)

    @server.custom_route("/healthz", methods=["GET"], include_in_schema=False)
    async def health(_: Request) -> JSONResponse:
        return JSONResponse({"status": "ok"})

    @server.custom_route("/readyz", methods=["GET"], include_in_schema=False)
    async def readiness(_: Request) -> JSONResponse:
        return JSONResponse(
            {
                "status": "ready",
                "skill_count": len(selected_catalog.skills),
                "skills_digest": selected_catalog.digest,
                "tool_count": len(TOOL_NAMES),
            }
        )

    @server.custom_route("/catalogz", methods=["GET"], include_in_schema=False)
    async def inventory(_: Request) -> JSONResponse:
        return JSONResponse(await catalog_inventory(server, selected_catalog))

    return server


__all__ = [
    "CATALOG_TOOL_NAMES",
    "FAMILY_TOOL_NAMES",
    "TOOL_NAMES",
    "ClientFactory",
    "ToolClient",
    "VesselClient",
    "catalog_inventory",
    "create_server",
]

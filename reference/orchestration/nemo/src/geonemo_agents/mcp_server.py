# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Official MCP stdio entrypoint for one creation-time GeoNemo agent scope."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mcp.server.fastmcp import FastMCP

from .bridge import GeoNemoBridge
from .config import Settings
from .native import COLLECTION_TOOLS
from .providers import OpenAICompatibleProvider, VisionProvider
from .retrieval import DESCRIPTIONS as RETRIEVAL_DESCRIPTIONS
from .retrieval import functions as retrieval_functions
from .services import ServicesAdapter
from .skills import ScriptRunner, SkillCatalog

_DESCRIPTIONS = {
    **RETRIEVAL_DESCRIPTIONS,
    "regional_assessment_publish": (
        "Build and publish an acquisition-time assessment of 1-200 exact scoped saved "
        "finding IDs using the pinned Ship skill. Supply confirmed criteria and stable "
        "checkpointed publication identity. Never truncate the mission evidence; "
        "create additional bounded reports."
    ),
    "agent_task_get": (
        "Read the exact assigned task and durable checkpoint. Copy task_id, "
        "assignment_token and lease_epoch from the task envelope. Never print the token."
    ),
    "agent_task_commit": (
        "Atomically commit checkpoint with continue, wait, complete or needs_attention. "
        "result contains checkpoint, tasks, dependencies, receipts and output links. "
        "Continue requires keyed follow-on work; wait requires typed dependencies. "
        "Never print the assignment token."
    ),
    "catalog_scan": (
        "Read an authoritative keyset catalog page. Copy each cursor unchanged. "
        "Optional region applies the pinned footprint procedure; unresolved "
        "footprints are never silently discarded."
    ),
    "regional_report_publish": (
        "Build and commit the assigned acquisition-time regional assessment from exact "
        "saved findings. Supply only the assigned task token. The host owns evidence, "
        "criteria, report identity and idempotency; no replacement image list or counts."
    ),
    "regional_discover": (
        "For a discover_region assignment, discover one authoritative catalog page using "
        "the mission's immutable polygon and saved cursor. Pass only assignment_token. "
        "The pinned footprint procedure selects matching images and Services saves the "
        "page and its work. Finish after the receipt; Services owns continuation."
    ),
    "collection_work_get": (
        "Read assigned managed work with the task descriptor work_id and assignment_token. "
        "Services owns scheduling. Do not expose the token in your response."
    ),
    "sentinel_1_vessel_detection_start": (
        "Start one exact Sentinel-1 Services run. Reuse its run ID; never start "
        "inference for publication or viewing."
    ),
    "sentinel_2_vessel_detection_start": (
        "Start one exact Sentinel-2 Services run. Reuse its run ID; never start "
        "inference for publication or viewing."
    ),
    "vessel_detection_get_status": (
        "Read the exact scoped detector run status. Honor retry guidance; do not busy-loop."
    ),
    "vessel_detection_get_result": (
        "Read unchanged scoped result pages; follow next_cursor until null."
    ),
    "vessel_detection_render_report": (
        "Render or reuse the hosted report for one succeeded scoped detector run. "
        "Pass only its run_id. Return the verified scene, candidate-sheet and "
        "searchable-table resources; do not start inference or publish a GKB record."
    ),
    "vessel_detection_cancel": "Cancel a scoped detector run only at the user's request.",
    "ship_finding_publish": (
        "For an explicit user request for a GKB record, pass the succeeded "
        "run_id and publication_requested=true. The host retrieves all exact "
        "pages, builds and validates the complete finding, and publishes with "
        "frozen idempotency. Never submit reconstructed detections. Requires "
        "gkb_publish authority."
    ),
    "catalog_search": (
        "Search for records in one collection inside the immutable server scope. limit must be "
        "between 1 and 50. text must be a string or null; quote numeric-looking search text, "
        'for example "20260807". For a supplied filename use filters.filename '
        "with the exact full basename including .SAFE and no text. Never strip "
        "the suffix or use a scene name as record_id. has_more is the authoritative "
        "pagination flag. next_cursor is opaque: a string such as NA is a valid cursor, "
        "not an empty or unavailable value. Only JSON null means exhaustion. "
        "Follow next_cursor, "
        "For a user polygon pass region (GeoJSON Polygon or MultiPolygon) and omit bbox. "
        "The host derives its envelope and selects positive-area intersections of exact "
        "authoritative footprints, retaining holes and separate components. "
        "An empty selected page may still have has_more=true; keep following its cursor. "
        "Unverified footprints are unknown, not excluded. totals count bbox candidates. "
        "For filename lookup require a unique exact match, then catalog_record "
        "with its returned opaque ID. "
        "Do not use search result totals for whole-collection counts; use "
        "catalog_summary instead. Do not manually interpret bounds or calculate record "
        "overlap; use catalog_extent or catalog_overlap respectively. "
        "filters are metadata field names mapped to scalar equality values or operator objects "
        "using exists, gte, lte, gt, lt, contains, or one_of. Copy field names and values from "
        "catalog_summary or returned record metadata. Never append _gte/_lte to field names. "
        "For acquisition ranges use acquired_start_ts with numeric Unix timestamps, for "
        'example {"acquired_start_ts": {"gte": 1785753600}}. '
        "Omit text for ordinary metadata browsing; text matches literal catalog text. "
        "Use explicitly scoped retrieval_search for embedding similarity."
    ),
    "catalog_summary": (
        "Return the authoritative record count and complete source-system facets for one "
        "collection. Use this for questions about how many records or images exist and which "
        "platforms, providers, modalities, sensors, or provider collections they came from."
    ),
    "catalog_extent": (
        "Return the authoritative collection union envelope with explicit "
        "west/south/east/north axis names. Use for overall location or extent questions. The "
        "result is an envelope, not proof of continuous imagery coverage, and does not perform "
        "place-name lookup."
    ),
    "catalog_overlap": (
        "Search one scoped collection and run the pinned deterministic imagery-discovery "
        "procedure over the exact returned footprints. Use hotspots for deepest bbox coverage "
        "or aligned-sets for overlapping acquisition sets. Results are exact only within the "
        "bounded candidates. Always use this tool, not catalog_search, when the user asks "
        "where coverage is deepest or which records overlap."
    ),
    "collection_layers_list": "Browse generic layers in a scoped collection.",
    "collection_layer_read": "Read exact records or bounded pages from a scoped layer.",
    "ontology_get": "Read reviewed concepts and mappings within the fixed collection scope.",
    "ontology_search": (
        "Execute typed semantic queries with exact evidence and coverage limitations."
    ),
    "catalog_record": (
        "Read one exact opaque record ID returned by search. A filename or "
        "scene_id is not a record_id."
    ),
    "media_inspect": "Inspect typed media assets for one scoped catalog record.",
    "stage_raster": "Stage one bounded raster and return an opaque process-local handle.",
    "ship_analyze": "Prepare a staged raster and retain bounded detector output in host state.",
    "ship_finalize": "Deterministically finalize one opaque detector run.",
    "ship_publish": "Build and publish an observation from one finalized host analysis.",
    "gkb_search": "Search canonical artifacts in the immutable project scope.",
    "gkb_read": "Read one exact canonical artifact in the immutable project scope.",
    "gkb_publish": (
        "Publish a canonical artifact draft. artifact must include nonempty title, summary "
        "(short text), finding (full Markdown report text), created_at (RFC3339 UTC), "
        "kind (observation, inference, or assertion), and confidence (0..1). Use "
        "document_type='summary' for a reconnaissance report. "
        "evidence is a list of objects with uri and "
        "optional role, media_type, sha256. limitations is a list of strings. derived_from is "
        "only for existing GKB artifact IDs, never catalog record IDs; cite catalog records "
        "in evidence using catalog:// URIs and leave derived_from empty for original reports. "
        "Do not use body or content in place of finding. Scope, source, run provenance, "
        "visibility and idempotency are enforced by the host; "
        "report success only from its receipt."
    ),
    "render_report": "Render a bounded manifest with the reviewed deterministic report script.",
}


def _collection_guidance(bridge: GeoNemoBridge) -> str:
    allowed = json.dumps(list(bridge.scope.collections), ensure_ascii=True)
    if len(bridge.scope.collections) == 1:
        return (
            f"The only allowed collection argument is {allowed}. For an informal user "
            "reference such as 'the collection' or a shortened collection name, always pass "
            "this exact value; never shorten, infer, translate, or replace it."
        )
    return (
        f"Allowed collection argument values are exactly {allowed}. Copy one exact value. "
        "Never shorten, infer, translate, or replace a value; ask the user when their "
        "reference does not identify one unambiguously."
    )


def _description(bridge: GeoNemoBridge, name: str) -> str:
    base = _DESCRIPTIONS[name]
    if name in COLLECTION_TOOLS and name not in {
        "regional_discover",
        "regional_report_publish",
    }:
        return f"{base} {_collection_guidance(bridge)}"
    return base


def _interactive_vessel_tools(bridge: GeoNemoBridge) -> dict:
    """Expose only arguments applicable to an interactive creation-time scope."""

    async def start_sentinel_1(collection: str, record_id: str) -> dict:
        return await bridge.sentinel_1_vessel_detection_start(collection, record_id)

    async def start_sentinel_2(collection: str, record_id: str) -> dict:
        return await bridge.sentinel_2_vessel_detection_start(collection, record_id)

    async def publish_finding(run_id: str, publication_requested: bool = False) -> dict:
        return await bridge.ship_finding_publish(run_id, publication_requested)

    return {
        "sentinel_1_vessel_detection_start": start_sentinel_1,
        "sentinel_2_vessel_detection_start": start_sentinel_2,
        "ship_finding_publish": publish_finding,
    }


def _regional_vessel_tools(bridge: GeoNemoBridge) -> dict:
    """Source and detector identities come from the durable assignment, not model copying."""

    async def start_sentinel_2(work_id: str, assignment_token: str) -> dict:
        work = await bridge._managed_work(work_id, "start_detection")
        return await bridge.sentinel_2_vessel_detection_start(
            work["collection"],
            work["record_id"],
            work_id=work_id,
            assignment_token=assignment_token,
        )

    async def publish_finding(work_id: str, assignment_token: str) -> dict:
        work = await bridge._managed_work(work_id, "publish_finding")
        return await bridge.ship_finding_publish(
            work["run_id"],
            publication_requested=True,
            work_id=work_id,
            assignment_token=assignment_token,
        )

    return {
        "sentinel_2_vessel_detection_start": start_sentinel_2,
        "ship_finding_publish": publish_finding,
    }


def create_mcp_server(bridge: GeoNemoBridge) -> FastMCP:
    """Create a server exposing exactly the configured agent's tools."""

    collection_guidance = _collection_guidance(bridge) if bridge.scope.collections else ""
    server = FastMCP(
        name=f"GeoNemo {bridge.scope.agent_name}",
        instructions=(
            "This is a local agent-scoped GeoNemo bridge. Project, collections, run "
            "provenance, service location, credentials, scripts, and providers are fixed "
            "when the process starts. Opaque handles are valid only in this process. "
            f"{collection_guidance}"
        ),
    )
    interactive = _interactive_vessel_tools(bridge) if not bridge.scope.workflow_id else {}
    if "regional_discover" in bridge.tools:
        interactive = _regional_vessel_tools(bridge)
    interactive.update(retrieval_functions(bridge))
    for name in sorted(bridge.tools):
        function = interactive[name] if name in interactive else getattr(bridge, name)
        server.tool(name=name, description=_description(bridge, name))(function)
    return server


def build_bridge(settings: Settings) -> GeoNemoBridge:
    services = ServicesAdapter(
        settings.services_url,
        timeout_seconds=settings.service_timeout_seconds,
    )
    provider: VisionProvider | None = None
    if "ship_analyze" in settings.scope.allowed_tools and settings.vision_token is not None:
        if settings.vision_model is None or settings.vision_base_url is None:
            raise ValueError("ship analysis provider configuration is incomplete")
        provider = OpenAICompatibleProvider(
            settings.vision_base_url,
            token=settings.vision_token,
            vision_model=settings.vision_model,
            timeout_seconds=settings.model_timeout_seconds,
        )
    scripts = ScriptRunner(
        timeout_seconds=settings.script_timeout_seconds,
        memory_bytes=settings.script_memory_bytes,
        stdin_bytes=settings.script_stdin_bytes,
        stdout_bytes=settings.script_stdout_bytes,
        stderr_bytes=settings.script_stderr_bytes,
        staged_file_bytes=settings.script_staged_file_bytes,
        staged_total_bytes=settings.script_staged_total_bytes,
        artifact_bytes=settings.script_artifact_bytes,
        artifact_count=settings.script_artifact_count,
        work_root=Path("/tmp"),
    )
    return GeoNemoBridge(
        scope=settings.scope,
        catalog=SkillCatalog(
            settings.skills_root,
            settings.skills_commit,
            settings.scope.skills,
        ),
        scripts=scripts,
        services=services,
        provider=provider,
        max_media_bytes=settings.max_media_bytes,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scope-file", type=Path)
    args = parser.parse_args()
    settings = (
        Settings.from_scope_file(args.scope_file)
        if args.scope_file is not None
        else Settings.from_env()
    )
    create_mcp_server(build_bridge(settings)).run(transport="stdio")


if __name__ == "__main__":  # pragma: no cover
    main()

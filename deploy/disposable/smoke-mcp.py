#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded external smoke check for the unified GeoNeMo MCP endpoint."""

from __future__ import annotations

import argparse
import asyncio
import os
import uuid

from mcp import Client

from geonemo.mcp.auth import authenticated_mcp_transport

EXPECTED_SKILLS = frozenset(
    {
        "geonemo-change-analysis",
        "geonemo-gkb-publish",
        "geonemo-gkb-research",
        "geonemo-imagery-discovery",
        "geonemo-report-generation",
        "geonemo-sentinel-1-vessel-detection",
        "geonemo-sentinel-2-vessel-detection",
        "geonemo-ship-knowledge",
    }
)
EXPECTED_TOOLS = frozenset(
    {
        "retrieval_contracts",
        "retrieval_list_corpora",
        "retrieval_list_sources",
        "retrieval_list_artifacts",
        "retrieval_list_jobs",
        "retrieval_resolve_source",
        "retrieval_create_corpus",
        "retrieval_corpus",
        "retrieval_submit",
        "retrieval_job",
        "retrieval_job_action",
        "retrieval_search",
        "retrieval_artifact",
        "retrieval_snapshot",
        "gkb_get_artifact",
        "gkb_publish",
        "agent_task_get",
        "agent_task_commit",
        "catalog_scan",
        "catalog_get_record",
        "collection_layers_list",
        "collection_layer_read",
        "ontology_get",
        "ontology_search",
        "catalog_list_collections",
        "catalog_search",
        "sentinel_1_vessel_detection_start",
        "sentinel_2_vessel_detection_start",
        "vessel_detection_get_status",
        "vessel_detection_get_result",
        "vessel_detection_render_report",
        "vessel_detection_cancel",
    }
)
DEVELOPMENT_CATALOG = "preview-imagery"
DEVELOPMENT_PLATFORM = "fixture-sat"


async def _wait_for_terminal(client: Client, run_id: str):
    for _ in range(100):
        response = await client.call_tool("vessel_detection_get_status", {"run_id": run_id})
        run = _structured(response, operation="status poll")
        if run["status"] in {"succeeded", "failed", "cancelled"}:
            return run
        await asyncio.sleep(0.05)
    raise RuntimeError(f"vessel run {run_id} did not reach a terminal state")


def _structured(response, *, operation: str):
    if response.is_error or response.structured_content is None:
        raise RuntimeError(f"{operation} failed: {response.content!r}")
    return response.structured_content


async def _exercise_catalog(client: Client) -> None:
    collections = _structured(
        await client.call_tool("catalog_list_collections", {}),
        operation="catalog collection listing",
    )
    available = {item["name"]: item for item in collections.get("items", [])}
    collection = available.get(DEVELOPMENT_CATALOG)
    if collection is None or collection.get("record_count", 0) < 2:
        raise RuntimeError("development catalog fixtures are unavailable")

    arguments = {
        "collection": DEVELOPMENT_CATALOG,
        "filters": {"platform": DEVELOPMENT_PLATFORM},
        "limit": 1,
    }
    first = _structured(
        await client.call_tool("catalog_search", arguments),
        operation="catalog first-page search",
    )
    if first.get("total") != 2 or len(first.get("items", [])) != 1:
        raise RuntimeError(f"unexpected development catalog first page: {first!r}")
    cursor = first.get("next_cursor")
    if not cursor:
        raise RuntimeError("development catalog first page omitted its cursor")

    second = _structured(
        await client.call_tool("catalog_search", {**arguments, "cursor": cursor}),
        operation="catalog second-page search",
    )
    if (
        second.get("total") != 2
        or len(second.get("items", [])) != 1
        or second.get("next_cursor") is not None
    ):
        raise RuntimeError(f"unexpected development catalog second page: {second!r}")
    records = [first["items"][0], second["items"][0]]
    if len({item.get("id") for item in records}) != 2 or any(
        item.get("collection") != DEVELOPMENT_CATALOG for item in records
    ):
        raise RuntimeError("catalog pagination returned inconsistent record identities")

    selected = records[0]
    exact = _structured(
        await client.call_tool(
            "catalog_get_record",
            {"collection": DEVELOPMENT_CATALOG, "record_id": selected["id"]},
        ),
        operation="exact catalog record read",
    )
    if (
        exact.get("id") != selected["id"]
        or exact.get("collection") != DEVELOPMENT_CATALOG
        or exact.get("metadata", {}).get("platform") != DEVELOPMENT_PLATFORM
    ):
        raise RuntimeError("exact catalog read did not preserve authoritative identity")


async def check(
    endpoint: str,
    *,
    exercise_tools: bool = False,
    expect_tools_unavailable: bool = False,
) -> None:
    async with Client(
        authenticated_mcp_transport(endpoint, os.environ["GEONEMO_MCP_TOKEN"])
        if os.environ.get("GEONEMO_MCP_TOKEN")
        else endpoint,
        read_timeout_seconds=15,
    ) as client:
        resources = (await client.list_resources()).resources
        actual_resources = {str(item.uri) for item in resources}
        from geonemo.mcp.catalog import SUPPORTED_SKILL_CATALOGS

        expected_resources = [
            {f"skill://{name}/SKILL.md" for name in names} for names in SUPPORTED_SKILL_CATALOGS
        ]
        if actual_resources not in expected_resources:
            raise RuntimeError(
                "resource contract mismatch: "
                f"expected={[sorted(resources) for resources in expected_resources]!r}, "
                f"actual={sorted(actual_resources)!r}"
            )
        tools = (await client.list_tools()).tools
        actual_tools = {item.name for item in tools}
        if actual_tools != EXPECTED_TOOLS:
            raise RuntimeError(
                f"tool contract mismatch: expected={sorted(EXPECTED_TOOLS)!r}, "
                f"actual={sorted(actual_tools)!r}"
            )
        if (await client.list_prompts()).prompts:
            raise RuntimeError("unified MCP unexpectedly exposed prompts")
        templates = (await client.list_resource_templates()).resource_templates
        if {item.uri_template for item in templates} != {
            "skill://{skill}/{+path}",
            "vessel-report://{run_id}/{artifact}",
        }:
            raise RuntimeError("supporting-file resource template contract mismatch")
        skill = await client.read_resource("skill://geonemo-sentinel-1-vessel-detection/SKILL.md")
        if "sentinel_1_vessel_detection_start" not in skill.contents[0].text:
            raise RuntimeError("Sentinel-1 skill does not describe its start tool")
        reference = await client.read_resource(
            "skill://geonemo-sentinel-2-vessel-detection/references/tool-contracts.md"
        )
        if "vessel_detection_get_result" not in reference.contents[0].text:
            raise RuntimeError("supporting-file resource read returned the wrong content")
        renderer = await client.read_resource(
            "skill://geonemo-sentinel-2-vessel-detection/scripts/render_vessel_report.py"
        )
        if "vessel-detection-visual-report/v1" not in renderer.contents[0].text:
            raise RuntimeError("pinned skills catalog does not contain the visual renderer")
        if expect_tools_unavailable:
            response = await client.call_tool(
                "vessel_detection_get_status", {"run_id": "unavailable-smoke"}
            )
            if not response.is_error:
                raise RuntimeError("tool unexpectedly succeeded while Services API was unavailable")
            rendered = repr(response.content).casefold()
            if "unavailable" not in rendered or "services-api" in rendered:
                raise RuntimeError(f"tool failure was not safely normalized: {response.content!r}")
            return
        if exercise_tools:
            await _exercise_catalog(client)
            completed_run_id = None
            for sensor in ("1", "2"):
                key = f"host-smoke-s{sensor}-{uuid.uuid4().hex}"
                start = await client.call_tool(
                    f"sentinel_{sensor}_vessel_detection_start",
                    {
                        "collection": "development-fixtures",
                        "record_id": f"dev-s{sensor}-product",
                        "idempotency_key": key,
                    },
                )
                run_id = _structured(start, operation=f"S{sensor} start")["id"]
                replay = await client.call_tool(
                    f"sentinel_{sensor}_vessel_detection_start",
                    {
                        "collection": "development-fixtures",
                        "record_id": f"dev-s{sensor}-product",
                        "idempotency_key": key,
                    },
                )
                if _structured(replay, operation=f"S{sensor} replay")["id"] != run_id:
                    raise RuntimeError("idempotent start did not replay the original run")
                terminal = await _wait_for_terminal(client, run_id)
                if terminal["status"] != "succeeded":
                    raise RuntimeError(f"development S{sensor} run failed: {terminal!r}")
                result = await client.call_tool(
                    "vessel_detection_get_result", {"run_id": run_id, "limit": 200}
                )
                payload = _structured(result, operation=f"S{sensor} result")
                if payload["sensor"] != f"sentinel-{sensor}" or payload["total"] != 1:
                    raise RuntimeError(f"unexpected S{sensor} result: {payload!r}")
                if payload["next_cursor"] is not None:
                    raise RuntimeError("single-candidate result unexpectedly paginated")
                completed_run_id = run_id

            mismatch = await client.call_tool(
                "sentinel_1_vessel_detection_start",
                {
                    "collection": "development-fixtures",
                    "record_id": "dev-s2-product",
                    "idempotency_key": f"host-smoke-mismatch-{uuid.uuid4().hex}",
                },
            )
            mismatch_run = _structured(mismatch, operation="sensor-mismatch start")
            mismatch_terminal = await _wait_for_terminal(client, mismatch_run["id"])
            if (
                mismatch_terminal["status"] != "failed"
                or mismatch_terminal["error"]["code"] != "SENSOR_MISMATCH"
            ):
                raise RuntimeError(f"sensor mismatch was not rejected: {mismatch_terminal!r}")

            incomplete = await client.call_tool(
                "sentinel_2_vessel_detection_start",
                {
                    "collection": "development-fixtures",
                    "record_id": "dev-s2-incomplete",
                    "idempotency_key": f"host-smoke-incomplete-{uuid.uuid4().hex}",
                },
            )
            incomplete_run = _structured(incomplete, operation="incomplete-product start")
            incomplete_terminal = await _wait_for_terminal(client, incomplete_run["id"])
            if (
                incomplete_terminal["status"] != "failed"
                or incomplete_terminal["error"]["code"] != "INCOMPLETE_PRODUCT"
            ):
                raise RuntimeError(f"incomplete product was not rejected: {incomplete_terminal!r}")

            cancelled = await client.call_tool(
                "vessel_detection_cancel", {"run_id": completed_run_id}
            )
            if _structured(cancelled, operation="terminal cancel")["status"] != "succeeded":
                raise RuntimeError("cancel changed an already successful run")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint", default="http://127.0.0.1:8200/mcp")
    parser.add_argument("--exercise-tools", action="store_true")
    parser.add_argument("--expect-tools-unavailable", action="store_true")
    args = parser.parse_args()
    asyncio.run(
        check(
            args.endpoint,
            exercise_tools=args.exercise_tools,
            expect_tools_unavailable=args.expect_tools_unavailable,
        )
    )
    print("GeoNeMo unified MCP smoke passed.")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One exact Sentinel-2 run and a Nemotron request through the optional gateway."""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import json
import os
import time
import uuid
from pathlib import Path

from mcp import Client

from geonemo.client import GeoNeMoClient
from geonemo.mcp.auth import authenticated_mcp_transport
from geonemo.mcp.timeouts import canary_read_timeout_seconds


def save(directory: Path, name: str, payload: object) -> None:
    (directory / name).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


async def exercise_tools(
    endpoint: str,
    token: str,
    collection: str,
    record_id: str,
    directory: Path,
    *,
    run_timeout: float = 3600,
    poll_interval: float = 2,
) -> dict:
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    async with Client(
        authenticated_mcp_transport(endpoint, token),
        read_timeout_seconds=canary_read_timeout_seconds(),
    ) as client:
        tools = await client.list_tools()
        save(directory, "tools.json", tools.model_dump(mode="json"))
        skill = await client.read_resource("skill://geonemo-sentinel-2-vessel-detection/SKILL.md")
        save(directory, "skill.json", skill.model_dump(mode="json"))

        async def call(name: str, arguments: dict) -> dict:
            response = await client.call_tool(name, arguments)
            if response.is_error or response.structured_content is None:
                # Do not print response bodies, which can contain private scene inputs.
                raise RuntimeError(f"{name} failed; inspect Services job status")
            return response.structured_content

        record = await call(
            "catalog_get_record", {"collection": collection, "record_id": record_id}
        )
        if record["id"] != record_id or record["collection"] != collection:
            raise RuntimeError("catalog record identity mismatch")
        platform = str(record.get("metadata", {}).get("platform", "")).lower()
        if platform not in {"sentinel-2", "sentinel-2a", "sentinel-2b", "sentinel-2c"}:
            raise RuntimeError("select an authoritative Sentinel-2 catalog record")
        save(directory, "record.json", record)
        run = await call(
            "sentinel_2_vessel_detection_start",
            {
                "collection": collection,
                "record_id": record_id,
                "idempotency_key": "gateway-smoke-" + uuid.uuid4().hex,
            },
        )
        save(directory, "start.json", run)
        deadline = time.monotonic() + run_timeout
        while True:
            status = await call("vessel_detection_get_status", {"run_id": run["id"]})
            save(directory, "status.json", status)
            if status["status"] in {"succeeded", "failed", "cancelled"}:
                break
            if time.monotonic() >= deadline:
                raise RuntimeError("poll budget expired; the durable job remains in Services")
            await asyncio.sleep(poll_interval)
        if status["status"] != "succeeded":
            raise RuntimeError("ship-finding job did not succeed; see status.json")
        cursor = None
        seen: set[str] = set()
        candidate_ids: set[str] = set()
        total = None
        page_number = 0
        while True:
            page = await call(
                "vessel_detection_get_result",
                {
                    "run_id": run["id"],
                    "limit": 200,
                    **({"cursor": cursor} if cursor else {}),
                },
            )
            save(directory, f"result-{page_number:04d}.json", page)
            if (
                page["run_id"] != run["id"]
                or page["sensor"] != "sentinel-2"
                or page["source"]["collection"] != collection
                or page["source"]["record_id"] != record_id
            ):
                raise RuntimeError("result provenance does not match the selected run")
            if total is not None and total != page["total"]:
                raise RuntimeError("result total changed between immutable pages")
            total = page["total"]
            for candidate in page["detections"]:
                if candidate["id"] in candidate_ids:
                    raise RuntimeError("result pagination repeated a candidate")
                candidate_ids.add(candidate["id"])
            page_number += 1
            cursor = page.get("next_cursor")
            if not cursor:
                break
            if cursor in seen:
                raise RuntimeError("result pagination repeated a cursor")
            seen.add(cursor)
        if len(candidate_ids) != total:
            raise RuntimeError("result pagination did not retrieve the complete candidate set")
        report = await call("vessel_detection_render_report", {"run_id": run["id"]})
        save(directory, "report.json", report)
        if report["run_id"] != run["id"] or not report["resources"]:
            raise RuntimeError("report resources are missing or belong to another run")
        for number, resource in enumerate(report["resources"]):
            response = await client.read_resource(resource["resource_uri"])
            save(directory, f"resource-{number:04d}.json", response.model_dump(mode="json"))
            if len(response.contents) != 1:
                raise RuntimeError("expected exactly one immutable report artifact")
            content = response.contents[0]
            body = (
                base64.b64decode(content.blob, validate=True)
                if hasattr(content, "blob")
                else content.text.encode("utf-8")
            )
            if (
                len(body) != resource["byte_size"]
                or hashlib.sha256(body).hexdigest() != resource["sha256"]
            ):
                raise RuntimeError("report resource integrity check failed")
            # Never use server-provided names as filesystem paths.
            (directory / f"artifact-{number:04d}.bin").write_bytes(body)
        return {
            "run_id": run["id"],
            "candidates": total,
            "result_pages": page_number,
            "report_resources": len(report["resources"]),
        }


def exercise_embedding(
    endpoint: str,
    token: str,
    collection: str,
    record_id: str,
    profile_id: str,
    connection_id: str | None,
) -> dict:
    """Use the public client and the caller's private connection/default only."""
    with GeoNeMoClient(endpoint, token=token, timeout=120) as client:
        result = client.embeddings.index(
            {
                "collection": collection,
                "sources": [{"record_id": record_id, "kind": "asset_preview"}],
                "embedding": {"profile_id": profile_id, "connection_id": connection_id},
            }
        )
        return {
            "profile_id": result.profile_id,
            "embedding_space_id": result.embedding_space_id,
            "vectors": len(result.items),
            "dimension": result.dimension,
            "reused": all(item.reused for item in result.items),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default="http://localhost:8300")
    parser.add_argument("--api-endpoint", default="http://localhost:8000")
    parser.add_argument("--profile-id", default="nemotron-vl")
    parser.add_argument(
        "--connection-id", default=os.environ.get("GEONEMO_EMBEDDING_CONNECTION_ID")
    )
    parser.add_argument("--collection", required=True)
    parser.add_argument("--record-id", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-timeout", type=float, default=3600)
    args = parser.parse_args()
    if not 0 < args.run_timeout <= 3600:
        parser.error("--run-timeout must be positive and at most 3600 seconds")
    if args.output_dir.exists():
        parser.error("--output-dir must be new, to avoid mixing different runs")
    if not os.environ.get("GEONEMO_MCP_TOKEN") or not os.environ.get("GEONEMO_API_TOKEN"):
        parser.error("set GEONEMO_MCP_TOKEN and GEONEMO_API_TOKEN privately")
    summary = asyncio.run(
        exercise_tools(
            args.endpoint.rstrip("/") + "/mcp",
            os.environ["GEONEMO_MCP_TOKEN"],
            args.collection,
            args.record_id,
            args.output_dir,
            run_timeout=args.run_timeout,
        )
    )
    summary["embedding"] = exercise_embedding(
        args.api_endpoint,
        os.environ["GEONEMO_API_TOKEN"],
        args.collection,
        args.record_id,
        args.profile_id,
        args.connection_id,
    )
    save(args.output_dir, "summary.json", summary)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()

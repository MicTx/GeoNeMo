#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise production MCP source, detection, and report consumption."""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from mcp import Client

from geonemo.mcp.auth import authenticated_mcp_transport
from geonemo.mcp.timeouts import canary_read_timeout_seconds

MAX_PAGES = 250

REQUIRED_TOOLS = frozenset(
    {
        "catalog_get_record",
        "sentinel_2_vessel_detection_start",
        "vessel_detection_get_status",
        "vessel_detection_get_result",
        "vessel_detection_render_report",
    }
)


class _Timings:
    def __init__(self, sensor: str) -> None:
        self.sensor = sensor
        self.seconds: dict[str, float] = {}

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        started = time.monotonic()
        self._progress(name, "started", 0.0)
        outcome = "failed"
        try:
            yield
            outcome = "passed"
        finally:
            elapsed = time.monotonic() - started
            self.seconds[name] = elapsed
            self._progress(name, outcome, elapsed)

    def _progress(self, stage: str, outcome: str, seconds: float) -> None:
        print(
            json.dumps(
                {"sensor": self.sensor, "stage": stage, "seconds": seconds, "outcome": outcome},
                sort_keys=True,
            ),
            file=sys.stderr,
            flush=True,
        )


def _structured(response: Any, operation: str) -> dict[str, Any]:
    payload = response.structured_content
    if response.is_error or not isinstance(payload, dict):
        error = payload.get("error") if isinstance(payload, dict) else None
        detail = error.get("message") if isinstance(error, dict) else None
        raise RuntimeError(f"{operation} failed" + (f": {detail}" if detail else ""))
    return payload


def validate_capabilities(tools: list[Any], *, sensor: str = "sentinel-2") -> None:
    required = (REQUIRED_TOOLS - {"sentinel_2_vessel_detection_start"}) | {
        f"sentinel_{sensor[-1]}_vessel_detection_start"
    }
    missing = required - {item.name for item in tools}
    if missing:
        raise RuntimeError("required MCP tools unavailable: " + ", ".join(sorted(missing)))


async def _wait_for_succeeded(
    client: Client, run_id: str, *, max_polls: int, poll_interval: float
) -> dict[str, Any]:
    for _ in range(max_polls):
        run = _structured(
            await client.call_tool("vessel_detection_get_status", {"run_id": run_id}),
            "Vessel canary status poll",
        )
        if run["status"] == "succeeded":
            return run
        if run["status"] in {"failed", "cancelled"}:
            raise RuntimeError(f"Vessel canary ended in {run['status']}")
        await asyncio.sleep(poll_interval)
    raise RuntimeError("Vessel canary did not reach a terminal state")


async def _all_result_pages(client: Client, run_id: str) -> list[dict[str, Any]]:
    pages: list[dict[str, Any]] = []
    cursor: str | None = None
    seen_cursors: set[str] = set()
    candidate_ids: set[str] = set()
    total: int | None = None
    source: dict[str, Any] | None = None
    provenance: dict[str, Any] | None = None
    while True:
        page = _structured(
            await client.call_tool(
                "vessel_detection_get_result",
                {"run_id": run_id, "cursor": cursor, "limit": 200},
            ),
            "Vessel canary result page",
        )
        if page.get("run_id") != run_id:
            raise RuntimeError("result page changed the canary run identity")
        if total is None:
            total, source, provenance = page["total"], page["source"], page["provenance"]
        elif (page["total"], page["source"], page["provenance"]) != (total, source, provenance):
            raise RuntimeError("result pagination changed total or provenance")
        for candidate in page["detections"]:
            candidate_id = candidate["id"]
            if candidate_id in candidate_ids:
                raise RuntimeError("result pagination repeated a candidate ID")
            candidate_ids.add(candidate_id)
        pages.append(page)
        next_cursor = page.get("next_cursor")
        if next_cursor is None:
            break
        if next_cursor in seen_cursors or len(pages) >= MAX_PAGES:
            raise RuntimeError("result pagination did not terminate safely")
        seen_cursors.add(next_cursor)
        cursor = next_cursor
    if total != len(candidate_ids):
        raise RuntimeError("cursor-exhausted candidate count differs from detector total")
    return pages


def _resource_bytes(result: Any) -> bytes:
    parts = []
    for content in getattr(result, "contents", []):
        blob, text = getattr(content, "blob", None), getattr(content, "text", None)
        if isinstance(blob, (bytes, bytearray)):
            parts.append(bytes(blob))
        elif isinstance(blob, str):
            parts.append(base64.b64decode(blob, validate=True))
        elif isinstance(text, str):
            parts.append(text.encode())
    if not parts:
        raise RuntimeError("report resource returned no readable content")
    return b"".join(parts)


async def _verify_visual_report(
    client: Client, run_id: str, *, timings: _Timings | None = None
) -> dict[str, Any]:
    timings = timings or _Timings("sentinel-2")
    with timings.stage("render"):
        report = _structured(
            await client.call_tool("vessel_detection_render_report", {"run_id": run_id}),
            "Vessel visual report",
        )
        if report.get("run_id") != run_id:
            raise RuntimeError("visual report belongs to a different run")
        resources = report.get("resources")
        if not isinstance(resources, list):
            raise RuntimeError("visual report omitted its resource links")
    by_name = {item.get("name"): item for item in resources if isinstance(item, dict)}
    consumed = []
    # Services owns hashes, sizes, provenance, and output limits. Exercise the
    # resources consumers need without redownloading sheets or a second manifest.
    for name in ("report.html", "overview.png"):
        with timings.stage(f"read_{name}"):
            resource = by_name.get(name)
            if not resource or not resource.get("resource_uri"):
                raise RuntimeError(f"visual report omitted the {name} resource link")
            try:
                payload = _resource_bytes(await client.read_resource(resource["resource_uri"]))
            except Exception as exc:
                raise RuntimeError(f"visual report {name} could not be read: {exc}") from exc
            if name == "overview.png" and not payload.startswith(b"\x89PNG\r\n\x1a\n"):
                raise RuntimeError("visual report overview.png is not readable PNG content")
            if name == "report.html" and b"<html" not in payload.lower():
                raise RuntimeError("visual report report.html is not readable HTML content")
            consumed.append({"name": name, "byte_size": len(payload)})
    return {"resources": consumed}


async def check(
    endpoint: str,
    collection: str,
    record_id: str,
    deployment_sha: str,
    *,
    deployment_job_id: str,
    max_polls: int = 120,
    poll_interval: float = 5.0,
    sensor: str = "sentinel-2",
    all_results: bool = False,
) -> dict[str, Any]:
    if sensor not in {"sentinel-1", "sentinel-2"}:
        raise ValueError("unsupported vessel sensor")
    if not deployment_job_id.isascii() or not deployment_job_id.isdecimal():
        raise ValueError("deployment job ID must be numeric")
    key = f"production-s{sensor[-1]}-canary-{deployment_sha}-{deployment_job_id}"
    if len(key) > 256:
        raise ValueError("canary identity exceeds the idempotency key limit")
    sensor_number = sensor[-1]
    timings = _Timings(sensor)
    async with Client(
        authenticated_mcp_transport(endpoint, os.environ["GEONEMO_MCP_TOKEN"])
        if os.environ.get("GEONEMO_MCP_TOKEN")
        else endpoint,
        read_timeout_seconds=canary_read_timeout_seconds(),
    ) as client:
        with timings.stage("capabilities"):
            validate_capabilities((await client.list_tools()).tools, sensor=sensor)
        with timings.stage("catalog"):
            exact = _structured(
                await client.call_tool(
                    "catalog_get_record", {"collection": collection, "record_id": record_id}
                ),
                "Vessel canary exact record read",
            )
            if exact.get("collection") != collection or exact.get("id") != record_id:
                raise RuntimeError("exact catalog read changed the configured canary identity")
        with timings.stage("detection_submit"):
            started = _structured(
                await client.call_tool(
                    f"sentinel_{sensor_number}_vessel_detection_start",
                    {
                        "collection": collection,
                        "record_id": record_id,
                        "idempotency_key": key,
                    },
                ),
                "Vessel canary start",
            )
            run_id = started["id"]
        with timings.stage("detection_wait"):
            terminal = await _wait_for_succeeded(
                client, run_id, max_polls=max_polls, poll_interval=poll_interval
            )
            source = terminal.get("source") or {}
            if source.get("collection") != collection or source.get("record_id") != record_id:
                raise RuntimeError("terminal run changed the configured canary source")
        with timings.stage("results"):
            if all_results:
                pages = await _all_result_pages(client, run_id)
                first = pages[0]
                if (
                    first["sensor"] != sensor
                    or first["source"]["collection"] != collection
                    or first["source"]["record_id"] != record_id
                ):
                    raise RuntimeError("result source differs from the configured canary")
                result = {
                    "pages": len(pages),
                    "total": first["total"],
                    "source": first["source"],
                    "provenance": first["provenance"],
                }
            else:
                first = _structured(
                    await client.call_tool(
                        "vessel_detection_get_result", {"run_id": run_id, "limit": 1}
                    ),
                    "Vessel canary result read",
                )
                if first.get("run_id") != run_id:
                    raise RuntimeError("result belongs to a different run")
                result = {"total": first["total"], "sample_candidates": len(first["detections"])}
        visual = await _verify_visual_report(client, run_id, timings=timings)
    return {
        "schema_version": "geonemo-production-mcp-canary/v1",
        "status": "passed",
        "deployment_sha": deployment_sha,
        "deployment_job_id": deployment_job_id,
        "sensor": sensor,
        "source": {"collection": collection, "record_id": record_id},
        "run_id": run_id,
        "result": result,
        "visual_report": visual,
        "timings_seconds": timings.seconds,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8200/mcp")
    parser.add_argument("--sensor", choices=("sentinel-1", "sentinel-2"), default="sentinel-2")
    parser.add_argument(
        "--all-results",
        action="store_true",
        help="Exhaust result pages for separately authorized release acceptance",
    )
    parser.add_argument("--collection", required=True)
    parser.add_argument("--record-id", required=True)
    parser.add_argument("--deployment-sha", required=True)
    parser.add_argument("--deployment-job-id", required=True)
    args = parser.parse_args()
    report = asyncio.run(
        check(
            args.endpoint,
            args.collection,
            args.record_id,
            args.deployment_sha,
            deployment_job_id=args.deployment_job_id,
            sensor=args.sensor,
            all_results=args.all_results,
        )
    )
    print(json.dumps(report, sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()

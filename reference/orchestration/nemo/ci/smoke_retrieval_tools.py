#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify an encoder through shared retrieval and the deployment's injected scope."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import struct
from pathlib import Path

from geonemo_services_client.retrieval import (
    Identifier,
    RetrievalArtifact,
    RetrievalJobView,
    SourceResolve,
)
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from pydantic import BaseModel, ConfigDict


class SmokeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    corpus_id: Identifier
    source: SourceResolve
    space_id: Identifier
    request_id: Identifier
    job_id: Identifier | None = None


REQUIRED_TOOLS = {
    "retrieval_contracts",
    "retrieval_resolve_source",
    "retrieval_create_corpus",
    "retrieval_submit",
    "retrieval_job",
    "retrieval_artifact",
}


async def verify_session(session, request: SmokeRequest) -> dict:
    """Read an asynchronous job once; only verified originals establish a pass."""
    tools = {tool.name for tool in (await session.list_tools()).tools}
    if not REQUIRED_TOOLS.issubset(tools):
        raise ValueError("runtime scope has not granted the shared retrieval smoke tools")

    async def call(name, arguments):
        result = await session.call_tool(name, arguments)
        if result.isError or not isinstance(result.structuredContent, dict):
            raise ValueError(f"{name} did not return a successful structured result")
        return result.structuredContent

    contracts = await call("retrieval_contracts", {})
    space = next(
        (space for space in contracts["spaces"] if space["id"] == request.space_id), None
    )
    if space is None:
        raise ValueError("requested embedding space is not enabled")
    resolved = await call(
        "retrieval_resolve_source", {"request": request.source.model_dump(mode="json")}
    )
    if request.job_id is None:
        await call(
            "retrieval_create_corpus",
            {"corpus_id": request.corpus_id, "sources": [resolved["source"]]},
        )
        submitted = await call(
            "retrieval_submit",
            {
                "corpus_id": request.corpus_id,
                "source_key": resolved["source_key"],
                "space_id": request.space_id,
                "request_id": request.request_id,
            },
        )
        job_id = submitted["id"]
    else:
        job_id = request.job_id
    job = RetrievalJobView.model_validate(
        await call("retrieval_job", {"corpus_id": request.corpus_id, "job_id": job_id})
    ).model_dump(mode="json")
    if job["id"] != job_id or job["corpus_id"] != request.corpus_id:
        raise ValueError("retrieval returned a different job")
    summary = {
        "corpus_id": request.corpus_id,
        "job_id": job_id,
        "state": job["state"],
        "stage": job["stage"],
        "originals_verified": False,
        "artifacts": [],
    }
    if job["state"] in {"failed", "cancelled"}:
        raise ValueError(f"retrieval job is {job['state']}")
    if not job.get("artifact_ids"):
        return summary
    for artifact_id in job["artifact_ids"]:
        arguments = {
            "corpus_id": request.corpus_id,
            "artifact_id": artifact_id,
            "require_current": True,
        }
        original = await call("retrieval_artifact", arguments)
        artifact = RetrievalArtifact.model_validate(original)
        if (
            artifact.artifact_id != artifact_id
            or artifact.space_id != request.space_id
            or artifact.source.model_dump(mode="json") != resolved["source"]
            or len(artifact.values) != space["dimension"]
            or artifact.dtype != space["dtype"]
            or artifact.recipe_id != space["preparation_id"]
            or not all(math.isfinite(value) for value in artifact.values)
        ):
            raise ValueError("artifact source, space or dimension differs from the request")
        encoding = "<" + ("f" if artifact.dtype == "float32" else "d") * len(artifact.values)
        digest = hashlib.sha256(struct.pack(encoding, *artifact.values)).hexdigest()
        if digest != artifact.vector_digest:
            raise ValueError("original vector checksum differs from the artifact receipt")
        if await call("retrieval_artifact", arguments) != original:
            raise ValueError("retained original differs between exact reads")
        summary["artifacts"].append(
            {
                "artifact_id": artifact_id,
                "space_id": artifact.space_id,
                "dimension": len(artifact.values),
                "vector_digest": artifact.vector_digest,
            }
        )
    summary["originals_verified"] = True
    return summary


async def verify(scope_file: Path, request: dict) -> dict:
    body = SmokeRequest.model_validate(request)
    params = StdioServerParameters(
        command="geonemo-tools", args=["--scope-file", str(scope_file)], env=dict(os.environ)
    )
    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        return await verify_session(session, body)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-file", type=Path, default=Path("/tmp/nemo/geonemo-scope.json"))
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = asyncio.run(verify(args.scope_file, json.loads(args.request.read_text())))
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))
    return 0 if result["originals_verified"] else 3


if __name__ == "__main__":
    raise SystemExit(main())

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run with PYTHONPATH=.build/server-src (ci/server_packages.py --link); no services or models."""

from __future__ import annotations

import json
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

from .artifacts import FilesystemArtifacts
from .contracts import EmbeddingSpace, Recipe
from .exact import ExactIndex
from .host import RetrievalHost
from .pipeline import artifact_ref
from .reference import FixtureEncoder, MemorySources, TextChunks
from .registry import MemoryRegistry
from .retrieval import RetrievalProfile


def run(root: Path):
    sources = MemorySources()
    source = sources.add("gkb", "example-document", b"A coastal observation with exact provenance.")
    recipe = Recipe("text-chunks", "offline-example-v1", "text/plain", "text/utf8-v1")
    space = EmbeddingSpace("synthetic-offline-fixture", "fixture-v1", recipe.id, 8)
    artifacts, index = FilesystemArtifacts(root), ExactIndex()
    profile = RetrievalProfile((space.id,))
    host = RetrievalHost(
        MemoryRegistry(),
        artifacts,
        index,
        {"gkb": sources},
        [recipe],
        [space],
        [profile],
        {recipe.preparer: TextChunks()},
        {space.id: FixtureEncoder()},
        # These callbacks admit only this explicitly synthetic offline example.
        authorize=lambda *args: None,
        execution_grant=lambda *args: "explicit-offline-fixture",
        admit=lambda *args: nullcontext(),
        query_admit=lambda *args: nullcontext(),
        maintenance_admit=lambda *args: nullcontext(),
    )
    lifecycle = host.lifecycle
    lifecycle.create_corpus("example")
    lifecycle.reconcile("example", [source], initial=True)
    job = lifecycle.submit(
        "example",
        source=source,
        recipe_id=recipe.id,
        space_id=space.id,
        grant_id="explicit-offline-fixture",
        idempotency_key="example-request",
    )
    host.run_once()
    completed = lifecycle.job("example", job["id"])
    artifact = artifact_ref(completed["receipts"]["artifacts"][0])
    reader = host.service.reader
    snapshot = reader.snapshot("example", profile)
    return reader.search(
        "example", profile, {space.id: artifacts.read(artifact, space)}, snapshot_id=snapshot
    )


if __name__ == "__main__":
    with TemporaryDirectory(prefix="geonemo-retrieval-example-") as directory:
        print(json.dumps({"fixture": "synthetic, offline only", **run(Path(directory))}, indent=2))

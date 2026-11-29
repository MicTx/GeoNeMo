# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Streaming, grep-friendly exports of canonical GKB artifacts."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

from .repository import KnowledgeRepository

ExportFormat = str


def iter_export(
    repository: KnowledgeRepository,
    *,
    project_id: str | None = None,
    format: ExportFormat = "corpus",
) -> Iterator[str]:
    for artifact in repository.iter_artifacts(project_id=project_id):
        if format == "jsonl":
            yield (
                json.dumps(
                    {
                        "artifact_id": artifact.artifact_id,
                        "content_hash": artifact.content_hash,
                        "schema_version": artifact.schema_version,
                        "metadata": artifact.metadata,
                        "markdown": artifact.markdown,
                    },
                    sort_keys=True,
                )
                + "\n"
            )
        elif format == "corpus":
            yield (
                f"<!-- GKB-ARTIFACT id={artifact.artifact_id} "
                f"sha256={artifact.content_hash} -->\n\n"
            )
            yield artifact.markdown
            yield "\n<!-- /GKB-ARTIFACT -->\n\n"
        else:
            raise ValueError("format must be 'corpus' or 'jsonl'")


def export_directory(
    repository: KnowledgeRepository,
    output: str | Path,
    *,
    project_id: str | None = None,
) -> int:
    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    count = 0
    for artifact in repository.iter_artifacts(project_id=project_id):
        path = root / f"{artifact.artifact_id}.md"
        path.write_text(artifact.markdown, encoding="utf-8")
        count += 1
    return count

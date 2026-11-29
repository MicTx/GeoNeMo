# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic lineage-backed run and daily knowledge summaries."""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from dataclasses import replace
from datetime import UTC, date, datetime
from typing import Any

from .artifacts import (
    ArtifactDraft,
    EvidenceRef,
    KnowledgeArtifact,
    Source,
    stable_artifact_id,
)
from .repository import FilesystemKnowledgeRepository, PackRange


def _summary_finding(artifacts: list[KnowledgeArtifact]) -> str:
    lines = [
        f"This synthesis covers {len(artifacts)} canonical knowledge artifact(s).",
        "",
        "### Source findings",
    ]
    for artifact in artifacts:
        metadata = artifact.metadata
        lines.append(
            f"- **{metadata['title']}** ({metadata['kind']}, "
            f"confidence {float(metadata['confidence']):.2f}): {metadata['summary']} "
            f"`{artifact.artifact_id}`"
        )
    return "\n".join(lines)


def build_run_summary(
    artifacts: list[KnowledgeArtifact],
    *,
    project_id: str,
    run_id: str,
) -> ArtifactDraft:
    selected = [
        artifact
        for artifact in artifacts
        if artifact.metadata.get("document_type") == "finding"
        and str((artifact.metadata.get("run") or {}).get("id") or "") == run_id
    ]
    if not selected:
        raise ValueError(f"run {run_id!r} has no finding artifacts")
    selected.sort(key=lambda item: (item.metadata["created_at"], item.artifact_id))
    scope = f"run-summary:{project_id}:{run_id}"
    confidence = sum(float(item.metadata["confidence"]) for item in selected) / len(selected)
    created_at = max(
        datetime.fromisoformat(str(item.metadata["created_at"]).replace("Z", "+00:00"))
        for item in selected
    )
    return ArtifactDraft(
        artifact_id=stable_artifact_id(scope),
        document_type="summary",
        kind="inference",
        project_id=project_id,
        title=f"Run summary: {run_id}",
        summary=f"Synthesis of {len(selected)} findings produced by run {run_id}.",
        source=Source("gkb.run-summary", "1"),
        created_at=created_at,
        confidence=min(0.95, confidence),
        finding=_summary_finding(selected),
        evidence=[
            EvidenceRef(f"gkb://artifact/{item.artifact_id}", role="source")
            for item in selected
        ],
        limitations=[
            "This deterministic summary preserves submitted titles and summaries; "
            "it does not independently re-evaluate the source evidence."
        ],
        derived_from=[item.artifact_id for item in selected],
        run={"id": run_id, "agent": "gkb-summary-worker"},
        extensions={
            "gkb.summary/v1": {
                "scope": "run",
                "source_count": len(selected),
                "generator": "deterministic-v1",
            }
        },
    )


def build_daily_summaries(
    artifacts: list[KnowledgeArtifact],
    *,
    project_id: str,
    day: date,
) -> list[ArtifactDraft]:
    groups: dict[str, list[KnowledgeArtifact]] = defaultdict(list)
    daily: list[KnowledgeArtifact] = []
    for artifact in artifacts:
        metadata = artifact.metadata
        if metadata.get("document_type") != "finding":
            continue
        daily.append(artifact)
        groups[str(metadata.get("subject") or "uncategorized")].append(artifact)

    drafts: list[ArtifactDraft] = []
    if daily:
        daily.sort(key=lambda item: (item.metadata["created_at"], item.artifact_id))
        confidence = sum(float(item.metadata["confidence"]) for item in daily) / len(daily)
        drafts.append(
            ArtifactDraft(
                artifact_id=stable_artifact_id(
                    f"daily-project-summary:{project_id}:{day.isoformat()}"
                ),
                document_type="summary",
                kind="inference",
                project_id=project_id,
                title=f"Daily project summary — {day.isoformat()}",
                summary=(
                    f"Synthesis of {len(daily)} finding(s) across project {project_id} "
                    f"for {day.isoformat()}."
                ),
                source=Source("gkb.daily-summary", "1"),
                created_at=datetime(
                    day.year,
                    day.month,
                    day.day,
                    23,
                    59,
                    59,
                    999999,
                    tzinfo=UTC,
                ),
                confidence=min(0.95, confidence),
                finding=_summary_finding(daily),
                evidence=[
                    EvidenceRef(f"gkb://artifact/{item.artifact_id}", role="source")
                    for item in daily
                ],
                limitations=[
                    "This deterministic daily project summary does not resolve "
                    "contradictions or independently inspect source evidence."
                ],
                derived_from=[item.artifact_id for item in daily],
                valid_time={
                    "from": f"{day.isoformat()}T00:00:00Z",
                    "to": f"{day.isoformat()}T23:59:59.999999Z",
                },
                extensions={
                    "gkb.summary/v1": {
                        "scope": "daily-project",
                        "source_count": len(daily),
                        "generator": "deterministic-v1",
                    }
                },
            )
        )
    for subject, selected in sorted(groups.items()):
        selected.sort(key=lambda item: (item.metadata["created_at"], item.artifact_id))
        scope = f"daily-summary:{project_id}:{day.isoformat()}:{subject}"
        confidence = sum(float(item.metadata["confidence"]) for item in selected) / len(selected)
        drafts.append(
            ArtifactDraft(
                artifact_id=stable_artifact_id(scope),
                document_type="summary",
                kind="inference",
                project_id=project_id,
                title=f"Daily summary: {subject} — {day.isoformat()}",
                summary=(
                    f"Synthesis of {len(selected)} {subject} finding(s) for "
                    f"{day.isoformat()}."
                ),
                source=Source("gkb.daily-summary", "1"),
                created_at=datetime(
                    day.year,
                    day.month,
                    day.day,
                    23,
                    59,
                    59,
                    999999,
                    tzinfo=UTC,
                ),
                confidence=min(0.95, confidence),
                finding=_summary_finding(selected),
                evidence=[
                    EvidenceRef(f"gkb://artifact/{item.artifact_id}", role="source")
                    for item in selected
                ],
                limitations=[
                    "This deterministic daily summary does not resolve contradictions "
                    "or independently inspect source evidence."
                ],
                derived_from=[item.artifact_id for item in selected],
                valid_time={
                    "from": f"{day.isoformat()}T00:00:00Z",
                    "to": f"{day.isoformat()}T23:59:59.999999Z",
                },
                subject=subject,
                extensions={
                    "gkb.summary/v1": {
                        "scope": "daily",
                        "source_count": len(selected),
                        "generator": "deterministic-v1",
                    }
                },
            )
        )
    return drafts


def materialize_daily_summaries(
    repository: FilesystemKnowledgeRepository,
    sink: Any,
    *,
    project_id: str,
    day: date,
) -> list[str]:
    """Commit daily summaries and publish filesystem-native views beside the packs."""

    day_root = (
        repository.root
        / "projects"
        / project_id
        / "days"
        / f"{day:%Y}"
        / f"{day:%m}"
        / f"{day:%d}"
    )
    index_path = day_root / "artifacts.idx.jsonl"
    if not index_path.is_file():
        raise ValueError(f"compacted day index is missing: {index_path}")
    artifacts: list[KnowledgeArtifact] = []
    for line in index_path.read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        row = json.loads(line)
        artifact = repository.get_uri(
            PackRange(
                day_root / str(row["pack"]),
                int(row["offset"]),
                int(row["length"]),
                str(row["sha256"]),
            ).uri()
        )
        if artifact is None:
            raise ValueError(f"packed summary source is missing: {row['artifact_id']}")
        artifacts.append(artifact)

    drafts = build_daily_summaries(artifacts, project_id=project_id, day=day)
    artifacts_by_id = {artifact.artifact_id: artifact for artifact in artifacts}
    summary_ids: list[str] = []
    summary_records: list[dict[str, str]] = []
    for draft in drafts:
        lineage_bytes = (
            json.dumps(
                {
                    "gkb_lineage_manifest_schema": "1.0",
                    "project_id": project_id,
                    "summary_artifact_id": draft.artifact_id,
                    "source_artifact_ids": draft.derived_from,
                },
                sort_keys=True,
                separators=(",", ":"),
            )
            + "\n"
        ).encode("utf-8")
        if len(draft.derived_from) > 1000 or len(lineage_bytes) > 256 * 1024:
            digest = hashlib.sha256(lineage_bytes).hexdigest()
            relative = f"lineage/lineage-{digest}.json"
            repository._atomic_write(day_root / relative, lineage_bytes)
            extensions = dict(draft.extensions)
            summary_extension = dict(extensions.get("gkb.summary/v1") or {})
            summary_extension["lineage_manifest"] = {
                "uri": (
                    f"gkb-lineage://{project_id}/{day.isoformat()}/{digest}"
                ),
                "path": relative,
                "sha256": digest,
                "source_count": len(draft.derived_from),
            }
            extensions["gkb.summary/v1"] = summary_extension
            preview = [
                artifacts_by_id[artifact_id]
                for artifact_id in draft.derived_from[:100]
                if artifact_id in artifacts_by_id
            ]
            finding = _summary_finding(preview)
            omitted = len(draft.derived_from) - len(preview)
            if omitted > 0:
                finding += (
                    f"\n\n{omitted} additional source finding(s) are retained in "
                    "the immutable lineage manifest and canonical source artifacts."
                )
            draft = replace(
                draft,
                finding=finding,
                derived_from=[],
                evidence=[
                    EvidenceRef(
                        f"gkb-lineage://{project_id}/{day.isoformat()}/{digest}",
                        role="source-manifest",
                        media_type="application/json",
                    )
                ],
                extensions=extensions,
            )
        result = sink.contribute(
            draft,
            idempotency_key=f"daily-summary:{project_id}:{day.isoformat()}:{draft.subject}",
        )
        artifact = sink.get(result.artifact_id)
        if artifact is None:
            raise ValueError(f"committed daily summary cannot be read: {result.artifact_id}")
        if draft.subject:
            slug = re.sub(r"[^A-Za-z0-9._-]+", "-", draft.subject).strip("-") or "subject"
            path = day_root / "summaries" / "subjects" / f"{slug}.md"
            if path.exists() and path.read_bytes() != artifact.markdown.encode():
                slug += "-" + hashlib.sha256(draft.subject.encode()).hexdigest()[:8]
                path = day_root / "summaries" / "subjects" / f"{slug}.md"
        else:
            path = day_root / "summaries" / "project.md"
        repository._atomic_write(path, artifact.markdown.encode())
        summary_ids.append(artifact.artifact_id)
        summary_records.append(
            {
                "artifact_id": artifact.artifact_id,
                "sha256": artifact.content_hash,
                "path": path.relative_to(day_root).as_posix(),
            }
        )
    complete = (
        json.dumps(
            {
                "gkb_daily_summary_view_schema": "1.0",
                "project_id": project_id,
                "day": day.isoformat(),
                "summaries": summary_records,
            },
            sort_keys=True,
            indent=2,
        )
        + "\n"
    ).encode()
    repository._atomic_write(day_root / "summaries" / "complete.json", complete)
    return summary_ids

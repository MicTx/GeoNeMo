# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The checks of what an agent's durable task publishes about Ship detections (#95, P213).

The maritime pack registers ``check_publication`` with core (``part.py``). Core's durable
calls run it before a durable task's first publication attempt is frozen
(``durable_calls.freeze_publication``):

- a Ship detection finding must match the complete, authoritative pages of its succeeded
  detector run in the task's collections, and replaces an earlier finding of the same
  record that read different product bytes (``supersedes``); a finding already saved under
  the same identity is published from its saved bytes;
- a regional Ship assessment must match the exact findings it was derived from
  (``regional_evidence.py``).

The agent service ran these checks when it held durable calls (P29); they read only the
toolkit's stores and the scope of the task's agent instance, which the orchestration's
admission carries, so they moved here with no change in what they accept or refuse.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import yaml

from geonemo.core.conflicts import ConflictError
from geonemo.knowledge.gkb.artifacts import KnowledgeArtifact
from geonemo.packs.maritime.client import ship

from .regional_evidence import validate_assessment


def validate_detection(runtime: Any, instance: Any, artifact: Any) -> None:
    """Compare all candidates and provenance with authoritative complete pages."""
    detection = artifact.metadata.get("extensions", {}).get(ship.DETECTION)
    if detection is None:
        return
    ship.validate_ship_extensions(artifact.metadata["extensions"])
    run = runtime.vessel_detection_store.get_run(
        detection["run_id"], project_id=instance.project_id
    )
    if run.source.collection not in instance.collections or run.status != "succeeded":
        raise ConflictError("finding source is outside the succeeded scoped detector")
    pages, candidates, cursor = [], [], None
    first = None
    while True:
        page = runtime.vessel_detection_store.get_result(
            run.id,
            project_id=instance.project_id,
            limit=200,
            cursor=cursor,
        )
        first = first or page
        pages.append(ship.digest(page.model_dump(mode="json")))
        candidates.extend(row.model_dump(mode="json") for row in page.detections)
        cursor = page.next_cursor
        if cursor is None:
            break
    if (
        artifact.metadata["kind"] != "observation"
        or artifact.metadata["document_type"] != "finding"
        or detection["source"] != first.source.model_dump(mode="json")
        or detection["provenance"] != first.provenance.model_dump(mode="json")
        or detection["sensor"] != run.sensor.value
        or detection["total"] != first.total
        or detection["detections"] != candidates
        or detection["page_digests"] != pages
        or detection["limitations"] != list(first.limitations)
        or datetime.fromisoformat(detection["completed_at"].replace("Z", "+00:00"))
        != first.completed_at
    ):
        raise ConflictError("finding differs from complete authoritative detector evidence")


def _with_supersedes(runtime: Any, instance: Any, artifact: Any, detection: dict) -> Any:
    """A new finding supersedes the project's findings of the same record's other bytes."""
    source = detection["source"]
    supersedes = []
    for prior in runtime.repository.iter_artifacts(project_id=instance.project_id):
        old = prior.metadata.get("extensions", {}).get(ship.DETECTION)
        if (
            old
            and all(
                old["source"].get(key) == source.get(key) for key in ("collection", "record_id")
            )
            and any(
                old["source"].get(key) != source.get(key)
                for key in ("inventory_sha256", "tree_sha256")
            )
        ):
            supersedes.append(prior.artifact_id)
    if not supersedes:
        return artifact
    _, header, body = artifact.markdown.split("---", 2)
    metadata = yaml.safe_load(header)
    metadata["supersedes"] = sorted(set(supersedes))
    return KnowledgeArtifact.parse(
        "---\n" + yaml.safe_dump(metadata, sort_keys=False) + "---" + body
    )


def check_publication(runtime: Any, workload: Any, artifact: Any) -> Any:
    """The artifact a durable task's publication commits, once its evidence checks pass."""
    instance = workload.instance
    validate_detection(runtime, instance, artifact)
    validate_assessment(runtime, instance, artifact)
    detection = artifact.metadata.get("extensions", {}).get(ship.DETECTION)
    if not detection:
        return artifact
    saved = runtime.repository.get(artifact.artifact_id)
    if saved is None:
        return _with_supersedes(runtime, instance, artifact, detection)
    if saved.metadata.get("extensions", {}).get(ship.DETECTION, {}) != detection:
        raise ConflictError("saved finding identity has different detector evidence")
    return saved  # An unchanged result reuses the authoritative publication bytes.


__all__ = ["check_publication", "validate_detection"]

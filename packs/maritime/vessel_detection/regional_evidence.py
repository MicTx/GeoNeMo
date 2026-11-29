# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate regional acquisition evidence independently of any scheduler.

A durable task's regional Ship assessment must match the exact findings it was derived
from. The agent service ran this check when it held durable calls (P29); the maritime pack
runs it now, through its publication check (``publication.py``, decision P213).
"""

from datetime import UTC, datetime

from geonemo.core.conflicts import ConflictError
from geonemo.packs.maritime.client import ship

NAMESPACE = "geonemo.regional-ship-assessment/v1"


def utc(value):
    return datetime.fromisoformat(str(value).replace("Z", "+00:00")).astimezone(UTC).isoformat()


def finding_row(artifact):
    digest = ship.digest
    finding = artifact.metadata
    detection = finding["extensions"][ship.DETECTION]
    valid_time = finding.get("valid_time") or {}
    acquired = None
    if valid_time.get("from") and valid_time.get("to"):
        if utc(valid_time["from"]) == utc(valid_time["to"]):
            acquired = utc(valid_time["from"])
    profile = detection["provenance"]
    return {
        "artifact_id": artifact.artifact_id,
        "source": {key: detection["source"][key] for key in ("collection", "record_id")},
        "acquired_at": acquired,
        "retained_candidate_count": detection["total"],
        "source_footprint_sha256": digest(finding["geometry"]) if finding.get("geometry") else None,
        "detector_profile_sha256": digest(
            {
                key: profile[key]
                for key in (
                    "model",
                    "model_revision",
                    "checkpoint_sha256",
                    "preprocessing_profile",
                    "worker_image",
                )
            }
        ),
        "catalog_cloud_cover": (finding.get("measures", {}).get("catalog_cloud_cover") or {}).get(
            "value"
        ),
        "analysis_digest": detection["analysis_digest"],
        "limitations": detection["limitations"],
    }


def validate_assessment(runtime, instance, artifact):
    extension = artifact.metadata.get("extensions", {}).get(NAMESPACE)
    if extension is None:
        return
    digest, DETECTION = ship.digest, ship.DETECTION
    ids = artifact.metadata.get("derived_from", [])
    if (
        artifact.metadata["kind"] != "inference"
        or artifact.metadata["document_type"] != "summary"
        or not ids
        or len(ids) > 200
        or len(set(ids)) != len(ids)
        or extension.get("source_artifact_ids") != sorted(ids)
        or extension.get("source_count") != len(ids)
        or extension.get("source_set_sha256") != digest(sorted(ids))
        or extension.get("ordering_time_basis") != "source_acquisition_time"
    ):
        raise ConflictError("regional report has invalid exact evidence identities")
    expected = {}
    for identifier in ids:
        finding = runtime.repository.get(identifier)
        if finding is None or finding.metadata["project_id"] != instance.project_id:
            raise ConflictError("regional evidence is outside project authority")
        if DETECTION not in finding.metadata.get("extensions", {}):
            raise ConflictError("regional evidence lacks complete detection evidence")
        # Canonical finding bytes are authoritative after publication, including
        # after detector/source eviction. Never depend on temporary run records.
        ship.validate_ship_extensions(finding.metadata["extensions"])
        if (
            finding.metadata["extensions"][DETECTION]["source"]["collection"]
            not in instance.collections
        ):
            raise ConflictError("regional evidence is outside collection authority")
        expected[identifier] = finding_row(finding)
    series = extension.get("series")
    if (
        not isinstance(series, list)
        or len(series) != len(expected)
        or {row.get("artifact_id"): row for row in series} != expected
    ):
        raise ConflictError("regional counts or acquisition times differ from exact findings")
    changes = extension.get("changes")
    if not isinstance(changes, list) or len(changes) > len(expected):
        raise ConflictError("regional report has invalid comparison evidence")
    for change in changes:
        before, after = (
            expected.get(change.get(key)) for key in ("before_artifact_id", "after_artifact_id")
        )
        if (
            not before
            or not after
            or not before["acquired_at"]
            or not after["acquired_at"]
            or before["acquired_at"] >= after["acquired_at"]
            or not before["source_footprint_sha256"]
            or before["source_footprint_sha256"] != after["source_footprint_sha256"]
            or before["detector_profile_sha256"] != after["detector_profile_sha256"]
            or change.get("before_acquired_at") != before["acquired_at"]
            or change.get("after_acquired_at") != after["acquired_at"]
            or change.get("candidate_count_delta")
            != after["retained_candidate_count"] - before["retained_candidate_count"]
            or change.get("coverage_comparison")
            != "identical_catalog_footprint_and_detector_profile; observable_coverage_unknown"
        ):
            raise ConflictError("regional comparison differs from qualified evidence")
    # Missing observations can be described but cannot invent an out-of-scope source.
    for outcome in extension.get("outcomes", []):
        if (
            outcome.get("collection") not in instance.collections
            or outcome.get("status") == "complete"
        ):
            raise ConflictError("regional missing observation is outside scoped evidence")

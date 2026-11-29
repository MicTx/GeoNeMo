#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reduce exact saved findings and build an acquisition-time regional assessment."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import UTC, datetime

from validate_ship_artifact import (
    InputError,
    area_geometry,
    canonical_bytes,
    canonical_sha256,
    safe_ids,
    strict,
    string,
    timestamp,
    validate_artifact,
)

NAMESPACE = "geonemo.regional-ship-assessment/v1"
MAX_BYTES = 4 * 1024 * 1024


def utc(value):
    timestamp(value, "acquisition time")
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(UTC).isoformat()


def summarize(payload):
    payload = strict(payload, {"artifact_id", "artifact"}, set(), "input")
    identity = safe_ids([payload["artifact_id"]], "artifact_id")[0]
    artifact = payload["artifact"]
    if artifact.get("artifact_id") != identity:
        raise InputError("exact finding identity differs")
    validated = validate_artifact(artifact)
    detection = validated["known_extensions"].get("geonemo.ship-detection/v4")
    if detection is None or artifact.get("document_type") != "finding":
        raise InputError("regional evidence requires a complete saved detection finding")
    acquired = artifact.get("valid_time") or {}
    acquired_at = None
    if acquired.get("from") is not None and acquired.get("to") is not None:
        start, end = utc(acquired["from"]), utc(acquired["to"])
        if start == end:
            acquired_at = start
    geometry = artifact.get("geometry")
    footprint = None
    if geometry is not None:
        footprint = canonical_sha256(area_geometry(geometry, "source geometry"))
    provenance = detection["provenance"]
    return {
        "artifact_id": identity,
        "source": {key: detection["source"][key] for key in ("collection", "record_id")},
        "acquired_at": acquired_at,
        "retained_candidate_count": detection["total"],
        "source_footprint_sha256": footprint,
        "detector_profile_sha256": canonical_sha256({key: provenance[key] for key in (
            "model", "model_revision", "checkpoint_sha256", "preprocessing_profile", "worker_image"
        )}),
        "catalog_cloud_cover": (artifact.get("measures", {}).get("catalog_cloud_cover") or {}).get("value"),
        "analysis_digest": detection["analysis_digest"],
        "limitations": detection["limitations"],
    }


def build(payload):
    payload = strict(
        payload,
        {"rows", "outcomes", "criteria", "checkpoint_epoch", "artifact_id", "project_id", "created_at"},
        set(), "input",
    )
    rows = payload["rows"]
    if not isinstance(rows, list) or len(rows) > 200:
        raise InputError("assessment exceeds the bounded 200-finding report; truncation is forbidden")
    ids = safe_ids(sorted(row["artifact_id"] for row in rows), "finding identities")
    for row in rows:
        strict(row, {
            "artifact_id", "source", "acquired_at", "retained_candidate_count",
            "source_footprint_sha256", "detector_profile_sha256", "catalog_cloud_cover",
            "analysis_digest", "limitations",
        }, set(), "finding row")
        count = row["retained_candidate_count"]
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise InputError("candidate count must be a nonnegative integer")
        if row["acquired_at"] is not None:
            row["acquired_at"] = utc(row["acquired_at"])
    rows = sorted(rows, key=lambda row: (row["acquired_at"] or "~", row["artifact_id"]))
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row["acquired_at"] is not None and row["source_footprint_sha256"] is not None:
            groups[(row["source_footprint_sha256"], row["detector_profile_sha256"])][row["acquired_at"]].append(row)
    changes = []
    for group in sorted(groups):
        times = sorted(groups[group])
        for before_time, after_time in zip(times, times[1:]):
            before, after = groups[group][before_time], groups[group][after_time]
            # Duplicate scenes at one time are ambiguous. Neither sum nor silently choose one.
            if len(before) == len(after) == 1:
                changes.append({
                    "before_artifact_id": before[0]["artifact_id"],
                    "after_artifact_id": after[0]["artifact_id"],
                    "before_acquired_at": before_time,
                    "after_acquired_at": after_time,
                    "candidate_count_delta": after[0]["retained_candidate_count"] - before[0]["retained_candidate_count"],
                    "coverage_comparison": "identical_catalog_footprint_and_detector_profile; observable_coverage_unknown",
                })
    limitations = [
        "Counts describe retained full-image vessel candidates, not unique ships or polygon-clipped counts.",
        "Overlapping images and simultaneous observations may contain the same ships; counts are not summed.",
        "A source footprint does not establish analyzed or cloud-free observable coverage.",
        "Catalog cloud percentages do not establish comparable observable coverage; count deltas may reflect visibility or detector error.",
        "Changes compare distinct acquisition times only for identical catalog footprints and detector profiles.",
        "Missing acquisition times, missing footprints and ambiguous simultaneous scenes cannot support a direct count comparison.",
        "Failed, skipped or cancelled work is an explicit missing observation, never a zero-candidate observation.",
    ]
    evidence = {
        "ordering_time_basis": "source_acquisition_time",
        "source_count": len(rows), "source_artifact_ids": ids,
        "source_set_sha256": canonical_sha256(ids),
        "criteria": payload["criteria"], "checkpoint_epoch": payload["checkpoint_epoch"],
        "series": rows, "changes": changes, "outcomes": payload["outcomes"],
        "limitations": limitations,
    }
    lines = [
        f"Reviewed {len(rows)} complete saved image findings in acquisition-time order.",
        "", "| Acquired at (UTC) | Finding | Full-image candidates | Catalog cloud (%) |",
        "| --- | --- | ---: | ---: |",
    ]
    for row in rows:
        cloud = row["catalog_cloud_cover"]
        lines.append(f"| {row['acquired_at'] or 'unavailable'} | {row['artifact_id']} | {row['retained_candidate_count']} | {cloud if cloud is not None else 'unavailable'} |")
    lines.extend(["", "Observed candidate-count changes:"])
    for change in changes:
        delta = change["candidate_count_delta"]
        direction = "increased" if delta > 0 else "decreased" if delta < 0 else "was unchanged"
        lines.append(f"- From {change['before_acquired_at']} to {change['after_acquired_at']}, the count {direction} ({delta:+d}) for the same catalog footprint and detector profile; observable coverage remains unknown.")
    if not changes:
        lines.append("No direct temporal change can be established from these findings under the footprint, acquisition-time and detector-profile comparison rules.")
    lines.extend(["", *limitations])
    draft = {
        "artifact_id": safe_ids([payload["artifact_id"]], "artifact_id")[0],
        "project_id": string(payload["project_id"], "project_id", 128),
        "created_at": timestamp(payload["created_at"], "created_at"),
        "kind": "inference", "document_type": "summary",
        "title": "Regional vessel presence over acquisition time",
        "summary": f"{len(rows)} exact image findings and {len(changes)} qualified acquisition-time candidate-count comparisons.",
        "confidence": 1.0, "finding": "\n".join(lines),
        "source": {"name": "GeoNeMo exact saved vessel findings", "version": "1"},
        "derived_from": ids, "limitations": limitations,
        "extensions": {NAMESPACE: evidence},
    }
    if len(canonical_bytes(draft)) > 1_000_000:
        raise InputError("assessment exceeds canonical GKB bounds; truncation is forbidden")
    return {"draft": draft, "source_count": len(rows), "comparison_count": len(changes)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["summarize", "build"])
    args = parser.parse_args()
    try:
        raw = sys.stdin.buffer.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise InputError("input exceeds 4 MiB")
        payload = json.loads(raw)
        data = summarize(payload) if args.command == "summarize" else build(payload)
        result = {"ok": True, "status": "complete", "data": data, "warnings": [],
                  "truncated": False, "provenance": {"implementation": "build_regional_ship_report.py/1.0.0"}}
        sys.stdout.buffer.write(canonical_bytes(result) + b"\n")
        return 0
    except (InputError, ValueError, KeyError, TypeError) as exc:
        print(json.dumps({"ok": False, "status": "failed", "error": {"message": str(exc)}}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

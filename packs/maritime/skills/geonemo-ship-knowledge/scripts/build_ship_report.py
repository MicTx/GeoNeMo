#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a deterministic Ship report and idempotent no-write commit plan."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from typing import Any

from validate_ship_artifact import (
    InputError,
    bounded_json,
    canonical_bytes,
    canonical_sha256,
    strict,
    string,
    string_list,
    validate_artifact,
)

OBSERVATION = "geonemo.ship-observation/v4"
REPORT = "geonemo.ship-report/v1"
LINEAGE = "geonemo.ship-lineage/v1"
MAX_INPUT_BYTES = 64 * 1024 * 1024
MAX_OUTPUT_BYTES = 64 * 1024 * 1024
MAX_SOURCES = 100_000
MAX_CHUNK_IDS = 1_000
MAX_CHUNK_BYTES = 256 * 1024
SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def stable_id(scope: str) -> str:
    alphabet = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
    value = int.from_bytes(hashlib.sha256(scope.encode()).digest()[:16], "big")
    chars = ["0"] * 26
    for index in range(25, -1, -1):
        chars[index], value = alphabet[value & 31], value >> 5
    return "gkb_" + "".join(chars)


def idempotency_key(value: Any, label: str = "idempotency_key") -> str:
    key = string(value, label, 256)
    if any(ord(character) < 33 or ord(character) > 126 for character in key):
        raise InputError(f"{label} must contain 1-256 visible ASCII characters")
    return key


def derived_key(base: str, role: str, identity: str) -> str:
    return f"ship-report-{role}:{canonical_sha256({'base': base, 'identity': identity})}"


def lineage(ids: list[str]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    ordered = sorted(ids)
    source_hash = canonical_sha256(ordered)
    inline = {
        "source_count": len(ordered),
        "source_set_sha256": source_hash,
        "source_artifact_ids": ordered,
    }
    if len(ordered) <= MAX_CHUNK_IDS and len(canonical_bytes(inline)) <= MAX_CHUNK_BYTES:
        return [], inline
    groups: list[list[str]] = []
    current: list[str] = []
    for artifact_id in ordered:
        trial = current + [artifact_id]
        manifest = {
            "source_count": len(trial),
            "source_set_sha256": canonical_sha256(trial),
            "source_artifact_ids": trial,
        }
        if current and (len(trial) > MAX_CHUNK_IDS or len(canonical_bytes(manifest)) > MAX_CHUNK_BYTES):
            groups.append(current)
            current = [artifact_id]
        else:
            current = trial
    if current:
        groups.append(current)
    chunks: list[dict[str, Any]] = []
    for values in groups:
        extension = {
            "source_count": len(values),
            "source_set_sha256": canonical_sha256(values),
            "source_artifact_ids": values,
        }
        extension_hash = canonical_sha256(extension)
        artifact_id = stable_id("ship-lineage-chunk:" + extension_hash)
        draft = {
            "artifact_id": artifact_id,
            "kind": "assertion",
            "document_type": "lineage",
            "title": "Ship report lineage chunk",
            "summary": "Content-addressed exact observation lineage.",
            "confidence": 1.0,
            "finding": "This artifact records exact Ship report source identities.",
            "limitations": ["Internal lineage component."],
            "derived_from": values,
            "extensions": {LINEAGE: extension},
        }
        chunks.append({
            "artifact_id": artifact_id,
            "extension_sha256": extension_hash,
            "draft": draft,
        })
    root = {
        "source_count": len(ordered),
        "source_set_sha256": source_hash,
        "chunk_artifact_ids": [item["artifact_id"] for item in chunks],
        "chunk_hashes": [item["extension_sha256"] for item in chunks],
    }
    return chunks, root


def read_input() -> dict[str, Any]:
    raw = sys.stdin.buffer.read(MAX_INPUT_BYTES + 1)
    if len(raw) > MAX_INPUT_BYTES:
        raise InputError("input exceeds 64 MiB")
    try:
        payload = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise InputError("stdin must contain one JSON object") from exc
    payload = strict(
        payload,
        {"observations", "query", "limitations", "idempotency_key"},
        {"supersedes"},
        "input",
    )
    if not isinstance(payload["observations"], list) or not 1 <= len(payload["observations"]) <= MAX_SOURCES:
        raise InputError(f"observations must contain one through {MAX_SOURCES} exact artifacts")
    if not isinstance(payload["query"], dict):
        raise InputError("query must be an object")
    bounded_json(payload["query"], "query", 10_000)
    payload["limitations"] = string_list(payload["limitations"], "limitations", 1_000)
    payload["supersedes"] = string_list(payload.get("supersedes", []), "supersedes", MAX_SOURCES)
    if any(not SAFE_ID.fullmatch(value) for value in payload["supersedes"]):
        raise InputError("supersedes contains an unsafe artifact ID")
    if len(payload["supersedes"]) != len(set(payload["supersedes"])):
        raise InputError("supersedes contains duplicates")
    payload["idempotency_key"] = idempotency_key(payload["idempotency_key"])
    return payload


def observation_row(value: Any, index: int) -> tuple[str, dict[str, Any], list[str]]:
    row = strict(value, {"artifact_id", "artifact"}, set(), f"observations[{index}]")
    artifact_id = string(row["artifact_id"], f"observations[{index}].artifact_id", 128)
    if not SAFE_ID.fullmatch(artifact_id):
        raise InputError(f"observations[{index}].artifact_id is unsafe")
    artifact = row["artifact"]
    if not isinstance(artifact, dict):
        raise InputError(f"observations[{index}].artifact must be an exact-read object")
    if "artifact_id" in artifact and artifact["artifact_id"] != artifact_id:
        raise InputError(f"observations[{index}] exact artifact ID does not match")
    validated = validate_artifact(artifact, f"observations[{index}].artifact")
    observation = validated["known_extensions"].get(OBSERVATION)
    if observation is None:
        raise InputError(f"observations[{index}] lacks {OBSERVATION}")
    outer_limitations = artifact.get("limitations", [])
    if not isinstance(outer_limitations, list):
        raise InputError(f"observations[{index}].artifact.limitations must be an array")
    combined = list(dict.fromkeys(
        string_list(outer_limitations, f"observations[{index}].artifact.limitations", 128)
        + observation["limitations"]
    ))
    return artifact_id, observation, combined


def build(payload: dict[str, Any]) -> dict[str, Any]:
    validated = [observation_row(item, index) for index, item in enumerate(payload["observations"])]
    ids = [item[0] for item in validated]
    if len(ids) != len(set(ids)):
        raise InputError("observation artifact IDs must be unique")
    campaigns = {item[1]["campaign_id"] for item in validated}
    if len(campaigns) != 1:
        raise InputError("one Ship report must contain exactly one campaign_id")

    ordered = sorted(validated, key=lambda item: (item[1]["completed_at"], item[0]))
    series: list[dict[str, Any]] = []
    sensor_counts: dict[str, int] = {}
    strata: dict[tuple[str, str, str], dict[str, Any]] = {}
    all_limitations = list(payload["limitations"])
    for artifact_id, observation, limitations in ordered:
        sensor = observation["sensor"]
        count = observation["count"]
        provenance = observation["provenance"]
        sensor_counts[sensor] = sensor_counts.get(sensor, 0) + count
        key = (sensor, provenance["model_revision"], provenance["preprocessing_profile"])
        stratum = strata.setdefault(key, {
            "sensor": sensor,
            "model_revision": provenance["model_revision"],
            "preprocessing_profile": provenance["preprocessing_profile"],
            "observation_count": 0,
            "sum_retained_candidates": 0,
        })
        stratum["observation_count"] += 1
        stratum["sum_retained_candidates"] += count
        all_limitations.extend(limitations)
        series.append({
            "artifact_id": artifact_id,
            "campaign_id": observation["campaign_id"],
            "work_key": observation["work_key"],
            "region_id": observation["region_id"],
            "sensor": sensor,
            "collection": observation["source"]["collection"],
            "record_id": observation["source"]["record_id"],
            "product_type": observation["source"]["product_type"],
            "completed_at": observation["completed_at"],
            "ordering_time_basis": "detector_processing_completion",
            "retained_candidate_count": count,
            "analysis_digest": observation["analysis_digest"],
            "model_revision": provenance["model_revision"],
            "preprocessing_profile": provenance["preprocessing_profile"],
            "limitations": limitations,
            **({"acquired_at": observation["acquired_at"]} if "acquired_at" in observation else {}),
        })
    all_limitations.extend([
        "Counts are sums of detector-retained candidates, not unique vessels.",
        "Campaign completeness is unknown without an exact expected-work manifest.",
    ])
    if any("acquired_at" not in item[1] for item in ordered):
        all_limitations.append("Acquisition time is unavailable for one or more observations.")
    if any("source_geometry" not in item[1] for item in ordered):
        all_limitations.append("Analyzed geometry and observable coverage are unavailable for one or more observations.")
    all_limitations = list(dict.fromkeys(all_limitations))

    coverage = {
        "basis": "provided_successful_observations",
        "source_count": len(ordered),
        "campaign_completeness": "unknown",
    }
    candidate_summary = {
        "sum_retained_candidates": sum(item[1]["count"] for item in ordered),
        "by_sensor": [
            {"sensor": sensor, "sum_retained_candidates": sensor_counts[sensor]}
            for sensor in sorted(sensor_counts)
        ],
    }
    provenance_strata = [strata[key] for key in sorted(strata)]
    watermark = max(item[1]["completed_at"] for item in ordered)
    chunks, lineage_manifest = lineage(ids)
    plan: list[dict[str, Any]] = []
    for index, item in enumerate(chunks):
        plan.append({
            "role": "lineage_chunk",
            "artifact_id": item["artifact_id"],
            "idempotency_key": derived_key(payload["idempotency_key"], "chunk", f"{index}:{item['extension_sha256']}"),
            "draft": item["draft"],
        })
    if chunks:
        root_id = stable_id("ship-lineage-root:" + canonical_sha256(lineage_manifest))
        root_draft = {
            "artifact_id": root_id,
            "kind": "assertion",
            "document_type": "lineage",
            "title": "Ship report lineage manifest",
            "summary": "Content-addressed source-set manifest.",
            "confidence": 1.0,
            "finding": "This manifest binds Ship report lineage chunks.",
            "limitations": ["Internal lineage component."],
            "derived_from": lineage_manifest["chunk_artifact_ids"],
            "extensions": {LINEAGE: lineage_manifest},
        }
        plan.append({
            "role": "lineage_root",
            "artifact_id": root_id,
            "idempotency_key": derived_key(payload["idempotency_key"], "root", canonical_sha256(lineage_manifest)),
            "draft": root_draft,
        })
        derived_from = [root_id]
    else:
        derived_from = lineage_manifest["source_artifact_ids"]

    report_extension = {
        "campaign_id": next(iter(campaigns)),
        "query": payload["query"],
        "coverage": coverage,
        "candidate_summary": candidate_summary,
        "provenance_strata": provenance_strata,
        "watermark": watermark,
        "watermark_time_basis": "detector_processing_completion",
        "series": series,
        "limitations": all_limitations,
        "supersedes": payload["supersedes"],
    }
    report_id = stable_id("ship-report:" + canonical_sha256({
        "report": report_extension,
        "lineage": lineage_manifest,
    }))
    report_draft = {
        "artifact_id": report_id,
        "kind": "inference",
        "document_type": "summary",
        "title": "Ship analysis report",
        "summary": "Derived report over exact validated Ship observations.",
        "confidence": 1.0,
        "finding": f"Summed {candidate_summary['sum_retained_candidates']} detector-retained candidates across {len(ordered)} observations.",
        "limitations": all_limitations,
        "derived_from": derived_from,
        "supersedes": payload["supersedes"],
        "extensions": {REPORT: report_extension, LINEAGE: lineage_manifest},
    }
    plan.append({
        "role": "report",
        "artifact_id": report_id,
        "idempotency_key": payload["idempotency_key"],
        "draft": report_draft,
    })
    return {
        "report_artifact_id": report_id,
        "source_count": len(ids),
        "source_artifact_ids": sorted(ids),
        "source_set_sha256": lineage_manifest["source_set_sha256"],
        "lineage": lineage_manifest,
        "coverage": coverage,
        "candidate_summary": candidate_summary,
        "provenance_strata": provenance_strata,
        "watermark": watermark,
        "series": series,
        "commit_plan": plan,
        "commit_plan_sha256": canonical_sha256(plan),
    }


def emit(data: dict[str, Any]) -> None:
    result = {
        "ok": True,
        "status": "complete",
        "data": data,
        "warnings": [],
        "truncated": False,
        "provenance": {"implementation": "build_ship_report.py/4.1.0"},
    }
    encoded = canonical_bytes(result)
    if len(encoded) > MAX_OUTPUT_BYTES:
        raise InputError("output exceeds 64 MiB")
    sys.stdout.buffer.write(encoded + b"\n")


def fail(code: str, message: str, exit_code: int) -> None:
    print(json.dumps({
        "ok": False,
        "status": "error",
        "data": None,
        "warnings": [],
        "truncated": False,
        "error": {"code": code, "message": message},
        "provenance": {"implementation": "build_ship_report.py/4.1.0"},
    }, sort_keys=True, separators=(",", ":")))
    raise SystemExit(exit_code)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build",))
    parser.parse_args()
    try:
        emit(build(read_input()))
    except InputError as exc:
        print(f"Ship report build failed: {exc}", file=sys.stderr)
        fail("invalid_input", str(exc), 2)
    except Exception as exc:
        print(f"Ship report build failed safely ({type(exc).__name__})", file=sys.stderr)
        fail("execution_failed", "Ship report build failed safely", 3)


if __name__ == "__main__":
    main()

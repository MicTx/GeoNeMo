#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a no-write GKB Ship observation from exact Services result pages."""

from __future__ import annotations

import argparse
import json
import sys
import statistics
def quote(value: str, safe: str = "") -> str:
    """Encode a catalog URI component without any networking dependencies."""
    allowed = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~" + safe.encode()
    return "".join(chr(byte) if byte in allowed else f"%{byte:02X}" for byte in value.encode("utf-8"))
from typing import Any

from validate_ship_artifact import (
    InputError,
    area_geometry,
    canonical_bytes,
    canonical_sha256,
    service_bundle,
    strict,
    string,
    string_list,
    timestamp,
)

MAX_INPUT_BYTES = 64 * 1024 * 1024
MAX_OUTPUT_BYTES = 64 * 1024 * 1024
OBSERVATION = "geonemo.ship-observation/v4"
DETECTION = "geonemo.ship-detection/v4"


def idempotency_key(value: Any) -> str:
    key = string(value, "idempotency_key", 256)
    if any(ord(character) < 33 or ord(character) > 126 for character in key):
        raise InputError("idempotency_key must contain 1-256 visible ASCII characters")
    return key


def catalog_context(value: Any, source: dict[str, Any]) -> dict[str, Any]:
    item = strict(value, {"collection", "record_id"}, {"acquired_at", "source_geometry", "cloud_cover"}, "catalog_context")
    string(item["collection"], "catalog_context.collection", 4096)
    string(item["record_id"], "catalog_context.record_id", 4096)
    if item["collection"] != source["collection"] or item["record_id"] != source["record_id"]:
        raise InputError("catalog_context does not identify the analyzed source")
    if "acquired_at" in item:
        timestamp(item["acquired_at"], "catalog_context.acquired_at")
    if "source_geometry" in item:
        area_geometry(item["source_geometry"], "catalog_context.source_geometry")
    if "cloud_cover" in item:
        cloud = item["cloud_cover"]
        if isinstance(cloud, bool) or not isinstance(cloud, (int, float)) or not 0 <= cloud <= 100:
            raise InputError("catalog_context.cloud_cover must be a percentage in [0, 100]")
    return item


def read_input(command: str = "build") -> dict[str, Any]:
    raw = sys.stdin.buffer.read(MAX_INPUT_BYTES + 1)
    if len(raw) > MAX_INPUT_BYTES:
        raise InputError("input exceeds 64 MiB")
    try:
        payload = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise InputError("stdin must contain one JSON object") from exc
    if command == "build-finding":
        return strict(payload, {"bundle", "limitations", "idempotency_key", "artifact_id", "created_at", "project_id"}, {"catalog_context", "supersedes"}, "input")
    return strict(
        payload,
        {"bundle", "campaign_id", "work_key", "region_id", "limitations", "idempotency_key"},
        {"catalog_context"},
        "input",
    )


def build(payload: dict[str, Any]) -> dict[str, Any]:
    normalized = service_bundle(payload["bundle"])
    analysis = normalized["analysis"]
    campaign_id = string(payload["campaign_id"], "campaign_id", 256)
    work_key = string(payload["work_key"], "work_key", 256)
    region_id = string(payload["region_id"], "region_id", 256)
    key = idempotency_key(payload["idempotency_key"])
    extra_limitations = string_list(payload["limitations"], "limitations", 96)
    limitations = list(dict.fromkeys(analysis["limitations"] + extra_limitations))
    if len(limitations) > 128:
        raise InputError("combined limitations exceed 128 unique values")
    context = None
    if "catalog_context" in payload:
        context = catalog_context(payload["catalog_context"], analysis["source"])

    observation = {
        "campaign_id": campaign_id,
        "work_key": work_key,
        "region_id": region_id,
        "run_id": analysis["run_id"],
        "sensor": analysis["sensor"],
        "source": analysis["source"],
        "result_status": "succeeded",
        "count": analysis["total"],
        "count_semantics": "retained_candidates",
        "detections": analysis["detections"],
        "limitations": analysis["limitations"],
        "provenance": analysis["provenance"],
        "completed_at": analysis["completed_at"],
        "analysis_digest": normalized["analysis_digest"],
        "page_digests": normalized["page_digests"],
    }
    if context is not None:
        for name in ("acquired_at", "source_geometry"):
            if name in context:
                observation[name] = context[name]

    detection = {
        "service_result_schema": analysis["schema_version"],
        "run_id": analysis["run_id"],
        "sensor": analysis["sensor"],
        "source": analysis["source"],
        "detections": analysis["detections"],
        "total": analysis["total"],
        "limitations": analysis["limitations"],
        "provenance": analysis["provenance"],
        "completed_at": analysis["completed_at"],
        "analysis_digest": normalized["analysis_digest"],
        "page_digests": normalized["page_digests"],
    }
    draft: dict[str, Any] = {
        "kind": "observation",
        "document_type": "finding",
        "title": f"Vessel candidates for {analysis['source']['record_id']}",
        "summary": (
            f"{analysis['sensor']} detector retained {analysis['total']} vessel candidates; "
            "source coverage is not reported by vessel-detection-result/v1."
        ),
        "confidence": 1.0,
        "finding": f"Detector-retained candidate count: {analysis['total']}.",
        "limitations": limitations,
        "evidence": [{
            "uri": f"catalog://{analysis['source']['collection']}/{analysis['source']['record_id']}",
            "sha256": analysis["source"]["tree_sha256"],
        }],
        "subject": region_id,
        "extensions": {OBSERVATION: observation, DETECTION: detection},
    }
    if context is not None and "acquired_at" in context:
        draft["valid_time"] = {"from": context["acquired_at"], "to": context["acquired_at"]}
    if context is not None and "source_geometry" in context:
        draft["geometry"] = context["source_geometry"]
    return {
        "draft": draft,
        "idempotency_key": key,
        "analysis_digest": normalized["analysis_digest"],
        "draft_sha256": canonical_sha256(draft),
    }


def build_finding(payload: dict[str, Any]) -> dict[str, Any]:
    """Freeze a standalone draft; publication and networking remain host-owned."""
    # Reuse the exact-run validator and existing v4 construction, without campaign output.
    data = build({**payload, "campaign_id": "standalone", "work_key": "standalone", "region_id": "standalone"})
    draft = data["draft"]
    draft.pop("subject")
    draft["extensions"].pop(OBSERVATION)
    for name in ("artifact_id", "project_id"):
        value = string(payload[name], name, 128)
        import re
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", value):
            raise InputError(f"{name} must be a safe identifier")
        draft[name] = value
    draft["created_at"] = timestamp(payload["created_at"], "created_at")
    if "supersedes" in payload:
        from validate_ship_artifact import safe_ids
        draft["supersedes"] = safe_ids(payload["supersedes"], "supersedes")
    detection = draft["extensions"][DETECTION]
    scores = [item["confidence"] for item in detection["detections"]]
    draft["source"] = {"name": "GeoNeMo Services vessel detection", "version": detection["provenance"]["service_version"]}
    draft["measures"] = {
        "retained_candidates": {"value": detection["total"], "unit": "candidates", "method": "complete exact succeeded result"},
        "verified_result_completeness": {"value": True, "method": "cursor exhaustion, unique IDs, total and analysis digest"},
        **{f"score_{name}": {"value": function(scores) if scores else None, "method": "uncalibrated detector score"}
           for name, function in (("minimum", min), ("median", statistics.median), ("mean", statistics.mean), ("maximum", max))},
    }
    context = payload.get("catalog_context", {})
    if "cloud_cover" in context:
        draft["measures"]["catalog_cloud_cover"] = {"value": context["cloud_cover"], "unit": "%", "method": "authoritative catalog metadata; not observable coverage"}
    source = detection["source"]
    draft["evidence"][0]["uri"] = "catalog://" + quote(source["collection"], safe="") + "/" + quote(source["record_id"], safe="")
    acquisition = context.get("acquired_at", "unavailable")
    draft["finding"] = (
        f"Detector-retained candidate count: {detection['total']}.\n\n"
        f"Source: {source['canonical_product_name']} in collection {source['collection']}. "
        f"Acquisition time: {acquisition}. Processing completed: {detection['completed_at']}.\n\n"
        f"Method: {detection['provenance']['model']} ({detection['provenance']['model_revision']}), "
        f"preprocessing {detection['provenance']['preprocessing_profile']}. "
        "Every unchanged result page was validated. Candidate scores are uncalibrated detector scores. "
        "Accuracy, calibrated probabilities, vessel lengths, and observable coverage are unavailable. "
        "Any geometry is the source footprint, not analyzed coverage."
    )
    draft["summary"] = f"{detection['total']} retained vessel candidates from a complete succeeded {detection['sensor']} result; scores are uncalibrated."
    def values(value, depth=0):
        if depth > 12:
            raise InputError("finding exceeds the GKB metadata depth bound")
        if isinstance(value, dict):
            return 1 + sum(values(key, depth+1) + values(item, depth+1) for key, item in value.items())
        if isinstance(value, list):
            return 1 + sum(values(item, depth+1) for item in value)
        return 1
    if values(draft["extensions"]) > 65_536 or len(canonical_bytes(draft)) > 1_000_000:
        raise InputError("finding exceeds the GKB bound; candidate truncation is forbidden")
    data["draft_sha256"] = canonical_sha256(draft)
    return data


def emit(data: dict[str, Any]) -> None:
    result = {
        "ok": True,
        "status": "complete",
        "data": data,
        "warnings": [],
        "truncated": False,
        "provenance": {"implementation": "build_ship_observation.py/4.2.0"},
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
        "provenance": {"implementation": "build_ship_observation.py/4.2.0"},
    }, sort_keys=True, separators=(",", ":")))
    raise SystemExit(exit_code)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "build-finding"))
    args = parser.parse_args()
    try:
        emit((build_finding if args.command == "build-finding" else build)(read_input(args.command)))
    except InputError as exc:
        print(f"Ship observation build failed: {exc}", file=sys.stderr)
        fail("invalid_input", str(exc), 2)
    except Exception as exc:
        print(f"Ship observation build failed safely ({type(exc).__name__})", file=sys.stderr)
        fail("execution_failed", "Ship observation build failed safely", 3)


if __name__ == "__main__":
    main()

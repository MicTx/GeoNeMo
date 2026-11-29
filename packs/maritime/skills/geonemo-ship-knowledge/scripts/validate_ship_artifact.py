#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate exact vessel-service bundles and known Ship GKB extensions."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import re
import sys
from typing import Any

MAX_INPUT_BYTES = 64 * 1024 * 1024
MAX_OUTPUT_BYTES = 64 * 1024 * 1024
MAX_DETECTIONS = 50_000
MAX_LIMITATIONS = 32
MAX_OPAQUE_NODES = 250_000
HEX64 = re.compile(r"^[0-9a-f]{64}$")
SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
KNOWN = {
    "geonemo.ship-campaign/v1",
    "geonemo.ship-detection/v4",
    "geonemo.ship-lineage/v1",
    "geonemo.ship-observation/v4",
    "geonemo.ship-report/v1",
}


class InputError(ValueError):
    pass


def strict(value: Any, required: set[str], optional: set[str], label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise InputError(f"{label} must be an object")
    missing = sorted(required - set(value))
    extra = sorted(set(value) - required - optional)
    if missing:
        raise InputError(f"{label} is missing: {', '.join(missing)}")
    if extra:
        raise InputError(f"{label} contains unknown fields: {', '.join(extra)}")
    return value


def string(value: Any, label: str, maximum: int = 1024) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > maximum:
        raise InputError(f"{label} must be a non-empty bounded string")
    return value


def integer(value: Any, label: str, low: int = 0, high: int | None = None) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < low
        or high is not None and value > high
    ):
        raise InputError(f"{label} must be a bounded integer")
    return value


def number(value: Any, label: str, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InputError(f"{label} must be numeric")
    result = float(value)
    if not math.isfinite(result) or not low <= result <= high:
        raise InputError(f"{label} is outside its allowed range")
    return result


def timestamp(value: Any, label: str) -> str:
    item = string(value, label, 64)
    try:
        parsed = dt.datetime.fromisoformat(item.replace("Z", "+00:00"))
    except ValueError as exc:
        raise InputError(f"{label} must be RFC3339") from exc
    if parsed.tzinfo is None or parsed.utcoffset() != dt.timedelta(0):
        raise InputError(f"{label} must be UTC")
    return item


def digest(value: Any, label: str) -> str:
    item = string(value, label, 64)
    if not HEX64.fullmatch(item):
        raise InputError(f"{label} must be a lowercase SHA-256")
    return item


def string_list(value: Any, label: str, maximum: int = MAX_LIMITATIONS) -> list[str]:
    if not isinstance(value, list) or len(value) > maximum:
        raise InputError(f"{label} must be a bounded array")
    return [string(item, f"{label}[{index}]") for index, item in enumerate(value)]


def canonical_bytes(value: Any) -> bytes:
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode()
    except (TypeError, ValueError) as exc:
        raise InputError("input must contain finite JSON values") from exc


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def stable_id(scope: str) -> str:
    alphabet = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
    value = int.from_bytes(hashlib.sha256(scope.encode()).digest()[:16], "big")
    chars = ["0"] * 26
    for index in range(25, -1, -1):
        chars[index], value = alphabet[value & 31], value >> 5
    return "gkb_" + "".join(chars)


def bounded_json(value: Any, label: str, maximum_nodes: int = MAX_OPAQUE_NODES) -> Any:
    nodes = 0

    def visit(item: Any, path: str, depth: int) -> None:
        nonlocal nodes
        nodes += 1
        if nodes > maximum_nodes or depth > 12:
            raise InputError(f"{label} exceeds structural bounds")
        if item is None or isinstance(item, bool):
            return
        if isinstance(item, str):
            if len(item) > 4096:
                raise InputError(f"{path} contains an oversized string")
            return
        if isinstance(item, (int, float)):
            if not math.isfinite(float(item)):
                raise InputError(f"{path} must be finite")
            return
        if isinstance(item, list):
            if len(item) > MAX_DETECTIONS:
                raise InputError(f"{path} contains an oversized array")
            for index, child in enumerate(item):
                visit(child, f"{path}[{index}]", depth + 1)
            return
        if isinstance(item, dict):
            if len(item) > 1024:
                raise InputError(f"{path} contains an oversized object")
            for key, child in item.items():
                if not isinstance(key, str) or not key or len(key) > 256:
                    raise InputError(f"{path} contains an invalid key")
                visit(child, f"{path}.{key}", depth + 1)
            return
        raise InputError(f"{path} contains a non-JSON value")

    visit(value, label, 0)
    return value


def point_geometry(value: Any, label: str) -> dict[str, Any]:
    item = strict(value, {"type", "coordinates"}, set(), label)
    if item["type"] != "Point":
        raise InputError(f"{label}.type must be Point")
    coordinates = item["coordinates"]
    if not isinstance(coordinates, list) or len(coordinates) != 2:
        raise InputError(f"{label}.coordinates must be [longitude, latitude]")
    number(coordinates[0], f"{label}.coordinates[0]", -180, 180)
    number(coordinates[1], f"{label}.coordinates[1]", -90, 90)
    return item


def area_geometry(value: Any, label: str) -> dict[str, Any]:
    item = strict(value, {"type", "coordinates"}, set(), label)
    if item["type"] not in {"Polygon", "MultiPolygon"}:
        raise InputError(f"{label}.type must be Polygon or MultiPolygon")
    positions = 0

    def visit(raw: Any) -> None:
        nonlocal positions
        if (
            isinstance(raw, list)
            and len(raw) == 2
            and all(isinstance(coordinate, (int, float)) and not isinstance(coordinate, bool) for coordinate in raw)
        ):
            number(raw[0], f"{label}.longitude", -180, 180)
            number(raw[1], f"{label}.latitude", -90, 90)
            positions += 1
            if positions > 10_000:
                raise InputError(f"{label} exceeds the position bound")
            return
        if not isinstance(raw, list) or not raw:
            raise InputError(f"{label} contains invalid coordinates")
        for child in raw:
            visit(child)

    visit(item["coordinates"])
    if positions < 4:
        raise InputError(f"{label} contains too few positions")
    return item


def source_ref(value: Any, label: str) -> dict[str, Any]:
    item = strict(value, {"collection", "record_id"}, set(), label)
    string(item["collection"], f"{label}.collection", 4096)
    string(item["record_id"], f"{label}.record_id", 4096)
    return item


def source_provenance(value: Any, label: str) -> dict[str, Any]:
    item = strict(
        value,
        {
            "collection",
            "record_id",
            "product_type",
            "canonical_product_name",
            "inventory_sha256",
            "tree_sha256",
        },
        set(),
        label,
    )
    for name in ("collection", "record_id", "product_type", "canonical_product_name"):
        string(item[name], f"{label}.{name}", 4096)
    digest(item["inventory_sha256"], f"{label}.inventory_sha256")
    digest(item["tree_sha256"], f"{label}.tree_sha256")
    return item


def runtime_provenance(value: Any, label: str) -> dict[str, Any]:
    item = strict(
        value,
        {
            "service_version",
            "tool_version",
            "preprocessing_profile",
            "model",
            "model_revision",
            "checkpoint_sha256",
            "worker_image",
        },
        set(),
        label,
    )
    for name in (
        "service_version",
        "tool_version",
        "preprocessing_profile",
        "model",
        "model_revision",
        "worker_image",
    ):
        string(item[name], f"{label}.{name}", 512)
    digest(item["checkpoint_sha256"], f"{label}.checkpoint_sha256")
    return item


def candidate(value: Any, label: str) -> dict[str, Any]:
    item = strict(
        value,
        {"id", "classification", "geometry", "confidence", "score_type", "calibrated"},
        {"objectness", "vessel_probability", "fishing_probability", "estimated_length_m"},
        label,
    )
    if not SAFE_ID.fullmatch(string(item["id"], f"{label}.id", 128)):
        raise InputError(f"{label}.id is unsafe")
    if item["classification"] != "vessel_candidate":
        raise InputError(f"{label}.classification is unsupported")
    point_geometry(item["geometry"], f"{label}.geometry")
    number(item["confidence"], f"{label}.confidence", 0, 1)
    string(item["score_type"], f"{label}.score_type", 64)
    if item["calibrated"] is not False:
        raise InputError(f"{label}.calibrated must be false for v1")
    for name in ("objectness", "vessel_probability", "fishing_probability"):
        if name in item and item[name] is not None:
            number(item[name], f"{label}.{name}", 0, 1)
    if "estimated_length_m" in item and item["estimated_length_m"] is not None:
        if number(item["estimated_length_m"], f"{label}.estimated_length_m", 0, 1_000_000) <= 0:
            raise InputError(f"{label}.estimated_length_m must be positive")
    return item


def run_result(value: Any, label: str = "run") -> dict[str, Any]:
    item = strict(
        value,
        {
            "schema_version",
            "id",
            "sensor",
            "source",
            "status",
            "phase",
            "cancel_requested",
            "created_at",
            "started_at",
            "completed_at",
            "result_available",
            "error",
        },
        set(),
        label,
    )
    if item["schema_version"] != "vessel-detection-run/v1":
        raise InputError(f"{label}.schema_version is unsupported")
    string(item["id"], f"{label}.id", 128)
    if item["sensor"] not in {"sentinel-1", "sentinel-2"}:
        raise InputError(f"{label}.sensor is unsupported")
    source_ref(item["source"], f"{label}.source")
    if item["status"] != "succeeded" or item["phase"] != "complete":
        raise InputError(f"{label} must be a succeeded complete run")
    if item["cancel_requested"] is not False or item["result_available"] is not True:
        raise InputError(f"{label} does not declare an available authoritative result")
    timestamp(item["created_at"], f"{label}.created_at")
    timestamp(item["started_at"], f"{label}.started_at")
    timestamp(item["completed_at"], f"{label}.completed_at")
    if item["error"] is not None:
        raise InputError(f"{label}.error must be null after success")
    return item


def result_page(value: Any, label: str) -> dict[str, Any]:
    item = strict(
        value,
        {
            "schema_version",
            "run_id",
            "sensor",
            "source",
            "detections",
            "total",
            "next_cursor",
            "limitations",
            "provenance",
            "completed_at",
        },
        set(),
        label,
    )
    if item["schema_version"] != "vessel-detection-result/v1":
        raise InputError(f"{label}.schema_version is unsupported")
    string(item["run_id"], f"{label}.run_id", 128)
    if item["sensor"] not in {"sentinel-1", "sentinel-2"}:
        raise InputError(f"{label}.sensor is unsupported")
    source_provenance(item["source"], f"{label}.source")
    if not isinstance(item["detections"], list) or len(item["detections"]) > 1000:
        raise InputError(f"{label}.detections must be one bounded service page")
    for index, detection in enumerate(item["detections"]):
        candidate(detection, f"{label}.detections[{index}]")
    if len({detection["id"] for detection in item["detections"]}) != len(item["detections"]):
        raise InputError(f"{label}.detections contains duplicate candidate IDs")
    integer(item["total"], f"{label}.total", 0, MAX_DETECTIONS)
    if item["next_cursor"] is not None:
        string(item["next_cursor"], f"{label}.next_cursor", 512)
    string_list(item["limitations"], f"{label}.limitations")
    runtime_provenance(item["provenance"], f"{label}.provenance")
    timestamp(item["completed_at"], f"{label}.completed_at")
    return item


def service_bundle(value: Any, label: str = "bundle") -> dict[str, Any]:
    bundle = strict(value, {"run", "result_pages"}, set(), label)
    run = run_result(bundle["run"], f"{label}.run")
    raw_pages = bundle["result_pages"]
    if not isinstance(raw_pages, list) or not raw_pages:
        raise InputError(f"{label}.result_pages must contain every exact result page")
    pages = [result_page(page, f"{label}.result_pages[{index}]") for index, page in enumerate(raw_pages)]
    invariant_fields = ("schema_version", "run_id", "sensor", "source", "total", "limitations", "provenance", "completed_at")
    first = pages[0]
    for index, page in enumerate(pages):
        if any(page[field] != first[field] for field in invariant_fields):
            raise InputError(f"{label}.result_pages[{index}] changes immutable result metadata")
        if index < len(pages) - 1 and page["next_cursor"] is None:
            raise InputError(f"{label}.result_pages ended before the supplied final page")
        if index == len(pages) - 1 and page["next_cursor"] is not None:
            raise InputError(f"{label}.result_pages is not cursor-exhausted")
    cursors = [page["next_cursor"] for page in pages[:-1]]
    if len(cursors) != len(set(cursors)):
        raise InputError(f"{label}.result_pages repeats a cursor")
    if run["id"] != first["run_id"] or run["sensor"] != first["sensor"]:
        raise InputError(f"{label} run/result identity mismatch")
    if run["source"] != {"collection": first["source"]["collection"], "record_id": first["source"]["record_id"]}:
        raise InputError(f"{label} run/result source mismatch")
    if run["completed_at"] != first["completed_at"]:
        raise InputError(f"{label} run/result completion time mismatch")
    detections = [detection for page in pages for detection in page["detections"]]
    ids = [detection["id"] for detection in detections]
    if len(detections) != first["total"]:
        raise InputError(f"{label} paged detection count does not equal total")
    if len(ids) != len(set(ids)):
        raise InputError(f"{label} contains duplicate detection IDs")
    aggregate = {
        "schema_version": first["schema_version"],
        "run_id": first["run_id"],
        "sensor": first["sensor"],
        "source": first["source"],
        "detections": detections,
        "total": first["total"],
        "limitations": first["limitations"],
        "provenance": first["provenance"],
        "completed_at": first["completed_at"],
    }
    return {
        "run": run,
        "analysis": aggregate,
        "analysis_digest": canonical_sha256(aggregate),
        "page_digests": [canonical_sha256(page) for page in pages],
    }


def observation_extension(value: Any, label: str) -> dict[str, Any]:
    required = {
        "campaign_id",
        "work_key",
        "region_id",
        "run_id",
        "sensor",
        "source",
        "result_status",
        "count",
        "count_semantics",
        "detections",
        "limitations",
        "provenance",
        "completed_at",
        "analysis_digest",
        "page_digests",
    }
    item = strict(value, required, {"acquired_at", "source_geometry"}, label)
    for name in ("campaign_id", "work_key", "region_id", "run_id"):
        string(item[name], f"{label}.{name}", 256)
    if item["sensor"] not in {"sentinel-1", "sentinel-2"}:
        raise InputError(f"{label}.sensor is unsupported")
    source_provenance(item["source"], f"{label}.source")
    if item["result_status"] != "succeeded" or item["count_semantics"] != "retained_candidates":
        raise InputError(f"{label} result/count semantics are unsupported")
    integer(item["count"], f"{label}.count", 0, MAX_DETECTIONS)
    if not isinstance(item["detections"], list) or len(item["detections"]) != item["count"]:
        raise InputError(f"{label}.detections does not match count")
    for index, detection in enumerate(item["detections"]):
        candidate(detection, f"{label}.detections[{index}]")
    if len({detection["id"] for detection in item["detections"]}) != len(item["detections"]):
        raise InputError(f"{label}.detections contains duplicate candidate IDs")
    string_list(item["limitations"], f"{label}.limitations", 128)
    runtime_provenance(item["provenance"], f"{label}.provenance")
    timestamp(item["completed_at"], f"{label}.completed_at")
    digest(item["analysis_digest"], f"{label}.analysis_digest")
    page_digests = string_list(item["page_digests"], f"{label}.page_digests", 50_000)
    if not page_digests or any(not HEX64.fullmatch(value) for value in page_digests):
        raise InputError(f"{label}.page_digests must contain lowercase SHA-256 values")
    if "acquired_at" in item:
        timestamp(item["acquired_at"], f"{label}.acquired_at")
    if "source_geometry" in item:
        area_geometry(item["source_geometry"], f"{label}.source_geometry")
    return item


def detection_extension(value: Any, label: str) -> dict[str, Any]:
    required = {
        "service_result_schema",
        "run_id",
        "sensor",
        "source",
        "detections",
        "total",
        "limitations",
        "provenance",
        "completed_at",
        "analysis_digest",
        "page_digests",
    }
    item = strict(value, required, set(), label)
    if item["service_result_schema"] != "vessel-detection-result/v1":
        raise InputError(f"{label}.service_result_schema is unsupported")
    string(item["run_id"], f"{label}.run_id", 128)
    if item["sensor"] not in {"sentinel-1", "sentinel-2"}:
        raise InputError(f"{label}.sensor is unsupported")
    source_provenance(item["source"], f"{label}.source")
    integer(item["total"], f"{label}.total", 0, MAX_DETECTIONS)
    if not isinstance(item["detections"], list) or len(item["detections"]) != item["total"]:
        raise InputError(f"{label}.detections does not match total")
    for index, detection in enumerate(item["detections"]):
        candidate(detection, f"{label}.detections[{index}]")
    if len({detection["id"] for detection in item["detections"]}) != len(item["detections"]):
        raise InputError(f"{label}.detections contains duplicate candidate IDs")
    string_list(item["limitations"], f"{label}.limitations", 128)
    runtime_provenance(item["provenance"], f"{label}.provenance")
    timestamp(item["completed_at"], f"{label}.completed_at")
    digest(item["analysis_digest"], f"{label}.analysis_digest")
    page_digests = string_list(item["page_digests"], f"{label}.page_digests", 50_000)
    if not page_digests or any(not HEX64.fullmatch(value) for value in page_digests):
        raise InputError(f"{label}.page_digests must contain lowercase SHA-256 values")
    aggregate = {key: item[key] for key in (
        "service_result_schema", "run_id", "sensor", "source", "detections", "total",
        "limitations", "provenance", "completed_at"
    )}
    aggregate["schema_version"] = aggregate.pop("service_result_schema")
    if canonical_sha256(aggregate) != item["analysis_digest"]:
        raise InputError(f"{label}.analysis_digest does not match the aggregate result")
    return item


def safe_ids(
    value: Any,
    label: str,
    maximum: int = 100_000,
    *,
    require_sorted: bool = True,
) -> list[str]:
    values = string_list(value, label, maximum)
    if any(not SAFE_ID.fullmatch(item) for item in values):
        raise InputError(f"{label} contains an unsafe artifact ID")
    if len(values) != len(set(values)):
        raise InputError(f"{label} must be unique")
    if require_sorted and values != sorted(values):
        raise InputError(f"{label} must be sorted")
    return values


def lineage_extension(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise InputError(f"{label} must be an object")
    common = {"source_count", "source_set_sha256"}
    if "source_artifact_ids" in value:
        item = strict(value, common | {"source_artifact_ids"}, set(), label)
        ids = safe_ids(item["source_artifact_ids"], f"{label}.source_artifact_ids")
        if integer(item["source_count"], f"{label}.source_count", 1, 100_000) != len(ids):
            raise InputError(f"{label}.source_count does not match source_artifact_ids")
        if digest(item["source_set_sha256"], f"{label}.source_set_sha256") != canonical_sha256(ids):
            raise InputError(f"{label}.source_set_sha256 does not match source_artifact_ids")
        return item
    item = strict(value, common | {"chunk_artifact_ids", "chunk_hashes"}, set(), label)
    count = integer(item["source_count"], f"{label}.source_count", 1, 100_000)
    chunk_ids = safe_ids(
        item["chunk_artifact_ids"],
        f"{label}.chunk_artifact_ids",
        require_sorted=False,
    )
    hashes = string_list(item["chunk_hashes"], f"{label}.chunk_hashes", 100_000)
    if not chunk_ids or len(chunk_ids) != len(hashes) or count < len(chunk_ids):
        raise InputError(f"{label} chunk arrays are inconsistent")
    for index, value_hash in enumerate(hashes):
        digest(value_hash, f"{label}.chunk_hashes[{index}]")
    digest(item["source_set_sha256"], f"{label}.source_set_sha256")
    return item


def report_series_row(value: Any, label: str) -> dict[str, Any]:
    required = {
        "artifact_id", "campaign_id", "work_key", "region_id", "sensor", "collection",
        "record_id", "product_type", "completed_at", "ordering_time_basis",
        "retained_candidate_count", "analysis_digest", "model_revision",
        "preprocessing_profile", "limitations",
    }
    item = strict(value, required, {"acquired_at"}, label)
    for name in (
        "artifact_id", "campaign_id", "work_key", "region_id", "collection", "record_id",
        "product_type", "model_revision", "preprocessing_profile",
    ):
        string(item[name], f"{label}.{name}", 4096)
    if not SAFE_ID.fullmatch(item["artifact_id"]):
        raise InputError(f"{label}.artifact_id is unsafe")
    if item["sensor"] not in {"sentinel-1", "sentinel-2"}:
        raise InputError(f"{label}.sensor is unsupported")
    timestamp(item["completed_at"], f"{label}.completed_at")
    if item["ordering_time_basis"] != "detector_processing_completion":
        raise InputError(f"{label}.ordering_time_basis is unsupported")
    integer(item["retained_candidate_count"], f"{label}.retained_candidate_count", 0, MAX_DETECTIONS)
    digest(item["analysis_digest"], f"{label}.analysis_digest")
    string_list(item["limitations"], f"{label}.limitations", 256)
    if "acquired_at" in item:
        timestamp(item["acquired_at"], f"{label}.acquired_at")
    return item


def report_extension(value: Any, label: str) -> dict[str, Any]:
    item = strict(
        value,
        {
            "campaign_id", "query", "coverage", "candidate_summary", "provenance_strata",
            "watermark", "watermark_time_basis", "series", "limitations", "supersedes",
        },
        set(),
        label,
    )
    campaign_id = string(item["campaign_id"], f"{label}.campaign_id", 256)
    bounded_json(item["query"], f"{label}.query", 10_000)
    coverage = strict(
        item["coverage"],
        {"basis", "source_count", "campaign_completeness"},
        set(),
        f"{label}.coverage",
    )
    if coverage["basis"] != "provided_successful_observations" or coverage["campaign_completeness"] != "unknown":
        raise InputError(f"{label}.coverage semantics are unsupported")
    source_count = integer(coverage["source_count"], f"{label}.coverage.source_count", 1, 100_000)
    raw_series = item["series"]
    if not isinstance(raw_series, list) or len(raw_series) != source_count:
        raise InputError(f"{label}.series does not match coverage.source_count")
    series = [report_series_row(row, f"{label}.series[{index}]") for index, row in enumerate(raw_series)]
    series_ids = [row["artifact_id"] for row in series]
    if len(series_ids) != len(set(series_ids)):
        raise InputError(f"{label}.series artifact IDs must be unique")
    if series != sorted(series, key=lambda row: (row["completed_at"], row["artifact_id"])):
        raise InputError(f"{label}.series is not deterministically ordered")
    if any(row["campaign_id"] != campaign_id for row in series):
        raise InputError(f"{label}.series mixes campaigns")
    expected_watermark = max(row["completed_at"] for row in series)
    if timestamp(item["watermark"], f"{label}.watermark") != expected_watermark:
        raise InputError(f"{label}.watermark does not match series")
    if item["watermark_time_basis"] != "detector_processing_completion":
        raise InputError(f"{label}.watermark_time_basis is unsupported")

    expected_total = sum(row["retained_candidate_count"] for row in series)
    summary = strict(
        item["candidate_summary"],
        {"sum_retained_candidates", "by_sensor"},
        set(),
        f"{label}.candidate_summary",
    )
    if integer(summary["sum_retained_candidates"], f"{label}.candidate_summary.sum_retained_candidates", 0) != expected_total:
        raise InputError(f"{label}.candidate_summary does not match series")
    expected_sensor: dict[str, int] = {}
    for row in series:
        expected_sensor[row["sensor"]] = expected_sensor.get(row["sensor"], 0) + row["retained_candidate_count"]
    expected_by_sensor = [
        {"sensor": sensor, "sum_retained_candidates": expected_sensor[sensor]}
        for sensor in sorted(expected_sensor)
    ]
    if summary["by_sensor"] != expected_by_sensor:
        raise InputError(f"{label}.candidate_summary.by_sensor does not match series")

    expected_strata: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in series:
        key = (row["sensor"], row["model_revision"], row["preprocessing_profile"])
        stratum = expected_strata.setdefault(key, {
            "sensor": row["sensor"],
            "model_revision": row["model_revision"],
            "preprocessing_profile": row["preprocessing_profile"],
            "observation_count": 0,
            "sum_retained_candidates": 0,
        })
        stratum["observation_count"] += 1
        stratum["sum_retained_candidates"] += row["retained_candidate_count"]
    if item["provenance_strata"] != [expected_strata[key] for key in sorted(expected_strata)]:
        raise InputError(f"{label}.provenance_strata does not match series")
    string_list(item["limitations"], f"{label}.limitations", 1_000)
    safe_ids(item["supersedes"], f"{label}.supersedes", require_sorted=False)
    return item


def validate_artifact(value: Any, label: str = "artifact") -> dict[str, Any]:
    if not isinstance(value, dict):
        raise InputError(f"{label} must be an exact-read object")
    bounded_json(value, label)
    extensions = value.get("extensions")
    if not isinstance(extensions, dict) or not extensions:
        raise InputError(f"{label}.extensions must be a non-empty object")
    known: dict[str, Any] = {}
    opaque: dict[str, Any] = {}
    for namespace, extension in extensions.items():
        string(namespace, f"{label}.extensions namespace", 256)
        if namespace == "geonemo.ship-observation/v4":
            known[namespace] = observation_extension(extension, f"{label}.extensions[{namespace}]")
        elif namespace == "geonemo.ship-detection/v4":
            known[namespace] = detection_extension(extension, f"{label}.extensions[{namespace}]")
        elif namespace == "geonemo.ship-report/v1":
            known[namespace] = report_extension(extension, f"{label}.extensions[{namespace}]")
        elif namespace == "geonemo.ship-lineage/v1":
            known[namespace] = lineage_extension(extension, f"{label}.extensions[{namespace}]")
        elif namespace == "geonemo.ship-campaign/v1":
            known[namespace] = bounded_json(extension, f"{label}.extensions[{namespace}]")
        else:
            opaque[namespace] = extension
    observation = known.get("geonemo.ship-observation/v4")
    detection = known.get("geonemo.ship-detection/v4")
    if observation is not None and detection is not None:
        pairs = {
            "run_id": "run_id",
            "sensor": "sensor",
            "source": "source",
            "detections": "detections",
            "count": "total",
            "limitations": "limitations",
            "provenance": "provenance",
            "completed_at": "completed_at",
            "analysis_digest": "analysis_digest",
            "page_digests": "page_digests",
        }
        for left, right in pairs.items():
            if observation[left] != detection[right]:
                raise InputError(f"{label} Ship extensions disagree on {left}")
    report = known.get("geonemo.ship-report/v1")
    lineage = known.get("geonemo.ship-lineage/v1")
    if report is not None:
        if lineage is None:
            raise InputError(f"{label} Ship report lacks exact lineage")
        series_ids = sorted(row["artifact_id"] for row in report["series"])
        if lineage["source_count"] != len(series_ids):
            raise InputError(f"{label} Ship report and lineage source counts disagree")
        if lineage["source_set_sha256"] != canonical_sha256(series_ids):
            raise InputError(f"{label} Ship report lineage digest does not match series")
        expected_id = stable_id("ship-report:" + canonical_sha256({"report": report, "lineage": lineage}))
        if value.get("artifact_id") != expected_id:
            raise InputError(f"{label}.artifact_id does not match report content")
        expected_finding = (
            f"Summed {report['candidate_summary']['sum_retained_candidates']} "
            f"detector-retained candidates across {len(series_ids)} observations."
        )
        if value.get("finding") != expected_finding:
            raise InputError(f"{label}.finding does not match report content")
        if "source_artifact_ids" in lineage:
            if lineage["source_artifact_ids"] != series_ids or value.get("derived_from") != series_ids:
                raise InputError(f"{label} inline lineage does not match report series")
        else:
            root_id = stable_id("ship-lineage-root:" + canonical_sha256(lineage))
            if value.get("derived_from") != [root_id]:
                raise InputError(f"{label} chunked lineage root does not match report")
    elif lineage is not None and value.get("document_type") == "lineage":
        role = "chunk" if "source_artifact_ids" in lineage else "root"
        expected_id = stable_id(f"ship-lineage-{role}:" + canonical_sha256(lineage))
        if value.get("artifact_id") != expected_id:
            raise InputError(f"{label}.artifact_id does not match lineage content")
    return {"artifact": value, "known_extensions": known, "opaque_extensions": opaque}


def validate_exact_read(value: Any) -> dict[str, Any]:
    item = strict(value, {"artifact_id", "artifact"}, set(), "input")
    artifact_id = string(item["artifact_id"], "input.artifact_id", 128)
    if not SAFE_ID.fullmatch(artifact_id):
        raise InputError("input.artifact_id is unsafe")
    if not isinstance(item["artifact"], dict):
        raise InputError("input.artifact must be an exact-read object")
    if "artifact_id" in item["artifact"] and item["artifact"]["artifact_id"] != artifact_id:
        raise InputError("input exact artifact ID does not match")
    result = validate_artifact(item["artifact"])
    result["artifact_id"] = artifact_id
    return result


def validate_commit_plan(value: Any) -> dict[str, Any]:
    item = strict(value, {"commit_plan"}, set(), "input")
    plan = item["commit_plan"]
    if not isinstance(plan, list) or not plan or len(plan) > 102:
        raise InputError("input.commit_plan must be a bounded non-empty array")
    validated: list[tuple[dict[str, Any], dict[str, Any]]] = []
    idempotency_keys: list[str] = []
    for index, raw in enumerate(plan):
        entry = strict(
            raw,
            {"role", "artifact_id", "idempotency_key", "draft"},
            set(),
            f"input.commit_plan[{index}]",
        )
        if entry["role"] not in {"lineage_chunk", "lineage_root", "report"}:
            raise InputError(f"input.commit_plan[{index}].role is unsupported")
        artifact_id = string(entry["artifact_id"], f"input.commit_plan[{index}].artifact_id", 128)
        if not SAFE_ID.fullmatch(artifact_id):
            raise InputError(f"input.commit_plan[{index}].artifact_id is unsafe")
        key = string(entry["idempotency_key"], f"input.commit_plan[{index}].idempotency_key", 256)
        if any(ord(character) < 33 or ord(character) > 126 for character in key):
            raise InputError(f"input.commit_plan[{index}].idempotency_key is invalid")
        idempotency_keys.append(key)
        if not isinstance(entry["draft"], dict) or entry["draft"].get("artifact_id") != artifact_id:
            raise InputError(f"input.commit_plan[{index}] draft identity mismatch")
        validated.append((entry, validate_artifact(entry["draft"], f"input.commit_plan[{index}].draft")))
    if len(idempotency_keys) != len(set(idempotency_keys)):
        raise InputError("input.commit_plan contains conflicting idempotency keys")
    if validated[-1][0]["role"] != "report" or sum(entry["role"] == "report" for entry, _ in validated) != 1:
        raise InputError("input.commit_plan must end with exactly one report")
    chunks = [(entry, result) for entry, result in validated if entry["role"] == "lineage_chunk"]
    roots = [(entry, result) for entry, result in validated if entry["role"] == "lineage_root"]
    report_entry, report_result = validated[-1]
    report_lineage = report_result["known_extensions"]["geonemo.ship-lineage/v1"]
    if chunks:
        if len(roots) != 1 or "chunk_artifact_ids" not in report_lineage:
            raise InputError("input.commit_plan chunked lineage requires exactly one root")
        chunk_ids: list[str] = []
        chunk_hashes: list[str] = []
        source_ids: list[str] = []
        for entry, result in chunks:
            extension = result["known_extensions"].get("geonemo.ship-lineage/v1")
            if extension is None or "source_artifact_ids" not in extension:
                raise InputError("input.commit_plan lineage chunk lacks inline lineage")
            chunk_ids.append(entry["artifact_id"])
            chunk_hashes.append(canonical_sha256(extension))
            source_ids.extend(extension["source_artifact_ids"])
        if source_ids != sorted(source_ids) or len(source_ids) != len(set(source_ids)):
            raise InputError("input.commit_plan lineage chunks overlap or are unordered")
        root_entry, root_result = roots[0]
        root = root_result["known_extensions"].get("geonemo.ship-lineage/v1")
        if root is None or "chunk_artifact_ids" not in root:
            raise InputError("input.commit_plan lineage root is invalid")
        expected_root = {
            "source_count": len(source_ids),
            "source_set_sha256": canonical_sha256(source_ids),
            "chunk_artifact_ids": chunk_ids,
            "chunk_hashes": chunk_hashes,
        }
        if root != expected_root or report_lineage != expected_root:
            raise InputError("input.commit_plan lineage root does not match chunks")
        if report_entry["draft"].get("derived_from") != [root_entry["artifact_id"]]:
            raise InputError("input.commit_plan report does not derive from lineage root")
    elif roots or "source_artifact_ids" not in report_lineage:
        raise InputError("input.commit_plan has an incomplete lineage structure")
    return {
        "commit_plan": plan,
        "artifact_ids": [entry["artifact_id"] for entry, _ in validated],
        "commit_plan_sha256": canonical_sha256(plan),
    }


def read_input() -> Any:
    raw = sys.stdin.buffer.read(MAX_INPUT_BYTES + 1)
    if len(raw) > MAX_INPUT_BYTES:
        raise InputError("input exceeds 64 MiB")
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise InputError("stdin must contain one JSON value") from exc


def emit(data: Any) -> None:
    result = {
        "ok": True,
        "status": "complete",
        "data": data,
        "warnings": [],
        "truncated": False,
        "provenance": {"implementation": "validate_ship_artifact.py/4.1.0"},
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
        "provenance": {"implementation": "validate_ship_artifact.py/4.1.0"},
    }, sort_keys=True, separators=(",", ":")))
    raise SystemExit(exit_code)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=("validate", "validate-commit-plan", "validate-exact-read", "validate-service-bundle"),
    )
    args = parser.parse_args()
    try:
        payload = read_input()
        if args.command == "validate-service-bundle":
            emit(service_bundle(payload))
        elif args.command == "validate-exact-read":
            emit(validate_exact_read(payload))
        elif args.command == "validate-commit-plan":
            emit(validate_commit_plan(payload))
        else:
            emit(validate_artifact(payload))
    except InputError as exc:
        print(f"Ship artifact validation failed: {exc}", file=sys.stderr)
        fail("invalid_input", str(exc), 2)
    except Exception as exc:
        print(f"Ship artifact validation failed safely ({type(exc).__name__})", file=sys.stderr)
        fail("execution_failed", "Ship artifact validation failed safely", 3)


if __name__ == "__main__":
    main()

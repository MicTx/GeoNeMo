#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Assess finite current measures against exact-read compatible history."""

from __future__ import annotations

import argparse
import json
import math
import sys
from typing import Any

MAX_MEASURES = 100
MAX_HISTORY = 10_000
MAX_INPUT_BYTES = 16 * 1024 * 1024
MAX_OUTPUT_BYTES = 16 * 1024 * 1024


class InputError(ValueError):
    pass


def strict_keys(value: dict[str, Any], allowed: set[str], label: str) -> None:
    extras = sorted(set(value) - allowed)
    if extras:
        raise InputError(f"{label} contains unknown fields: {', '.join(extras)}")


def finite(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise InputError(f"{label} must be a finite number")
    return float(value)


def measure(value: Any, label: str) -> dict[str, Any]:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return {"value": finite(value, label)}
    if not isinstance(value, dict):
        raise InputError(f"{label} must be a number or measure object")
    strict_keys(value, {"value", "unit", "method"}, label)
    result: dict[str, Any] = {"value": finite(value.get("value"), f"{label}.value")}
    for field in ("unit", "method"):
        item = value.get(field)
        if item is not None:
            if not isinstance(item, str) or not item.strip() or len(item) > 128:
                raise InputError(f"{label}.{field} is invalid")
            result[field] = item.strip()
    return result


def measures(value: Any, label: str) -> dict[str, dict[str, Any]]:
    if not isinstance(value, dict) or not value or len(value) > MAX_MEASURES:
        raise InputError(f"{label} must be a non-empty mapping of at most {MAX_MEASURES} measures")
    result = {}
    for name, item in value.items():
        if not isinstance(name, str) or not name.strip() or len(name) > 128:
            raise InputError(f"{label} contains an invalid measure name")
        result[name] = measure(item, f"{label}.{name}")
    return result


def read_input() -> dict[str, Any]:
    raw = sys.stdin.buffer.read(MAX_INPUT_BYTES + 1)
    if len(raw) > MAX_INPUT_BYTES:
        raise InputError("input exceeds 16 MiB")
    try:
        payload = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise InputError("stdin must contain one JSON object") from exc
    if not isinstance(payload, dict):
        raise InputError("input must be a JSON object")
    strict_keys(payload, {"current", "history", "subject", "history_complete", "minimum_samples", "deviation_sigma"}, "input")
    current = measures(payload.get("current"), "current")
    history = payload.get("history")
    if not isinstance(history, list) or len(history) > MAX_HISTORY:
        raise InputError(f"history must be an array of at most {MAX_HISTORY} entries")
    minimum = payload.get("minimum_samples", 3)
    if isinstance(minimum, bool) or not isinstance(minimum, int) or not 2 <= minimum <= MAX_HISTORY:
        raise InputError("minimum_samples must be an integer from 2 through 10000")
    sigma = finite(payload.get("deviation_sigma", 2.0), "deviation_sigma")
    if not 0.1 <= sigma <= 20:
        raise InputError("deviation_sigma must be from 0.1 through 20")
    subject = payload.get("subject")
    if subject is not None and (not isinstance(subject, str) or not subject.strip() or len(subject) > 512):
        raise InputError("subject is invalid")
    complete = payload.get("history_complete", False)
    if not isinstance(complete, bool):
        raise InputError("history_complete must be boolean")
    normalized_history = []
    seen = set()
    for index, item in enumerate(history):
        if not isinstance(item, dict):
            raise InputError(f"history[{index}] must be an object")
        strict_keys(item, {"artifact_id", "subject", "measures"}, f"history[{index}]")
        artifact_id = item.get("artifact_id")
        if not isinstance(artifact_id, str) or not artifact_id or len(artifact_id) > 256:
            raise InputError(f"history[{index}].artifact_id is invalid")
        if artifact_id in seen:
            raise InputError("history artifact IDs must be unique")
        seen.add(artifact_id)
        item_subject = item.get("subject")
        if item_subject is not None and not isinstance(item_subject, str):
            raise InputError(f"history[{index}].subject is invalid")
        normalized_history.append({"artifact_id": artifact_id, "subject": item_subject,
                                   "measures": measures(item.get("measures"), f"history[{index}].measures")})
    return {"current": current, "history": normalized_history, "subject": subject.strip() if subject else None,
            "history_complete": complete, "minimum_samples": minimum, "deviation_sigma": sigma}


def compatible(current: dict[str, Any], historic: dict[str, Any]) -> bool:
    if current.get("unit") != historic.get("unit"):
        return False
    return not (current.get("method") and historic.get("method") and current["method"] != historic["method"])


def stable_statistics(values: list[float], label: str) -> tuple[float, float, float, float, float]:
    """Return finite mean/deviation plus their scaled forms without squaring huge values."""
    scale = max(abs(value) for value in values)
    if scale == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    scaled = [value / scale for value in values]
    mean_scaled = math.fsum(scaled) / len(scaled)
    variance_scaled = math.fsum((value - mean_scaled) ** 2 for value in scaled) / (len(scaled) - 1)
    deviation_scaled = math.sqrt(max(0.0, variance_scaled))
    mean = mean_scaled * scale
    deviation = deviation_scaled * scale
    if not math.isfinite(mean) or not math.isfinite(deviation):
        raise InputError(f"{label} derived statistics exceed the finite numeric range")
    return mean, deviation, mean_scaled, deviation_scaled, scale


def stable_z_score(
    current: float,
    mean_scaled: float,
    deviation_scaled: float,
    history_scale: float,
    label: str,
) -> tuple[float | None, str]:
    comparison_scale = max(abs(current), history_scale)
    if comparison_scale == 0:
        return 0.0, "equal"
    current_common = current / comparison_scale
    mean_common = mean_scaled * (history_scale / comparison_scale)
    deviation_common = deviation_scaled * (history_scale / comparison_scale)
    delta_common = current_common - mean_common
    direction = "above" if delta_common > 0 else ("below" if delta_common < 0 else "equal")
    if deviation_common == 0:
        return None, direction
    z_score = delta_common / deviation_common
    if not math.isfinite(z_score):
        return None, direction
    return z_score, direction


def assess(payload: dict[str, Any]) -> tuple[str, dict[str, Any], list[str]]:
    populations: dict[str, list[tuple[str, float]]] = {name: [] for name in payload["current"]}
    excluded_subject = 0
    for artifact in payload["history"]:
        if payload["subject"] and artifact.get("subject") != payload["subject"]:
            excluded_subject += 1
            continue
        for name, current in payload["current"].items():
            historic = artifact["measures"].get(name)
            if historic and compatible(current, historic):
                populations[name].append((artifact["artifact_id"], historic["value"]))
    output = {}
    for name, current in payload["current"].items():
        samples = populations[name]
        base = {"value": current["value"], "unit": current.get("unit"), "method": current.get("method"),
                "samples": len(samples), "sample_artifact_ids": [artifact_id for artifact_id, _ in samples]}
        if not payload["history_complete"]:
            output[name] = {**base, "status": "incomplete_baseline"}
        elif len(samples) < payload["minimum_samples"]:
            output[name] = {**base, "status": "insufficient_baseline"}
        else:
            values = [value for _, value in samples]
            mean, deviation, mean_scaled, deviation_scaled, history_scale = stable_statistics(
                values, f"assessment {name}"
            )
            if deviation == 0:
                equal = current["value"] == mean
                z_score = 0.0 if equal else None
                direction = "equal" if equal else ("above" if current["value"] > mean else "below")
                deviates = not equal
            else:
                z_score, direction = stable_z_score(
                    current["value"], mean_scaled, deviation_scaled, history_scale,
                    f"assessment {name}",
                )
                deviates = z_score is None or abs(z_score) >= payload["deviation_sigma"]
            output[name] = {**base, "status": "deviates" if deviates else "within_baseline",
                            "mean": mean, "sample_standard_deviation": deviation,
                            "z_score": z_score, "direction": direction,
                            "deviation_sigma": payload["deviation_sigma"]}
    status = "incomplete_baseline" if not payload["history_complete"] else "complete"
    warnings = [f"excluded {excluded_subject} history entries with a different subject"] if excluded_subject else []
    return status, {"subject": payload["subject"], "assessments": output,
                    "history_complete": payload["history_complete"],
                    "method": "scaled_arithmetic_mean_sample_standard_deviation_z_score"}, warnings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("assess",))
    parser.parse_args()
    try:
        status, data, warnings = assess(read_input())
        result = {"ok": True, "status": status, "data": data, "warnings": warnings,
                  "truncated": False,
                  "provenance": {"implementation": "assess_measurements.py/2.0.0"}}
        encoded = json.dumps(result, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                             allow_nan=False).encode()
        if len(encoded) > MAX_OUTPUT_BYTES:
            raise InputError("output exceeds 16 MiB")
        sys.stdout.buffer.write(encoded + b"\n")
    except InputError as exc:
        print(f"assessment failed: {exc}", file=sys.stderr)
        print(json.dumps({"ok": False, "status": "error", "data": None, "warnings": [], "truncated": False,
                          "error": {"code": "invalid_input", "message": str(exc)},
                          "provenance": {"implementation": "assess_measurements.py/2.0.0"}},
                         sort_keys=True, separators=(",", ":")))
        raise SystemExit(2)
    except Exception as exc:
        print(f"assessment failed safely ({type(exc).__name__})", file=sys.stderr)
        print(json.dumps({"ok": False, "status": "error", "data": None, "warnings": [], "truncated": False,
                          "error": {"code": "execution_failed", "message": "assessment failed safely"},
                          "provenance": {"implementation": "assess_measurements.py/2.0.0"}},
                         sort_keys=True, separators=(",", ":")))
        raise SystemExit(3)


if __name__ == "__main__":
    main()

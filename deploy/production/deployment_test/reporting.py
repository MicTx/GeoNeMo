# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"Reproducible, offline JSON/Markdown evidence with explicit incomplete coverage."

from __future__ import annotations

import json
import math
from collections import defaultdict

from .state import private_file


def percentile(values, percent):
    ordered = sorted(values)
    if not ordered:
        return None
    position = (len(ordered) - 1) * percent / 100
    before, after = math.floor(position), math.ceil(position)
    return ordered[before] + (ordered[after] - ordered[before]) * (position - before)


def report(ledger, manifest):
    grouped = defaultdict(list)
    requests = ledger.events("request")
    for request in requests:
        grouped[request["operation"]].append(request)
    measurements = {}
    breaches = []
    for name, rows in sorted(grouped.items()):
        durations = [r["duration_ms"] for r in rows]
        measurements[name] = {
            "samples": len(rows),
            "bytes": sum(r["bytes"] for r in rows),
            "p50_ms": percentile(durations, 50),
            "p95_ms": percentile(durations, 95),
            "p99_ms": percentile(durations, 99),
            "unexpected_failures": sum(
                not r["expected_error"]
                and (r["status"] is None or r["status"] == 429 or r["status"] >= 500)
                for r in rows
            ),
        }
        threshold = manifest.p95_limits_ms.get(name)
        if threshold and measurements[name]["p95_ms"] > threshold:
            breaches.append({"operation": name, "p95_limit_ms": threshold})
    for name in manifest.p95_limits_ms.keys() - measurements.keys():
        breaches.append({"operation": name, "code": "latency_operation_not_observed"})
    if breaches and ledger.meta("status") == "passed":
        ledger.save("status", "failed")
        ledger.save("failure_code", "performance_threshold")
    scenarios = [
        json.loads(r[0])
        for r in ledger.db.execute(
            "SELECT value FROM meta WHERE key LIKE 'scenario:%' ORDER BY key"
        )
    ]
    observed = {value["name"] for value in scenarios}
    scenarios.extend(
        {"name": name, "status": "not_run", "code": "not_started"}
        for name in ledger.meta("planned_scenarios", [])
        if name not in observed
    )
    active = ledger.resources(active_only=True)
    pending = {(item["kind"], item["id"]): item for item in ledger.meta("remaining_work", [])}
    remaining = [
        pending.get(
            (item["kind"], item["id"]),
            {"kind": item["kind"], "id": item["id"], "code": "shutdown_unconfirmed"},
        )
        for item in active
    ]
    unresolved = ledger.unresolved()
    if (remaining or unresolved) and ledger.meta("status") in {"passed", "stopped"}:
        ledger.save("status", "incomplete")
        ledger.save("failure_code", "shutdown_unconfirmed")
    snapshot = {
        "schema_version": "geonemo-deployment-test-results/v1",
        "run_id": ledger.meta("run_id"),
        "profile": ledger.meta("profile"),
        "status": ledger.meta("status", "not_run"),
        "failure_code": ledger.meta("failure_code"),
        "target": ledger.meta("target"),
        "manifest_digest": ledger.meta("manifest_digest"),
        "scenarios": scenarios,
        "remaining_work": remaining,
        "unresolved_operations": unresolved,
        "request_count": ledger.meta("request_count", 0),
        "response_bytes": ledger.meta("response_bytes", 0),
        "measurements": measurements,
        "performance_breaches": breaches,
        "performance_status": "failed"
        if breaches
        else "evaluated"
        if manifest.p95_limits_ms
        else "profiled_without_slos",
        "agent_intervals": ledger.events("agent_run"),
        "agent_task_failures": ledger.events("agent_task_failure"),
        "detection_evidence": ledger.events("detection_outcome"),
        "publication_evidence": ledger.events("publication_receipts"),
        "warnings": [
            {
                "code": "durable_commit_without_final_message",
                "run_id": r["run_id"],
                "task_id": r["task_id"],
            }
            for r in ledger.events("agent_run")
            if r.get("durable_commit_without_final_message")
        ],
        "trace_evidence": ledger.events("trace"),
        "resource_evidence": ledger.events("resources"),
        "model_call_evidence": ledger.events("model_calls"),
        "catalog_read_evidence": ledger.events("catalog_reads"),
        "health_evidence": ledger.events("health"),
        "stop_evidence": ledger.events("operational_stop"),
        "load_stages": [
            json.loads(row[0])
            for row in ledger.db.execute(
                "SELECT value FROM meta WHERE key LIKE 'parallel-stage:%' ORDER BY key"
            )
        ],
    }
    private_file(ledger.root / "results.json", json.dumps(snapshot, indent=2))
    private_file(
        ledger.root / "progress.jsonl", "".join(json.dumps(e) + "\n" for e in ledger.events())
    )
    lines = [
        "# GeoNeMo deployment test",
        "",
        f"Run: `{snapshot['run_id']}`",
        "",
        f"Status: **{snapshot['status']}**. Profile: `{snapshot['profile']}`.",
        "",
        "| Scenario | Outcome | Evidence / check code |",
        "| --- | --- | --- |",
    ]
    for scenario in scenarios:
        lines.append(
            f"| {scenario['name']} | {scenario['status']} | "
            f"{scenario.get('code', 'Saved in results.json')} |"
        )
    if snapshot["warnings"]:
        lines.extend(
            [
                "",
                (
                    f"Durable commits with no final chat message: **{len(snapshot['warnings'])}**. "
                    "Their failed native run statuses and committed task identities "
                    "remain in results.json."
                ),
            ]
        )
    lines.extend(
        [
            "",
            "## Request measurements",
            "",
            (
                "Percentiles include retries. Sparse samples describe "
                "observations, not an established SLO."
            ),
            "",
            "| Operation | Samples | p50 ms | p95 ms | p99 ms |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for name, value in measurements.items():
        lines.append(
            f"| {name} | {value['samples']} | {value['p50_ms']:.1f} | "
            f"{value['p95_ms']:.1f} | {value['p99_ms']:.1f} |"
        )
    lines.extend(
        [
            "",
            f"Performance: `{snapshot['performance_status']}`.",
            "",
            f"Unconfirmed active workloads: **{len(snapshot['remaining_work'])}**.",
            "",
            "## Manual Console checks",
            "",
            "- Open the pinned target and verify its environment identity.",
            (
                "- Open retained test GKB findings; inspect sources, "
                "relationships, map and timeline."
            ),
            ("- Verify producer/consumer assessments reference the expected canonical findings."),
            ("- Inspect agent history, committed task outcomes, trace links and resource samples."),
            (
                "- Inspect stored embeddings and retained vessel reports; load "
                "candidate tiles and exports."
            ),
            (
                "- Confirm test-owned instances are stopped and operational "
                "health returned to baseline."
            ),
            "",
        ]
    )
    private_file(ledger.root / "report.md", "\n".join(lines))
    return snapshot

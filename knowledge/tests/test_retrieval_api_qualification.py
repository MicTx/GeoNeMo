# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline public-SDK evaluation contracts; no hosted or scientific pass claims."""

from __future__ import annotations

import importlib.util
import json
import sys
from copy import deepcopy
from pathlib import Path

import httpx
import pytest

from geonemo.client import GeoNeMoClient

SCRIPT = Path(__file__).resolve().parents[2] / "knowledge/scripts/qualify-retrieval-api.py"
SPEC = importlib.util.spec_from_file_location("retrieval_api_qualification", SCRIPT)
runner = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = runner
SPEC.loader.exec_module(runner)


@pytest.fixture
def labelled(tmp_path):
    value = {
        "kind": "synthetic",
        "corpus_id": "corpus-fixture",
        "profile_id": "profile-fixture",
        "expected_manifest_id": "manifest-fixture",
        "expected_membership_revision": 4,
        "expected_source_watermark": "inventory-fixture",
        "expected_coverage": {
            "source_count": 3,
            "eligible_sources": 3,
            "missing_source_spaces": 0,
            "searchable_vectors": 30,
        },
        "queries": [
            {
                "request": {"queries": {"space-fixture": {"kind": "vector", "values": [1.0, 2.0]}}},
                "expected_artifacts": ["artifact-a", "artifact-b"],
                "expected_sources": [
                    {"authority": "gkb", "source_id": "private-doc-1"},
                    {"authority": "gkb", "source_id": "private-doc-2"},
                ],
            },
            {
                "request": {
                    "queries": {"space-fixture": {"kind": "artifact", "artifact_id": "artifact-c"}}
                },
                "expected_artifacts": ["artifact-c"],
                "expected_sources": [{"authority": "gkb", "source_id": "private-doc-3"}],
            },
        ],
    }
    path = tmp_path / "labels.json"
    path.write_text(json.dumps(value))
    return path, value


def payload(artifact, source):
    return {
        "items": [
            {
                "id": artifact,
                "score": 0.1,
                "matches": [
                    {
                        "artifact_id": artifact,
                        "representation_id": "representation-fixture",
                        "source": {
                            "authority": "gkb",
                            "source_id": source,
                            "revision": "revision-fixture",
                            "media_type": "text/markdown",
                            "metadata_json": "{}",
                        },
                        "space_id": "space-fixture",
                        "locator": {},
                        "rank": 1,
                        "score": 0.2,
                    }
                ],
            }
        ],
        "profile_id": "profile-fixture",
        "manifest_id": "manifest-fixture",
        "snapshot_id": None,
        "historical": False,
        "membership_revision": 4,
        "source_watermark": "inventory-fixture",
        "coverage": {
            "source_count": 3,
            "eligible_sources": 3,
            "missing_source_spaces": 0,
            "searchable_vectors": 30,
        },
        "partial": False,
        "truncated": True,
        "fusion": "reciprocal_rank_fusion",
    }


def sdk_fixture(*, mutate_result=None, mutate_final=None, error=False, timeout=10):
    calls, answers = (
        [],
        [payload("artifact-a", "private-doc-1"), payload("artifact-c", "private-doc-3")],
    )
    searches, corpora = 0, 0

    def handle(request):
        nonlocal searches, corpora
        calls.append(request)
        assert request.headers["authorization"] == "Bearer never-export-this-token"
        if request.method == "GET":
            result = {
                "id": "corpus-fixture",
                "maintained": True,
                "automatic": False,
                "revision": 4,
                "source_watermark": "inventory-fixture",
                "manifest_id": "manifest-fixture",
                "counts": {"sources": 3},
            }
            corpora += 1
            if corpora == 2 and mutate_final:
                mutate_final(result)
            return httpx.Response(200, json=result)
        if error:
            return httpx.Response(500, json={"secret": "private-doc-1 never-export-this-token"})
        body = json.loads(request.content)
        assert body["require_current"] and body["limit"] == 1
        result = deepcopy(answers[searches % len(answers)])
        if mutate_result:
            mutate_result(result, searches)
        searches += 1
        return httpx.Response(200, json=result)

    http = httpx.Client(transport=httpx.MockTransport(handle))
    sdk = GeoNeMoClient(
        "https://private.example", token="never-export-this-token", client=http, timeout=timeout
    )
    return sdk, http, calls


def test_preflight_never_reads_token_or_constructs_client(labelled, monkeypatch, capsys):
    path, _ = labelled

    def forbidden(*args, **kwargs):
        raise AssertionError("preflight touched credentials or API")

    monkeypatch.setattr(runner, "read_token", forbidden)
    assert (
        runner.main(
            ["--queryset", str(path), "--url", "https://private.example", "--k", "1"],
            client_factory=forbidden,
        )
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "preflight" and report["api_calls"] == 0
    assert "private.example" not in json.dumps(report)


def test_public_sdk_recall_latency_and_sanitized_export(labelled):
    path, _ = labelled
    queries = runner.load_queryset(path, k=1, min_recall=0.75)
    sdk, http, calls = sdk_fixture()
    samples = iter([0.0, 0.01, 1.0, 1.03])
    with sdk, http:
        report = runner.evaluate(
            sdk.retrieval, queries, min_recall=0.75, max_p95_ms=31, clock=lambda: next(samples)
        )
    assert report["status"] == "passed_user_targets"
    assert report["artifact_recall_at_k"] == report["source_recall_at_k"] == 0.75
    assert report["p50_ms"] == pytest.approx(10)
    assert report["p95_ms"] == pytest.approx(30)
    assert report["percentile_method"] == "nearest_rank"
    assert report["elapsed_seconds"] == pytest.approx(1.03)
    assert report["sequential_successful_requests_per_second"] == pytest.approx(2 / 1.03)
    assert "concurrency=1" in report["throughput_scope"]
    assert [call.method for call in calls] == ["GET", "POST", "POST", "GET"]
    exported = json.dumps(report)
    assert all(
        secret not in exported
        for secret in [
            "private.example",
            "private-doc",
            "artifact-a",
            "never-export-this-token",
            "manifest-fixture",
        ]
    )


@pytest.mark.parametrize("target,latency_target", [(0.76, None), (0.75, 28)])
def test_user_numeric_target_failure_is_not_a_pass(labelled, target, latency_target):
    queries = runner.load_queryset(labelled[0], k=1, min_recall=target)
    sdk, http, _ = sdk_fixture()
    samples = iter([0.0, 0.01, 1.0, 1.03])
    with sdk, http:
        report = runner.evaluate(
            sdk.retrieval,
            queries,
            min_recall=target,
            max_p95_ms=latency_target,
            clock=lambda: next(samples),
        )
    assert report["status"] == "failed_user_targets"


@pytest.mark.parametrize(
    "mutation,expected",
    [
        (lambda result: result.update(manifest_id="manifest-other"), "serving_pin_changed"),
        (lambda result: result.update(source_watermark="new-watermark"), "serving_pin_changed"),
        (lambda result: result.update(partial=True), "complete_coverage_changed"),
        (
            lambda result: result["coverage"].update(searchable_vectors=31),
            "complete_coverage_changed",
        ),
        (lambda result: result.update(historical=True), "snapshot_contract_changed"),
    ],
)
def test_midrun_instability_fails_closed_without_further_queries(labelled, mutation, expected):
    queries = runner.load_queryset(labelled[0], k=1, min_recall=0.5)
    sdk, http, calls = sdk_fixture(mutate_result=lambda result, ordinal: mutation(result))
    with sdk, http:
        report = runner.evaluate(sdk.retrieval, queries, min_recall=0.5)
    assert report["status"] == "failed" and report["failure"] == expected
    assert report["completed_queries"] == 0 and len(calls) == 2


def test_final_inventory_change_and_sdk_errors_do_not_leak_data(labelled):
    queries = runner.load_queryset(labelled[0], k=1, min_recall=0.5)
    for options, code in [
        ({"mutate_final": lambda value: value.update(revision=5)}, "final_inventory_pin_changed"),
        ({"error": True}, "public_sdk_request_failed"),
    ]:
        sdk, http, _ = sdk_fixture(**options)
        with sdk, http:
            report = runner.evaluate(sdk.retrieval, queries, min_recall=0.5)
        assert report["status"] == "failed" and report["failure"] == code
        assert "never-export" not in json.dumps(report) and "private-doc" not in json.dumps(report)


def test_scientific_labels_require_user_supplied_numeric_target(labelled):
    path, value = labelled
    value["kind"] = "scientific"
    path.write_text(json.dumps(value))
    with pytest.raises(runner.QualificationError, match="scientific_recall_target_required"):
        runner.load_queryset(path, k=1, min_recall=None)
    assert runner.load_queryset(path, k=1, min_recall=0.8).kind == "scientific"


@pytest.mark.parametrize(
    "url",
    [
        "http://remote.example",
        "https://user:secret@remote.example",
        "https://remote.example/?token=secret",
        "http://127.1",
    ],
)
def test_unsafe_endpoint_is_rejected_without_network(url):
    with pytest.raises(runner.QualificationError, match="https_or_loopback"):
        runner.validate_endpoint(url)


@pytest.mark.parametrize(
    "url",
    [
        "https://remote.example/base",
        "http://127.0.0.1:8000",
        "http://[::1]:8000",
        "http://localhost:8000",
    ],
)
def test_https_or_literal_loopback_is_allowed(url):
    assert runner.validate_endpoint(url) == url


def test_token_file_requires_owner_private_mode_and_no_symlink(tmp_path):
    path = tmp_path / "token"
    path.write_text("never-export-this-token\n")
    path.chmod(0o600)
    assert runner.read_token(path) == "never-export-this-token"
    path.chmod(0o640)
    with pytest.raises(runner.QualificationError, match="mode_0600"):
        runner.read_token(path)
    path.chmod(0o600)
    link = tmp_path / "symlink"
    link.symlink_to(path)
    with pytest.raises(runner.QualificationError, match="mode_0600"):
        runner.read_token(link)


def test_duplicate_or_unbounded_query_labels_fail_before_api(labelled):
    path, value = labelled
    value["queries"][0]["expected_artifacts"] *= 2
    path.write_text(json.dumps(value))
    with pytest.raises(runner.QualificationError, match="unique_nonempty"):
        runner.load_queryset(path, k=1, min_recall=None)
    value["queries"] = value["queries"] * 129
    path.write_text(json.dumps(value))
    with pytest.raises(runner.QualificationError, match="query_count"):
        runner.load_queryset(path, k=1, min_recall=None)


def test_missing_coverage_and_nonfinite_json_are_rejected(labelled):
    path, value = labelled
    value["expected_coverage"]["missing_source_spaces"] = 1
    path.write_text(json.dumps(value))
    with pytest.raises(runner.QualificationError, match="complete_coverage"):
        runner.load_queryset(path, k=1, min_recall=None)
    path.write_text('{"invalid":NaN}')
    with pytest.raises(runner.QualificationError, match="non_finite"):
        runner.load_queryset(path, k=1, min_recall=None)


def test_invalid_ca_fails_preflight_without_api(labelled, tmp_path, capsys):
    ca = tmp_path / "invalid-ca.pem"
    ca.write_text("not a CA certificate")
    code = runner.main(
        ["--queryset", str(labelled[0]), "--url", "https://private.example", "--ca-file", str(ca)]
    )
    assert code == 1 and json.loads(capsys.readouterr().out)["status"] == "failed"


def test_explicit_run_uses_token_file_and_exports_only_aggregate(labelled, tmp_path, capsys):
    token = tmp_path / "token"
    token.write_text("never-export-this-token")
    token.chmod(0o600)
    destination = tmp_path / "aggregate.json"
    sdk, http, calls = sdk_fixture()

    def factory(endpoint, **kwargs):
        assert endpoint == "https://private.example"
        assert kwargs["token"] == "never-export-this-token"
        assert kwargs["timeout"] == 30
        return sdk

    with http:
        code = runner.main(
            [
                "--queryset",
                str(labelled[0]),
                "--url",
                "https://private.example",
                "--k",
                "1",
                "--token-file",
                str(token),
                "--report",
                str(destination),
                "--run",
            ],
            client_factory=factory,
        )
    assert code == 0 and len(calls) == 4
    report = json.loads(destination.read_text())
    assert report["status"] == "measured_without_acceptance_target"
    assert report["completed_queries"] == 2
    assert json.loads(capsys.readouterr().out) == report
    assert "never-export" not in destination.read_text()


def test_initial_inventory_pin_failure_performs_no_search(labelled):
    queries = runner.load_queryset(labelled[0], k=1, min_recall=None)
    sdk, http, calls = sdk_fixture()
    queries = runner.QuerySet(
        queries.kind,
        queries.sha256,
        queries.corpus_id,
        queries.profile_id,
        "other-manifest",
        queries.membership_revision,
        queries.source_watermark,
        queries.coverage,
        queries.queries,
    )
    with sdk, http:
        report = runner.evaluate(sdk.retrieval, queries)
    assert report["failure"] == "initial_inventory_pin_mismatch"
    assert report["completed_queries"] == 0 and len(calls) == 1
    assert report["elapsed_seconds"] == 0
    assert report["sequential_successful_requests_per_second"] is None


def test_public_sdk_applies_timeout_to_provided_httpx_client(labelled):
    queries = runner.load_queryset(labelled[0], k=1, min_recall=None)
    sdk, http, calls = sdk_fixture(timeout=7.25)
    with sdk, http:
        report = runner.evaluate(sdk.retrieval, queries)
    assert report["completed_queries"] == 2
    assert len(calls) == 4
    assert all(
        request.extensions["timeout"]
        == {"connect": 7.25, "read": 7.25, "write": 7.25, "pool": 7.25}
        for request in calls
    )


def test_failed_request_remains_in_elapsed_denominator(labelled):
    queries = runner.load_queryset(labelled[0], k=1, min_recall=None)
    sdk, http, _ = sdk_fixture(
        mutate_result=lambda result, index: result.update(partial=True) if index == 1 else None
    )
    samples = iter([0.0, 0.01, 1.0, 2.0])
    with sdk, http:
        report = runner.evaluate(sdk.retrieval, queries, clock=lambda: next(samples))
    assert report["failure"] == "complete_coverage_changed"
    assert report["completed_queries"] == 1
    assert report["elapsed_seconds"] == 2
    assert report["sequential_successful_requests_per_second"] == 0.5
    assert report["p95_ms"] == 10


def test_token_file_wrong_owner_rejected(tmp_path, monkeypatch):
    token = tmp_path / "token"
    token.write_text("private-token")
    token.chmod(0o600)
    other_owner = token.stat().st_uid + 1
    monkeypatch.setattr(runner.os, "geteuid", lambda: other_owner)
    with pytest.raises(runner.QualificationError, match="owned_mode_0600"):
        runner.read_token(token)


def test_interactive_token_uses_getpass_and_noninteractive_requires_file(monkeypatch):
    from types import SimpleNamespace

    calls = []
    monkeypatch.setattr(runner.sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(
        runner.getpass, "getpass", lambda prompt: calls.append(prompt) or "private-token"
    )
    assert runner.read_token(None) == "private-token" and len(calls) == 1
    monkeypatch.setattr(runner.sys, "stdin", SimpleNamespace(isatty=lambda: False))
    with pytest.raises(runner.QualificationError, match="interactive_prompt_or_token_file"):
        runner.read_token(None)
    assert len(calls) == 1


def test_explicit_warmup_and_repeats_exclude_warmup_samples(labelled):
    queries = runner.load_queryset(labelled[0], k=1, min_recall=None)
    sdk, http, calls = sdk_fixture()
    # First request is warmup; its deliberately large time must not enter latency.
    samples = iter([0.0, 4.0, 10.0, 10.01, 11.0, 11.02, 12.0, 12.03, 13.0, 13.04])
    with sdk, http:
        report = runner.evaluate(
            sdk.retrieval,
            queries,
            repeat=2,
            warmup=1,
            clock=lambda: next(samples),
        )
    assert report["warmup_completed"] == 1
    assert report["unique_queries"] == 2 and report["planned_queries"] == 4
    assert report["completed_queries"] == 4 and report["failed_queries"] == 0
    assert report["not_started_queries"] == 0
    assert report["p50_ms"] == pytest.approx(20)
    assert report["p95_ms"] == report["p99_ms"] == pytest.approx(40)
    assert report["elapsed_seconds"] == pytest.approx(3.04)
    assert report["successful_requests_per_second"] == pytest.approx(4 / 3.04)
    assert [request.method for request in calls] == ["GET", *["POST"] * 5, "GET"]


def test_warmup_failure_never_starts_measured_work(labelled):
    queries = runner.load_queryset(labelled[0], k=1, min_recall=None)
    sdk, http, calls = sdk_fixture(error=True)
    with sdk, http:
        report = runner.evaluate(sdk.retrieval, queries, warmup=2)
    assert report["failure"] == "warmup_public_sdk_request_failed"
    assert report["warmup_completed"] == report["completed_queries"] == 0
    assert report["not_started_queries"] == 2 and report["p95_ms"] is None
    assert len(calls) == 2


def test_concurrent_workload_overlaps_but_never_exceeds_admitted_budget(labelled):
    from threading import Barrier, Lock

    queries = runner.load_queryset(labelled[0], k=1, min_recall=1.0)
    lock, barrier = Lock(), Barrier(2)
    active = maximum = searched = 0
    sdk, http, calls = sdk_fixture()
    original = http._transport.handler

    def handle(request):
        nonlocal active, maximum, searched
        if request.method == "GET":
            return original(request)
        with lock:
            active += 1
            searched += 1
            maximum = max(active, maximum)
        try:
            # A serial implementation cannot cross this barrier.
            barrier.wait(timeout=5)
            body = json.loads(request.content)
            query = body["queries"]["space-fixture"]
            result = payload(
                "artifact-c" if query["kind"] == "artifact" else "artifact-a",
                "private-doc-3" if query["kind"] == "artifact" else "private-doc-1",
            )
            return httpx.Response(200, json=result)
        finally:
            with lock:
                active -= 1

    http._transport.handler = handle
    with sdk, http:
        report = runner.evaluate(sdk.retrieval, queries, concurrency=2, repeat=3, min_recall=1.0)
    assert maximum == 2 and active == 0 and searched == 6
    assert report["completed_queries"] == 6 and report["failed_queries"] == 0
    assert report["artifact_recall_at_k"] == report["source_recall_at_k"] == 0.75
    assert report["status"] == "failed_user_targets"  # Concurrency must not weaken recall.
    assert report["successful_requests_per_second"] > 0
    assert report["sequential_successful_requests_per_second"] is None
    assert "concurrency=2" in report["throughput_scope"]
    assert len(calls) == 2  # Only the initial/final inventory reads use the original handler.
    assert "private-doc" not in json.dumps(report)


def test_concurrent_pin_failure_stops_new_work_and_drains_inflight(labelled):
    from threading import Barrier, Lock

    queries = runner.load_queryset(labelled[0], k=1, min_recall=None)
    barrier, lock = Barrier(2), Lock()
    sdk, http, _ = sdk_fixture()
    original = http._transport.handler
    searched = 0

    def handle(request):
        nonlocal searched
        if request.method == "GET":
            return original(request)
        with lock:
            searched += 1
        barrier.wait(timeout=5)
        result = payload("artifact-a", "private-doc-1")
        result["manifest_id"] = "changed"
        return httpx.Response(200, json=result)

    http._transport.handler = handle
    with sdk, http:
        report = runner.evaluate(sdk.retrieval, queries, concurrency=2, repeat=4)
    assert searched == 2
    assert report["status"] == "failed" and report["failure"] == "serving_pin_changed"
    assert report["failed_queries"] == 2 and report["completed_queries"] == 0
    assert report["not_started_queries"] == 6
    assert not report["serving_pins_and_full_coverage_stable"]
    assert report["p95_ms"] is None and report["elapsed_seconds"] > 0


@pytest.mark.parametrize(
    "options",
    [
        {"concurrency": 0},
        {"concurrency": 9},
        {"repeat": 0},
        {"repeat": 101},
        {"warmup": -1},
        {"warmup": 101},
    ],
)
def test_invalid_workload_fails_preflight_without_credentials(
    labelled, options, monkeypatch, capsys
):
    def forbidden(*args, **kwargs):
        pytest.fail("invalid workload reached credentials or the API")

    monkeypatch.setattr(runner, "read_token", forbidden)
    args = ["--queryset", str(labelled[0]), "--url", "https://private.example", "--run"]
    for key, value in options.items():
        args.extend(["--" + key, str(value)])
    assert runner.main(args, client_factory=forbidden) == 1
    assert json.loads(capsys.readouterr().out)["failure"] == "invalid_workload_budget"


def test_repeated_request_budget_is_bounded_before_execution(labelled):
    from dataclasses import replace

    queries = runner.load_queryset(labelled[0], k=1, min_recall=None)
    queries = replace(queries, queries=queries.queries * 100)
    with pytest.raises(runner.QualificationError, match="invalid_workload_budget"):
        runner.validate_workload(queries, concurrency=8, repeat=100, warmup=0)

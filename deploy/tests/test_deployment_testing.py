# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"Offline deployment runner recovery and evidence tests; no credential/live access."

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import httpx
import pytest

from deploy_parts import listed, missing

# The production deployment test exercises every production part through its client, so it
# skips when one is not here (design section 2.7).
if missing(*listed("production")):
    pytest.skip(
        "the production deployment test needs every production part", allow_module_level=True
    )

from deployment_test.agents import AgentScenarios, overlap
from deployment_test.config import Manifest
from deployment_test.reporting import report
from deployment_test.runner import (
    Runner,
    create_run,
    paginate,
    record_fingerprint,
    restore_run,
)
from deployment_test.state import AbortRun, CheckFailed, Incomplete, Ledger
from deployment_test.transport import (
    API,
    Budget,
    MeasuredTransport,
    is_incomplete,
    public_error,
)
from geonemo.client.artifacts import ArtifactDraft, EvidenceRef, KnowledgeArtifact, Source
from geonemo.client.errors import ServicesTimeoutError
from test_api_contract import service_clients  # noqa: F401

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def manifest():
    return Manifest.model_validate(
        {
            "target": {
                "api_url": "http://testserver",
                "server_identity": "geonemo-services",
                "environment": "isolated-development",
            },
            "scenarios": ["catalog", "gkb-read"],
            "fixtures": [
                {
                    "collection": "imagery",
                    "expected_count": 2,
                    "records": [{"id": "a", "media": False}, {"id": "b", "media": False}],
                }
            ],
            "limits": {
                "poll_seconds": 0.01,
                "requests_per_second": 100,
                "request_timeout": 1,
                "operation_timeout": 1,
                "drain_seconds": 1,
            },
        }
    )


@pytest.fixture
def ledger(tmp_path):
    value = Ledger(tmp_path / "run", create=True)
    try:
        yield value
    finally:
        value.close()


@pytest.fixture(autouse=True)
def no_local_credentials(monkeypatch):
    monkeypatch.setenv("GEONEMO_SERVICES_TOKEN", "offline-test-only")
    monkeypatch.setenv("GEONEMO_MCP_TOKEN", "offline-test-only")
    import geonemo.client.credentials as credentials

    def forbidden(*args, **kwargs):
        raise AssertionError("offline runner tests must never load local credentials")

    monkeypatch.setattr(credentials, "load_credentials", forbidden)


def test_journal_reader_snapshot_cannot_block_durable_receipts(ledger):
    for index in range(3):
        ledger.intent(str(index), "task", {"message": "frozen"}, maximum=3)
    reader = sqlite3.connect("file:" + str(ledger.root / "ledger.sqlite3") + "?mode=ro", uri=True)
    try:
        cursor = reader.execute("SELECT key,status FROM operations ORDER BY key")
        assert cursor.fetchone() == ("0", "pending")
        # Keep the external read transaction open while the owner writes a receipt.
        ledger.receipt("0", {"id": "accepted-task"})
        assert cursor.fetchall() == [("1", "pending"), ("2", "pending")]
        assert reader.execute("SELECT status FROM operations WHERE key='0'").fetchone() == (
            "complete",
        )
        assert ledger.db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        for suffix in ("-wal", "-shm"):
            assert (ledger.root / ("ledger.sqlite3" + suffix)).stat().st_mode & 0o077 == 0
    finally:
        reader.close()


@pytest.mark.parametrize(
    ("code", "public"),
    [
        (sqlite3.SQLITE_BUSY, "journal_locked"),
        (sqlite3.SQLITE_FULL, "journal_storage_exhausted"),
        (sqlite3.SQLITE_READONLY, "journal_readonly"),
    ],
)
def test_journal_operational_errors_are_incomplete_and_redacted(code, public):
    error = sqlite3.OperationalError("private local path or database contents")
    error.sqlite_errorcode = code
    assert public_error(error) == public
    assert is_incomplete(error)


def test_group_shutdown_has_independent_capacity_and_preserves_abort(manifest, ledger, monkeypatch):
    runner = Runner(manifest, ledger)
    suite = AgentScenarios(runner)
    identifiers = ["owned-" + str(i) for i in range(4)]
    for identifier in identifiers:
        ledger.track_resource("agent", identifier, "launch")
    barrier = threading.Barrier(4)
    delivered = []

    def control(method, path):
        assert runner.api.budget.draining
        delivered.append(path)
        barrier.wait(timeout=2)

    def detail(identifier):
        assert runner.api.budget.draining and len(delivered) == 4
        return {"instance": {"status": "stopped"}}

    monkeypatch.setattr(runner.api, "json", control)
    monkeypatch.setattr(suite, "detail", detail)
    runner.api.budget.stopped.set()
    runner.pool.shutdown(wait=True)
    try:
        suite.stop_instances(identifiers)
        assert not ledger.resources(active_only=True)
        assert runner.api.budget.stopped.is_set()
        assert not runner.api.budget.draining
    finally:
        runner.close()


def test_parallel_startup_batches_preserve_full_task_wave_and_owned_ids(
    manifest, ledger, monkeypatch
):
    config = manifest.model_dump(mode="json")
    config["workload"]["startup_batch_size"] = 2
    runner = Runner(Manifest.model_validate(config), ledger)
    suite = AgentScenarios(runner)
    lock = threading.Lock()
    launched, ready, submitted, stopped = [], set(), [], []
    outstanding = []

    def launch(role, name, prompt, **kwargs):
        with lock:
            launched.append(name)
            outstanding.append(len(launched) - len(ready))
            assert outstanding[-1] <= 2
        return name

    def admit(identifier):
        with lock:
            ready.add(identifier)

    def submit(identifier, name, prompt):
        assert len(ready) == 8
        submitted.append(identifier)
        return {"id": identifier, "run_id": identifier}

    monkeypatch.setattr(suite, "launch", launch)
    monkeypatch.setattr(suite, "ready", admit)
    monkeypatch.setattr(suite, "submit_task", submit)
    monkeypatch.setattr(suite, "wait_task", lambda identifier, task: task)
    monkeypatch.setattr(suite, "verify_worker", lambda *args: None)
    monkeypatch.setattr(suite, "verify_computation", lambda *args: None)
    monkeypatch.setattr(suite, "stop_instances", lambda ids: stopped.extend(ids))
    monkeypatch.setattr(
        runner.api,
        "json",
        lambda *args: {
            "id": args[1].rsplit("/", 1)[-1],
            "started_at": "2026-10-15T00:00:00Z",
            "completed_at": "2026-10-15T00:00:01Z",
        },
    )
    try:
        value = suite.parallel_stage("bounded-startup", 8, "shared", 1)
        assert value["target"] == value["tasks"] == value["observed_peak"] == 8
        assert value["startup_batch_size"] == max(outstanding) == 2
        assert value["startup_seconds"] >= 0
        assert set(launched) == ready == set(submitted) == set(stopped)
    finally:
        runner.close()


def test_http_stop_retains_trigger_and_does_not_claim_budget_exhaustion(manifest, ledger):
    runner = Runner(manifest, ledger)
    budget = runner.api.budget
    try:
        for status in [200] * 18 + [503] * 2:
            budget.measured("GET readiness", budget.clock(), status, 0)
        assert budget.count < budget.limits.max_requests
        assert budget.clock() < budget.deadline
        with pytest.raises(AbortRun, match="http_error_rate"):
            runner.wait(lambda: pytest.fail("stopped work must not be fetched"), bool)
        evidence = report(ledger, manifest)["stop_evidence"]
        assert len(evidence) == 1
        assert evidence[0]["samples"] == 20
        assert evidence[0]["unexpected_failures"] == 2
        budget.stop("required_readiness_failed", consecutive_failures=3)
        assert budget.stop_code == "http_error_rate"
        with budget.cleanup():
            budget.check_limits()
    finally:
        runner.close()


@pytest.mark.parametrize("exhausted", ["duration", "request", "response_byte"])
def test_independent_budgets_preserve_precise_codes(manifest, ledger, exhausted):
    clock_value = [100.0]
    budget = Budget(manifest, ledger, clock=lambda: clock_value[0])
    if exhausted == "duration":
        clock_value[0] += budget.limits.duration_seconds + 1
    elif exhausted == "request":
        budget.count = budget.limits.max_requests
    else:
        with pytest.raises(AbortRun, match="response_byte_budget"):
            budget.consume(budget.limits.max_bytes + 1)
    with pytest.raises(AbortRun, match=exhausted + "_budget"):
        budget.check_limits()


@pytest.mark.parametrize("code", ["operational_stop", "request_budget", "duration_budget"])
def test_monitor_does_not_turn_local_abort_into_readiness_failure(
    manifest, ledger, monkeypatch, code
):
    runner = Runner(manifest, ledger)

    class Polls:
        def wait(self, seconds):
            return False

        def set(self):
            pass

    runner.stop_monitor = Polls()

    def cancelled(*args, **kwargs):
        raise AbortRun(code)

    monkeypatch.setattr(runner.api, "json", cancelled)
    try:
        runner.monitor()
        assert not ledger.events("health")
        assert not ledger.events("operational_stop")
        assert runner.api.budget.stop_code is None
    finally:
        runner.close()


def test_unready_components_are_retained_without_private_details(manifest, ledger, monkeypatch):
    runner = Runner(manifest, ledger)

    class Polls:
        def wait(self, seconds):
            return False

        def set(self):
            pass

    runner.stop_monitor = Polls()

    def readiness(method, path, **kwargs):
        assert kwargs["accepted_statuses"] == (503,)
        return {
            "ready": False,
            "checks": [
                {"name": "nemo-platform", "state": "failed", "detail": "private provider key"}
            ],
        }

    monkeypatch.setattr(runner.api, "json", readiness)
    try:
        runner.monitor()
        value = report(ledger, manifest)
        assert len(value["health_evidence"]) == 3
        assert value["health_evidence"][-1]["unready_checks"] == [
            {"name": "nemo-platform", "state": "failed"}
        ]
        assert runner.api.budget.stopped.is_set()
        assert value["stop_evidence"][0]["code"] == "required_readiness_failed"
        assert "private provider key" not in json.dumps(value)
    finally:
        runner.close()


@pytest.mark.parametrize("eventual", ["semantic", "empty", "fallback"])
def test_semantic_visibility_waits_for_vectors_without_accepting_lexical_fallback(
    manifest, ledger, monkeypatch, eventual
):
    from types import SimpleNamespace

    from deployment_test.scenarios import ServiceScenarios

    config = manifest.model_dump(mode="json")
    config["limits"]["operation_timeout"] = 0.2
    config["retrieval"] = {
        "gkb": {
            "corpus_id": "gkb",
            "profile_id": "profile",
            "space_id": "space",
            "source_key": "source",
            "query_artifact_id": "artifact",
        }
    }
    runner = Runner(Manifest.model_validate(config), ledger)
    fallback = {
        "items": [{"id": "source"}],
        "coverage": {"missing_source_spaces": 1},
        "partial": True,
    }
    semantic = {
        "items": [{"id": "source"}],
        "coverage": {"missing_source_spaces": 0},
        "partial": False,
    }
    calls = []

    def search(request):
        assert request.require_current and request.corpus_id == "gkb"
        assert request.queries["space"].artifact_id == "artifact"
        calls.append(request)
        if len(calls) == 1 or eventual == "empty":
            return {"items": [], "coverage": {"missing_source_spaces": 0}, "partial": False}
        if len(calls) == 2 or eventual == "fallback":
            return fallback
        return semantic

    client = SimpleNamespace(retrieval=SimpleNamespace(search=search))
    monkeypatch.setattr(runner.api, "read", lambda callback: callback(client))
    try:
        if eventual == "semantic":
            assert ServiceScenarios(runner).semantic_search() == semantic
            assert len(calls) == 3
        else:
            with pytest.raises(Incomplete, match="gkb_semantic_not_demonstrated"):
                ServiceScenarios(runner).semantic_search()
            assert len(calls) > 1
    finally:
        runner.close()


def test_live_discovery_uses_versioned_contract_behind_console_ingress(
    manifest, ledger, monkeypatch
):
    from deployment_test.scenarios import ServiceScenarios

    runner = Runner(manifest, ledger)
    requested = []

    def discovery(method, path):
        requested.append(path)
        assert method == "GET" and path == "/v1/discovery"
        return {
            "api_version": "v1",
            "server_version": "0.1.0",
            "capabilities": [
                {"available": True, "routes": [path]}
                for path in ("/v1/health/ready", "/v1/catalog/search", "/v1/gkb/artifacts")
            ],
        }

    monkeypatch.setattr(runner.api, "json", discovery)
    monkeypatch.setattr(
        runner.api,
        "mcp",
        lambda **kwargs: {
            "tools": ["catalog_get_record", "catalog_search", "gkb_get_artifact", "gkb_publish"]
        },
    )
    try:
        result = ServiceScenarios(runner).discovery()
        assert result["api_version"] == "v1"
        assert result["server_version"] == "0.1.0"
        assert requested == ["/v1/discovery"]
    finally:
        runner.close()


@pytest.mark.parametrize(
    ("status", "code"),
    [(401, "mcp_authentication_required"), (403, "mcp_scope_denied"), (200, None)],
)
def test_mcp_auth_prerequisites_use_measured_status(manifest, ledger, monkeypatch, status, code):
    api = API(manifest, ledger, "offline")

    async def fail(**kwargs):
        ledger.event("request", {"operation": "POST MCP", "status": status})
        raise RuntimeError("private provider error or credential material")

    monkeypatch.setattr(api, "_mcp", fail)
    try:
        if code:
            with pytest.raises(Incomplete, match=code) as caught:
                api.mcp()
            assert "private" not in str(caught.value)
        else:
            with pytest.raises(RuntimeError):
                api.mcp()
    finally:
        api.close()


def test_mcp_previous_auth_failure_does_not_mask_current_failure(manifest, ledger, monkeypatch):
    api = API(manifest, ledger, "offline")
    ledger.event("request", {"operation": "POST MCP", "status": 401})

    async def fail(**kwargs):
        raise RuntimeError("local_failure")

    monkeypatch.setattr(api, "_mcp", fail)
    try:
        with pytest.raises(RuntimeError, match="local_failure"):
            api.mcp()
    finally:
        api.close()


@pytest.mark.parametrize("oversized", [False, True])
def test_http_slot_is_held_until_stream_close_and_released_after_body_abort(
    manifest, ledger, oversized
):
    config = manifest.model_dump(mode="json")
    config["limits"]["http_workers"] = 1
    if oversized:
        config["limits"]["max_response_bytes"] = 2
    budget = Budget(Manifest.model_validate(config), ledger)
    semaphore = threading.BoundedSemaphore(1)
    second_attempt = threading.Event()
    acquisitions, immediately_available = [], []

    class ObservedSemaphore:
        def acquire(self):
            acquisitions.append(True)
            if len(acquisitions) == 2:
                available = semaphore.acquire(blocking=False)
                immediately_available.append(available)
                second_attempt.set()
                if available:
                    return True
            return semaphore.acquire()

        def release(self):
            semaphore.release()

    budget.semaphore = ObservedSemaphore()
    transport = MeasuredTransport(
        httpx.MockTransport(lambda _: httpx.Response(200, content=b"body")), budget
    )
    with httpx.Client(transport=transport) as client, ThreadPoolExecutor(max_workers=1) as pool:
        first = client.send(client.build_request("GET", "http://testserver/first"), stream=True)
        future = pool.submit(client.get, "http://testserver/second")
        try:
            assert second_attempt.wait(1)
            assert immediately_available == [False]
        finally:
            first.close()
        if oversized:
            with pytest.raises(AbortRun, match="individual_response_byte_budget"):
                future.result(timeout=1)
        else:
            assert future.result(timeout=1).content == b"body"
        assert semaphore.acquire(blocking=False)
        semaphore.release()


@pytest.mark.parametrize("profile", ["all", "mixed", "parallel-ramp"])
def test_plan_is_local_and_preserves_env_secrets(tmp_path, profile):
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "deploy/production/test-deployment.py"),
            "plan",
            "--manifest",
            str(ROOT / "deploy/production/deployment-tests/write-enabled.yaml"),
            "--profile",
            profile,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    value = json.loads(result.stdout)
    assert value["network_requests"] == 0 and value["project_id_is_isolation"] is False
    assert "offline-test-only" not in result.stdout
    expected = (
        {"parallel-ramp", "parallel-burst", "parallel-soak", "mixed"}
        if profile == "all"
        else {profile}
    )
    assert expected <= set(value["scenarios"])


@pytest.mark.parametrize(
    "url", ["file:///tmp/test", "https://user:pass@host", "https://host?token=x"]
)
def test_manifest_rejects_secret_or_non_http_urls(manifest, url):
    value = manifest.model_dump(mode="json")
    value["target"]["api_url"] = url
    with pytest.raises(ValueError):
        Manifest.model_validate(value)


def test_selected_profile_requires_explicit_effects(manifest):
    value = manifest.model_dump(mode="json")
    value["scenarios"] = ["gkb"]
    value = Manifest.model_validate(value)
    with pytest.raises(ValueError, match="no scenarios"):
        value.selected("read-only")
    with pytest.raises(ValueError, match="effects"):
        value.selected("acceptance")


def test_private_ledger_lock_and_receipt_survive_restart(tmp_path):
    root = tmp_path / "run"
    first = Ledger(root, create=True)
    assert root.stat().st_mode & 0o777 == 0o700
    first.intent("write", "publication", {"markdown": "frozen"}, maximum=1)
    first.receipt("write", {"artifact_id": "a", "assignment_token": "private"}, resource_id="a")
    with pytest.raises(ValueError, match="another process"):
        Ledger(root)
    first.close()
    second = Ledger(root)
    try:
        assert second.operation("write")["response"] == {"artifact_id": "a"}
        assert second.resources()[0]["id"] == "a"
        assert (root / "ledger.sqlite3").stat().st_mode & 0o777 == 0o600
        with pytest.raises(CheckFailed, match="request_changed"):
            second.intent("write", "publication", {"markdown": "changed"}, maximum=1)
        with pytest.raises(AbortRun, match="workload_budget"):
            second.intent("second", "publication", {}, maximum=1)
    finally:
        second.close()


def test_ledger_refuses_symlink_and_broad_permissions(tmp_path):
    real = tmp_path / "real"
    real.mkdir(mode=0o700)
    (tmp_path / "linked").symlink_to(real)
    with pytest.raises(ValueError):
        Ledger(tmp_path / "linked")
    real.chmod(0o755)
    with pytest.raises(ValueError):
        Ledger(real)


def test_rate_limit_and_duration_budget_with_fake_clock(manifest, ledger):
    clock = [0.0]
    slept = []

    def sleep(seconds):
        slept.append(seconds)
        clock[0] += seconds

    budget = Budget(manifest, ledger, clock=lambda: clock[0], sleep=sleep)
    for _ in range(3):
        with budget.admission():
            pass
    assert slept == [0.01, 0.01]
    clock[0] = manifest.limits.duration_seconds + 1
    with pytest.raises(AbortRun):
        with budget.admission():
            pass
    budget.draining = True
    with budget.admission():
        pass
    budget.draining = False


def test_cleanup_allowance_does_not_reenable_other_workers(manifest, ledger):
    budget = Budget(manifest, ledger)
    budget.stopped.set()

    def worker():
        with pytest.raises(AbortRun):
            with budget.admission():
                pass
        return True

    with budget.cleanup():
        with budget.admission():
            pass
        with ThreadPoolExecutor(max_workers=1) as pool:
            assert pool.submit(worker).result()
    assert not budget.draining


def test_concurrent_launch_reservations_respect_instance_ceiling(manifest, ledger):
    config = manifest.model_dump(mode="json")
    config["limits"]["max_instances"] = 2
    api = API(Manifest.model_validate(config), ledger, "offline")

    def attempt(index):
        try:

            def submit(_):
                time.sleep(0.02)
                return {"instance": {"id": str(index)}}

            return api.submit(
                str(index),
                "agent",
                {"ordinal": index},
                submit,
                resource=lambda v: v["instance"]["id"],
            )
        except AbortRun:
            return None

    try:
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(attempt, range(8)))
        assert sum(value is not None for value in results) == 2
        assert len(ledger.resources(active_only=True)) == 2
        assert not ledger.unresolved()
    finally:
        api.close()


def test_unknown_create_is_visible_after_shutdown(manifest, ledger):
    ledger.intent("unknown", "embedding", {}, maximum=1)
    ledger.uncertain("unknown")
    runner = Runner(manifest, ledger)
    try:
        ledger.save("status", "passed")
        runner.drain()
        value = report(ledger, manifest)
        assert value["status"] == "incomplete"
        assert value["unresolved_operations"][0]["key"] == "unknown"
    finally:
        runner.close()


def test_disconnect_and_event_cursor_reconnect(manifest, ledger):
    def handler(request):
        after = request.headers.get("Last-Event-ID", "0")
        rows = [(1, "first"), (2, "second")]
        payload = "".join(
            f'id: {seq}\ndata: {{"event":"{name}"}}\n\n' for seq, name in rows if seq > int(after)
        )
        return httpx.Response(
            200, content=payload.encode(), headers={"Content-Type": "text/event-stream"}
        )

    api = API(manifest, ledger, "offline", inner_factory=lambda: httpx.MockTransport(handler))
    try:
        first = api.stream_events("owned", disconnect_after=1)
        resumed = api.stream_events("owned", after=first[-1]["id"])
        assert [r["id"] for r in first + resumed] == ["1", "2"]
    finally:
        api.close()


def test_streaming_response_budget_and_error_measurements(manifest, ledger):
    value = manifest.model_dump(mode="json")
    value["limits"]["max_response_bytes"] = 4
    budget = Budget(Manifest.model_validate(value), ledger)
    transport = MeasuredTransport(
        httpx.MockTransport(lambda _: httpx.Response(200, content=b"too large")), budget
    )
    with httpx.Client(transport=transport) as client:
        with pytest.raises(AbortRun, match="individual_response"):
            client.get("http://testserver/v1/runs/private-run")
    request = ledger.events("request")[0]
    assert request["operation"] == "GET /v1/runs/{id}"
    assert request["bytes"] == 9


def test_expected_errors_do_not_trigger_operational_abort(manifest, ledger):
    budget = Budget(manifest, ledger)
    for _ in range(20):
        budget.measured("negative-test", budget.clock(), 503, 0, expected=True)
    assert not budget.stopped.is_set()
    budget.measured("work", budget.clock(), 503, 0)
    budget.measured("work", budget.clock(), 503, 0)
    assert budget.stopped.is_set()


def test_unsafe_timeout_is_not_blindly_retried(manifest, ledger):
    api = API(manifest, ledger, "offline")
    calls = []

    def submit(key):
        calls.append(key)
        raise ServicesTimeoutError("untrusted private provider text", retryable=True)

    try:
        with pytest.raises(ServicesTimeoutError):
            api.submit("job", "embedding", {}, submit, idempotent=False)
        with pytest.raises(Incomplete, match="uncertain_create"):
            api.submit("job", "embedding", {}, submit, idempotent=False)
        assert calls == ["job"]
        response = api.submit(
            "job",
            "embedding",
            {},
            submit,
            idempotent=False,
            reconcile=lambda _: {"id": "durable-job"},
            resource=lambda v: v["id"],
        )
        assert response["id"] == "durable-job" and calls == ["job"]
    finally:
        api.close()


def test_idempotent_retry_retains_request_identity(manifest, ledger):
    api = API(manifest, ledger, "offline")
    calls = []

    def submit(key):
        calls.append(key)
        if len(calls) == 1:
            raise ServicesTimeoutError("private", retryable=True)
        return {"artifact_id": "same"}

    try:
        assert (
            api.submit("frozen-key", "publication", {"markdown": "frozen"}, submit)["artifact_id"]
            == "same"
        )
        assert calls == ["frozen-key", "frozen-key"]
        api.submit("frozen-key", "publication", {"markdown": "frozen"}, submit)
        assert len(calls) == 2
    finally:
        api.close()


@pytest.mark.parametrize(
    "pages",
    [
        [{"items": [{"id": "a"}], "next_cursor": "x"}, {"items": [{"id": "a"}]}],
        [{"items": [{"id": "a"}], "next_cursor": "x"}, {"items": [], "next_cursor": "y"}],
        [
            {"items": [{"id": "a"}], "next_cursor": "x"},
            {"items": [{"id": "b"}], "next_cursor": "x"},
        ],
    ],
)
def test_pagination_rejects_duplicates_and_cursor_loops(pages):
    iterator = iter(pages)
    with pytest.raises(CheckFailed):
        paginate(lambda _: next(iterator))


def test_record_drift_preserves_factual_metadata_prefixes():
    first = {"id": "a", "metadata": {"sensor": "s1", "embedding_status": "pending"}}
    assert record_fingerprint(first) != record_fingerprint(
        {"id": "a", "metadata": {"sensor": "s1", "embedding_status": "ready"}}
    )
    assert record_fingerprint(first) != record_fingerprint(
        {"id": "a", "metadata": {"sensor": "s2"}}
    )


def test_overlap_counts_distinct_instances_and_half_open_intervals():
    assert (
        overlap(
            [
                {
                    "instance_id": "a",
                    "started_at": "2026-10-14T00:00:00Z",
                    "completed_at": "2026-10-14T00:00:02Z",
                },
                {
                    "instance_id": "b",
                    "started_at": "2026-10-14T00:00:01Z",
                    "completed_at": "2026-10-14T00:00:03Z",
                },
                {
                    "instance_id": "a",
                    "started_at": "2026-10-14T00:00:02Z",
                    "completed_at": "2026-10-14T00:00:04Z",
                },
            ]
        )
        == 2
    )
    assert (
        overlap(
            [
                {
                    "instance_id": "a",
                    "started_at": "2026-10-14T00:00:00Z",
                    "completed_at": "2026-10-14T00:00:01Z",
                },
                {
                    "instance_id": "b",
                    "started_at": "2026-10-14T00:00:01Z",
                    "completed_at": "2026-10-14T00:00:02Z",
                },
            ]
        )
        == 1
    )


def test_offline_report_retains_incomplete_status_and_no_provider_text(manifest, ledger):
    ledger.save("status", "incomplete")
    ledger.save(
        "scenario:agent", {"name": "agent", "status": "incomplete", "code": "operation_deadline"}
    )
    ledger.event(
        "request",
        {
            "operation": "read",
            "duration_ms": 10,
            "status": 200,
            "bytes": 4,
            "expected_error": False,
        },
    )
    ledger.event("progress", {"error": "private provider response", "stage": "agent"})
    result = report(ledger, manifest)
    assert (
        result["status"] == "incomplete" and result["performance_status"] == "profiled_without_slos"
    )
    assert "private provider response" not in (ledger.root / "progress.jsonl").read_text()
    assert "incomplete" in (ledger.root / "report.md").read_text()


def test_real_api_contract_read_profile(service_clients, manifest, tmp_path):  # noqa: F811
    from geonemo.client import CatalogIngestRequest, CatalogRecordDraft, GeoNeMoClient

    http, _, _ = service_clients
    sdk = GeoNeMoClient("http://testserver", token="offline-test-only", client=http)
    sdk.catalog.ingest(
        CatalogIngestRequest(
            collection="imagery",
            records=(
                CatalogRecordDraft(id="a", metadata={"sensor": "s1"}),
                CatalogRecordDraft(id="b", metadata={"sensor": "s2"}),
            ),
        ),
        idempotency_key="offline-runner-fixture",
    )
    discovered = sdk.discover_console()
    config = manifest.model_dump(mode="json")
    config["target"].update(
        server_identity=discovered.server_identity, environment=discovered.environment
    )
    config["required_capabilities"] = ["catalog", "gkb"]
    manifest = Manifest.model_validate(config)

    def handler(request):
        if request.url.path == "/v1/auth/me":
            return httpx.Response(200, json={"id": "offline-owner", "scopes": []})
        if request.url.path == "/v1/health/ready":
            return httpx.Response(200, json={"status": "ready", "ready": True})
        response = http.request(
            request.method, request.url, content=request.content, headers=dict(request.headers)
        )
        return httpx.Response(
            response.status_code, content=response.content, headers=response.headers
        )

    ledger = create_run(manifest, tmp_path / "contract-run")
    runner = Runner(
        manifest,
        ledger,
        api_factory=lambda config, state, project: API(
            config, state, project, inner_factory=lambda: httpx.MockTransport(handler)
        ),
    )
    try:
        ledger.save("failure_code", "previous_attempt")
        runner.run("read-only")
        result = report(ledger, manifest)
        assert result["failure_code"] is None
        assert result["status"] == "passed", result
        assert {s["name"] for s in result["scenarios"]} == {"catalog", "gkb-read"}
        assert ledger.resources() == []
    finally:
        runner.close()
        ledger.close()


def collaboration_fixture(manifest, ledger, monkeypatch):
    runner = Runner(manifest, ledger)
    suite = AgentScenarios(runner)
    batch = suite.batch("search", 1, 1)
    drafts = {}
    for producer in batch["producers"]:
        for work in producer["work"]:
            drafts[work["artifact_id"]] = ArtifactDraft(
                artifact_id=work["artifact_id"],
                project_id=suite.collaboration_project,
                kind="observation",
                title="Source proof",
                summary="Offline canonical proof",
                finding="A source-backed synthetic test record.",
                source=Source("offline producer"),
                confidence=1,
                measures={"proof_value": work["proof_value"]},
                evidence=[EvidenceRef("catalog://" + work["collection"] + "/" + work["record_id"])],
                run={"run_id": "native-agent-run"},
                extensions={
                    "deployment-test/collaboration": {
                        "run_id": runner.run_id,
                        "batch": batch["name"],
                        "role": "producer",
                        "phase": "finding",
                    }
                },
                tags=[batch["name"], "producer"],
            )
        drafts[producer["marker_id"]] = ArtifactDraft(
            artifact_id=producer["marker_id"],
            project_id=suite.collaboration_project,
            kind="observation",
            title="Completion marker",
            summary="Offline marker",
            finding="All source records committed.",
            source=Source("offline producer"),
            confidence=1,
            derived_from=[w["artifact_id"] for w in producer["work"]],
            run={"run_id": "native-agent-run"},
            extensions={
                "deployment-test/collaboration": {
                    "run_id": runner.run_id,
                    "batch": batch["name"],
                    "role": "producer",
                    "phase": "complete",
                }
            },
            tags=[batch["name"], "producer"],
        )
    sources = [w for p in batch["producers"] for w in p["work"]]
    assessment = batch["consumers"][0]["assessment_id"]
    drafts[assessment] = ArtifactDraft(
        artifact_id=assessment,
        project_id=suite.collaboration_project,
        kind="observation",
        title="Derived assessment",
        summary="Offline aggregate",
        finding="Count and sum checked.",
        source=Source("offline consumer"),
        confidence=1,
        measures={
            "source_count": len(sources),
            "proof_sum": sum(w["proof_value"] for w in sources),
        },
        derived_from=[w["artifact_id"] for w in sources],
        evidence=[
            EvidenceRef(
                "gkb://artifact/" + w["artifact_id"],
                sha256=KnowledgeArtifact.from_draft(drafts[w["artifact_id"]]).content_hash,
            )
            for w in sources
        ],
        run={"run_id": "native-agent-run"},
        extensions={
            "deployment-test/collaboration": {
                "run_id": runner.run_id,
                "batch": batch["name"],
                "role": "consumer",
                "phase": "assessment",
            }
        },
        tags=[batch["name"], "consumer"],
    )
    monkeypatch.setattr(
        runner.api.client.gkb,
        "get",
        lambda identifier: (
            KnowledgeArtifact.from_draft(drafts[identifier]) if identifier in drafts else None
        ),
    )
    monkeypatch.setattr(
        runner.api.client.gkb,
        "catalog_page",
        lambda request: {"rows": [{"artifact_id": i} for i in drafts], "next_cursor": None},
    )
    return runner, suite, batch, drafts


def test_collaboration_uses_canonical_proof_and_hides_values_from_consumer(
    manifest, ledger, monkeypatch
):
    runner, suite, batch, _ = collaboration_fixture(manifest, ledger, monkeypatch)
    try:
        prompt = suite.consumer_prompt(batch, batch["consumers"][0], events=False)
        decoded = json.loads(prompt)
        assert not {"work", "proof_value", "source_ids", "expected_sum"} & decoded.keys()
        assert all(w["artifact_id"] not in prompt for p in batch["producers"] for w in p["work"])
        assert decoded["project_id"] == suite.collaboration_project != runner.project
        assert suite.verify_collaboration(batch)["producer_records"] == 3
    finally:
        runner.close()


def test_collaboration_project_is_persisted_and_legacy_publication_scope_is_retained(
    manifest, ledger
):
    runner = Runner(manifest, ledger)
    try:
        ledger.save("collaboration-batch:search", {"name": "search"})
        legacy = AgentScenarios(runner)
        assert legacy.collaboration_project == runner.project
        ledger.save("collaboration_project", runner.project + "-collaboration")
        assert AgentScenarios(runner).collaboration_project == runner.project + "-collaboration"
    finally:
        runner.close()


@pytest.mark.parametrize(
    "tamper", ["proof", "hash", "duplicate", "missing", "batch", "uri", "phase", "placeholder"]
)
def test_collaboration_rejects_wrong_proof_hash_or_extra_outcomes(
    manifest, ledger, monkeypatch, tamper
):
    runner, suite, batch, drafts = collaboration_fixture(manifest, ledger, monkeypatch)
    assessment = batch["consumers"][0]["assessment_id"]
    try:
        if tamper == "placeholder":
            drafts[assessment] = replace(drafts[assessment], summary="Replace with an assessment")
        elif tamper == "uri":
            drafts[assessment] = replace(
                drafts[assessment],
                evidence=[
                    replace(e, uri=e.uri.replace("gkb://artifact/", "catalog://"))
                    for e in drafts[assessment].evidence
                ],
            )
        elif tamper in {"batch", "phase"}:
            drafts[assessment] = replace(
                drafts[assessment],
                extensions={
                    "deployment-test/collaboration": {
                        "run_id": runner.run_id,
                        "batch": "prior-batch" if tamper == "batch" else batch["name"],
                        "role": "consumer",
                        "phase": "finding" if tamper == "phase" else "assessment",
                    }
                },
            )
        elif tamper == "proof":
            drafts[assessment] = replace(
                drafts[assessment], measures={"source_count": 3, "proof_sum": -1}
            )
        elif tamper == "hash":
            evidence = list(drafts[assessment].evidence)
            evidence[0] = replace(evidence[0], sha256="0" * 64)
            drafts[assessment] = replace(drafts[assessment], evidence=evidence)
        elif tamper == "duplicate":
            drafts["gkb_unexpected"] = replace(drafts[assessment], artifact_id="gkb_unexpected")
        else:
            del drafts[batch["producers"][0]["work"][0]["artifact_id"]]
        with pytest.raises(CheckFailed):
            suite.verify_collaboration(batch)
    finally:
        runner.close()


def test_duration_budget_is_cumulative_across_resume(manifest, ledger):
    ledger.save("elapsed_seconds", manifest.limits.duration_seconds - 1)
    clock = [100.0]
    budget = Budget(manifest, ledger, clock=lambda: clock[0], sleep=lambda _: None)
    clock[0] += 2
    with pytest.raises(AbortRun):
        with budget.admission():
            pass
    budget.checkpoint()
    assert ledger.meta("elapsed_seconds") > manifest.limits.duration_seconds


def test_nested_mcp_abort_preserves_safe_code_and_incomplete_status():
    failure = ExceptionGroup(
        "private transport data",
        [ExceptionGroup("private host", [AbortRun("response_byte_budget")])],
    )
    assert is_incomplete(failure)
    assert public_error(failure) == "response_byte_budget"


def test_mcp_physical_requests_and_bytes_are_budgeted(manifest, ledger):
    import httpx2

    from deployment_test.mcp_transport import Transport

    async def exercise():
        transport = Transport(
            Budget(manifest, ledger),
            inner=httpx2.MockTransport(lambda request: httpx2.Response(200, content=b"response")),
        )
        async with httpx2.AsyncClient(transport=transport) as client:
            await client.post("http://testserver/mcp", json={"method": "initialize"})
            await client.post("http://testserver/mcp", json={"method": "tools/list"})

    asyncio.run(exercise())
    assert ledger.meta("request_count") == 2
    assert ledger.meta("response_bytes") == 16
    assert len(ledger.events("request")) == 2


def test_mcp_cancelled_waiter_does_not_leak_a_stream_slot(manifest, ledger):
    import httpx2

    from deployment_test.mcp_transport import Transport

    config = manifest.model_dump(mode="json")
    config["limits"]["http_workers"] = 1
    budget = Budget(Manifest.model_validate(config), ledger)

    async def exercise():
        transport = Transport(
            budget,
            inner=httpx2.MockTransport(lambda request: httpx2.Response(200, content=b"body")),
        )
        async with httpx2.AsyncClient(transport=transport) as client:
            first = await client.send(
                client.build_request("POST", "http://testserver/mcp"), stream=True
            )
            second = asyncio.create_task(client.post("http://testserver/mcp"))
            try:
                await asyncio.sleep(0.02)
                assert not second.done()
                second.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await second
            finally:
                await first.aclose()
            response = await asyncio.wait_for(client.post("http://testserver/mcp"), timeout=1)
            assert response.content == b"body"

    asyncio.run(exercise())
    assert ledger.meta("request_count") == 2
    assert budget.semaphore.acquire(blocking=False)
    budget.semaphore.release()


def test_mcp_stream_byte_ceiling_cannot_be_bypassed(manifest, ledger):
    import httpx2

    from deployment_test.mcp_transport import Transport

    config = manifest.model_dump(mode="json")
    config["limits"]["max_response_bytes"] = 4

    async def exercise():
        transport = Transport(
            Budget(Manifest.model_validate(config), ledger),
            inner=httpx2.MockTransport(lambda request: httpx2.Response(200, content=b"oversized")),
        )
        async with httpx2.AsyncClient(transport=transport) as client:
            await client.post("http://testserver/mcp")

    with pytest.raises(AbortRun, match="mcp_response_byte_budget"):
        asyncio.run(exercise())


def test_report_lists_required_scenarios_not_reached(manifest, ledger):
    ledger.save("planned_scenarios", ["catalog", "media", "gkb"])
    ledger.save(
        "scenario:catalog", {"name": "catalog", "status": "failed", "code": "fixture_changed"}
    )
    value = report(ledger, manifest)
    assert {s["name"]: s["status"] for s in value["scenarios"]} == {
        "catalog": "failed",
        "media": "not_run",
        "gkb": "not_run",
    }


def test_resume_does_not_turn_failed_overlap_into_a_pass(manifest, ledger):
    runner = Runner(manifest, ledger)
    try:
        ledger.save("parallel-stage:cached", {"target": 2, "observed_peak": 1})
        with pytest.raises(CheckFailed, match="parallel_execution_not_demonstrated"):
            AgentScenarios(runner).parallel_stage("cached", 2, "shared", 1)
    finally:
        runner.close()


def test_manifest_hash_is_stable_across_python_processes():
    args = [
        sys.executable,
        str(ROOT / "deploy/production/test-deployment.py"),
        "plan",
        "--manifest",
        str(ROOT / "deploy/production/deployment-tests/write-enabled.yaml"),
        "--profile",
        "all",
    ]
    hashes = [
        json.loads(
            subprocess.run(
                args,
                env={**os.environ, "PYTHONHASHSEED": seed},
                capture_output=True,
                text=True,
                check=True,
            ).stdout
        )["manifest_digest"]
        for seed in ("1", "2")
    ]
    assert hashes[0] == hashes[1]


def test_resume_keeps_custom_credential_references(manifest, tmp_path):
    config = manifest.model_dump(mode="json")
    config["target"].update(token_env="TEST_API_TOKEN", mcp_token_env="TEST_MCP_TOKEN")
    value = Manifest.model_validate(config)
    state = create_run(value, tmp_path / "custom-login")
    runner = Runner(value, state)
    runner.close()
    state.close()
    recovered, state = restore_run(tmp_path / "custom-login")
    try:
        assert recovered.target.token_env == "TEST_API_TOKEN"
        assert recovered.target.mcp_token_env == "TEST_MCP_TOKEN"
        assert recovered.digest() == value.digest()
    finally:
        state.close()


def test_map_request_has_a_bounded_valid_viewport():
    from geonemo.client.gkb import GkbMapRequest

    request = GkbMapRequest(project_id="test", limit=5, viewport_boxes=((-180, -90, 180, 90),))
    assert request.limit == 5 and len(request.viewport_boxes) == 1


@pytest.mark.parametrize("identifier", ["saved-default", "operator-text-setup", ""])
def test_embedding_jobs_require_persisted_setup_uuid(manifest, identifier):
    from pydantic import ValidationError

    config = manifest.model_dump(mode="json")
    config["setups"] = {"text": {"id": identifier, "dimension": 2048}}
    with pytest.raises(ValidationError):
        Manifest.model_validate(config)


def test_computation_requires_successful_model_evidence(manifest, ledger, monkeypatch):
    config = manifest.model_dump(mode="json")
    config["workload"]["variant"] = "computation"
    runner = Runner(Manifest.model_validate(config), ledger)
    suite = AgentScenarios(runner)
    monkeypatch.setattr(
        runner.api,
        "json",
        lambda *args: {
            "items": [{"kind": "tool", "status": "succeeded", "tool": "catalog_record"}]
        },
    )
    try:
        with pytest.raises(CheckFailed, match="fresh_agent_inference_not_observed"):
            suite.verify_computation({"run_id": "observed-run"})
        ledger.save("model-calls:observed-run", {"model_calls": 1})
        suite.verify_computation({"run_id": "observed-run"})
    finally:
        runner.close()


def test_collaboration_templates_follow_canonical_contract(manifest, ledger):
    from geonemo.client.artifacts import draft_from_dict
    from geonemo.reference.orchestration.agent_service.client.agent_execution import TaskCommit

    def agent_draft(value):
        return draft_from_dict(
            {
                **value,
                "project_id": "offline-agent-scope",
                "source": {"name": "geonemo-agents"},
                "run": {"run_id": "native-run"},
            }
        ).to_artifact()

    runner = Runner(manifest, ledger)
    suite = AgentScenarios(runner)
    try:
        batch = suite.batch("search", 1, 1)
        producer = json.loads(suite.producer_prompt(batch, batch["producers"][0]))
        commit = TaskCommit(
            **producer["agent_task_commit_result"], assignment_token="offline-" * 5, lease_epoch=1
        )
        assert commit.receipts == []
        assert len(commit.checkpoint["publication_receipts"]) == 4
        for work, markdown in zip(
            batch["producers"][0]["work"], producer["artifact_drafts"], strict=True
        ):
            artifact = agent_draft(markdown)
            assert artifact.artifact_id == work["artifact_id"]
            assert artifact.metadata["measures"]["proof_value"] == work["proof_value"]
        marker = agent_draft(producer["marker_draft"])
        marker_query = suite.marker_query(batch)
        assert marker_query in marker.metadata["tags"]
        assert all(marker_query not in d["tags"] for d in producer["artifact_drafts"])
        assert marker_query != suite.marker_query({**batch, "name": "another-batch"})
        assert set(marker.metadata["derived_from"]) == {
            w["artifact_id"] for w in batch["producers"][0]["work"]
        }
        consumer = json.loads(suite.consumer_prompt(batch, batch["consumers"][0], events=True))
        assert consumer["marker_query"] == marker_query
        assert "text EXACTLY marker_query" in consumer["task"]
        wait = TaskCommit(
            **consumer["agent_task_wait_result"], assignment_token="offline-" * 5, lease_epoch=1
        )
        assert wait.outcome == "wait" and wait.dependencies[0].event == "knowledge"
        template = agent_draft(consumer["assessment_draft"])
        assert template.metadata["kind"] == "inference"
        assert template.metadata["measures"] == {"source_count": 0, "proof_sum": 0}
        assert not template.metadata.get("derived_from")
    finally:
        runner.close()


def test_producer_tasks_bound_work_before_completion_marker(manifest, ledger):
    runner = Runner(manifest, ledger)
    suite = AgentScenarios(runner)
    try:
        batch = suite.batch("search", 1, 1)
        producer = batch["producers"][0]
        source = json.loads(
            suite.producer_prompt(batch, producer, work=[producer["work"][0]], marker=False)
        )
        assert len(source["artifact_drafts"]) == 1
        assert "marker_draft" not in source
        assert source["agent_task_commit_result"]["receipts"] == []
        assert (
            source["agent_task_commit_result"]["checkpoint"]["publication_receipts"][0][
                "artifact_id"
            ]
            == producer["work"][0]["artifact_id"]
        )
        marker = json.loads(suite.producer_prompt(batch, producer, work=[], marker=True))
        assert marker["artifact_drafts"] == []
        assert set(marker["marker_draft"]["derived_from"]) == {
            w["artifact_id"] for w in producer["work"]
        }
        assert marker["agent_task_commit_result"]["receipts"] == []
        assert (
            marker["agent_task_commit_result"]["checkpoint"]["publication_receipts"][0][
                "artifact_id"
            ]
            == producer["marker_id"]
        )
    finally:
        runner.close()


@pytest.mark.parametrize("nested", [False, True])
def test_worker_opaque_checkpoint_verifies_scope_and_facts(manifest, ledger, nested):
    runner = Runner(manifest, ledger)
    suite = AgentScenarios(runner)
    fixture = manifest.fixtures[0]
    record = fixture.records[0].model_copy(update={"expected_metadata": {"sensor": "sar"}})
    value = {
        "work_id": "owned-work",
        "collection": fixture.collection,
        "record_id": record.id,
        "facts": {"sensor": "sar"},
    }
    checkpoint = {"result": value} if nested else value
    try:
        suite.verify_worker({"checkpoint": checkpoint}, "owned-work", fixture, record)
        value["record_id"] = "foreign-source"
        with pytest.raises(CheckFailed, match="worker_committed_result"):
            suite.verify_worker({"checkpoint": checkpoint}, "owned-work", fixture, record)
    finally:
        runner.close()


def test_publication_checkpoint_receipts_require_canonical_hash(manifest, ledger, monkeypatch):
    runner, suite, batch, drafts = collaboration_fixture(manifest, ledger, monkeypatch)
    identifier = batch["producers"][0]["work"][0]["artifact_id"]
    task = {
        "id": "owned-task",
        "instance_id": "owned-instance",
        "run_id": "native-run",
        "checkpoint": {
            "publication_receipts": [
                {
                    "artifact_id": identifier,
                    "content_hash": drafts[identifier].to_artifact().content_hash,
                }
            ]
        },
    }
    try:
        suite.verify_publication_receipts(task, [identifier])
        assert ledger.events("publication_receipts")[0]["task_id"] == "owned-task"
        task["checkpoint"]["publication_receipts"][0]["content_hash"] = "0" * 64
        with pytest.raises(CheckFailed, match="publication_checkpoint_receipt_hash"):
            suite.verify_publication_receipts(task, [identifier])
    finally:
        runner.close()


def test_soak_duration_starts_after_provisioning(manifest, ledger, monkeypatch):
    from types import SimpleNamespace

    config = manifest.model_dump(mode="json")
    config["workload"].update(soak_agents=2, soak_seconds=5, task_interval_seconds=10)
    runner = Runner(Manifest.model_validate(config), ledger)
    suite = AgentScenarios(runner)
    clock = [0.0]
    counter = iter(range(2))

    def advance(seconds):
        clock[0] += seconds

    def launch(*args, **kwargs):
        advance(50)
        return "instance-" + str(next(counter))

    monkeypatch.setattr("deployment_test.agents.time.monotonic", lambda: clock[0])
    monkeypatch.setattr(suite, "launch", launch)
    monkeypatch.setattr(suite, "ready", lambda _: None)
    monkeypatch.setattr(suite, "submit_task", lambda identifier, *_: {"run_id": identifier})
    monkeypatch.setattr(suite, "wait_task", lambda _, task: (advance(1), task)[1])
    monkeypatch.setattr(suite, "verify_worker", lambda *args: None)
    monkeypatch.setattr(suite, "stop_instances", lambda _: None)
    monkeypatch.setattr(
        runner.api,
        "json",
        lambda *args: {
            "started_at": "2026-10-15T00:00:00Z",
            "completed_at": "2026-10-15T00:00:01Z",
        },
    )
    runner.api.budget.stopped = SimpleNamespace(wait=advance)
    try:
        result = suite.soak()
        assert result["startup_seconds"] == 100
        assert result["elapsed_seconds"] == 5 and result["waves"] == 1
        assert result["observed_peak"] == 2
    finally:
        runner.close()


def test_worker_mission_does_not_compete_with_assigned_work_identity(manifest, ledger):
    from geonemo.reference.orchestration.agent_service.client.agent_execution import TaskCommit

    runner = Runner(manifest, ledger)
    suite = AgentScenarios(runner)
    try:
        mission = json.loads(suite.worker_mission())
        assert set(mission) == {"mission"}
        request = json.loads(
            suite.worker_prompt(
                "wave-two-work", manifest.fixtures[0], manifest.fixtures[0].records[0]
            )
        )
        arguments = request["agent_task_commit_arguments"]
        arguments.update(assignment_token="offline-private-" * 3, lease_epoch=1)
        commit = TaskCommit(
            **arguments["result"], **{k: arguments[k] for k in ("assignment_token", "lease_epoch")}
        )
        assert commit.checkpoint["result"]["work_id"] == "wave-two-work"
        assert "assignment_token" not in commit.checkpoint
        assert "instance_checkpoint" not in arguments["result"]
    finally:
        runner.close()


def test_worker_empty_checkpoint_never_passes_result_validation(manifest, ledger):
    runner = Runner(manifest, ledger)
    try:
        with pytest.raises(CheckFailed, match="worker_committed_result"):
            AgentScenarios(runner).verify_worker(
                {"status": "complete", "checkpoint": {}},
                "expected-work",
                manifest.fixtures[0],
                manifest.fixtures[0].records[0],
            )
    finally:
        runner.close()


@pytest.mark.parametrize(
    "state,outcome,expected",
    [
        ("complete", "complete", True),
        ("waiting", "wait", True),
        ("running", None, False),
        ("needs_attention", "complete", False),
    ],
)
def test_optional_final_message_requires_a_durable_commit(state, outcome, expected):
    from deployment_test.agents import committed_without_final_message

    run = {
        "status": "failed",
        "error": "NeMoPlatformInvocationError: NeMo Platform returned no assistant message",
    }
    task = {"status": state, "outcome": outcome}
    assert committed_without_final_message(run, task) is expected
    run["error"] = "NeMoPlatformInvocationError: Deep Agents reached its graph recursion limit."
    assert not committed_without_final_message(run, task)


@pytest.mark.parametrize("markers_present", [None, True, False])
def test_event_completion_distinguishes_stale_inputs_from_recovery(
    manifest, ledger, monkeypatch, markers_present
):
    runner = Runner(manifest, ledger)
    suite = AgentScenarios(runner)
    monkeypatch.setattr(
        suite,
        "tasks",
        lambda _: [
            {"id": "owned-task", "status": "complete", "outcome": "complete", "dependencies": []}
        ],
    )
    monkeypatch.setattr(
        runner.api.client.gkb, "get", lambda _: object() if markers_present else None
    )
    try:
        error = CheckFailed if markers_present is False else Incomplete
        code = (
            "consumer_completed_before_inputs"
            if markers_present is False
            else "event_wait_inputs_already_present_use_fresh_run"
        )
        with pytest.raises(error, match=code):
            suite.wait_task(
                "owned-instance",
                {"id": "owned-task"},
                waiting=True,
                required_marker_ids=["current-marker"] if markers_present is not None else None,
            )
        assert runner.api.budget.count == 0
    finally:
        runner.close()


def test_computation_waits_for_model_telemetry_lag(manifest, ledger, monkeypatch):
    config = manifest.model_dump(mode="json")
    config["workload"]["variant"] = "computation"
    runner = Runner(Manifest.model_validate(config), ledger)
    suite = AgentScenarios(runner)
    pages = iter([{"items": []}, {"items": [{"kind": "model", "status": "succeeded"}]}])
    monkeypatch.setattr(runner.api, "json", lambda *args: next(pages))
    try:
        assert len(suite.model_activity("owned-run")["items"]) == 1
    finally:
        runner.close()


@pytest.mark.parametrize("tool_status", ["succeeded", "failed", "different_tool"])
def test_computation_requires_successful_catalog_access_not_just_inference(
    manifest, ledger, monkeypatch, tool_status
):
    config = manifest.model_dump(mode="json")
    config["workload"]["variant"] = "computation"
    config["limits"]["telemetry_timeout"] = 0.02
    runner = Runner(Manifest.model_validate(config), ledger)
    suite = AgentScenarios(runner)
    ledger.save("model-calls:owned-run", {"model_calls": 2})
    activity = {
        "items": [
            {"kind": "model", "status": "succeeded"},
            {
                "kind": "tool",
                "status": "failed" if tool_status == "failed" else "succeeded",
                "tool": "gkb_read" if tool_status == "different_tool" else "catalog_record",
            },
        ]
    }
    monkeypatch.setattr(runner.api, "json", lambda *args: activity)
    try:
        if tool_status == "succeeded":
            suite.verify_computation({"run_id": "owned-run"})
            assert (
                report(ledger, runner.manifest)["catalog_read_evidence"][0]["successful_reads"] == 1
            )
        else:
            with pytest.raises(Incomplete, match="worker_catalog_read_not_observed"):
                suite.verify_computation({"run_id": "owned-run"})
            assert not ledger.events("catalog_reads")
    finally:
        runner.close()


def test_collaboration_uses_only_admitted_fixture_subset(manifest, ledger):
    config = manifest.model_dump(mode="json")
    config["fixtures"][0]["collaboration"] = False
    config["fixtures"].append(
        {
            "collection": "short-canary",
            "expected_count": 1,
            "records": [{"id": "canary-record", "media": False}],
            "collaboration": True,
        }
    )
    runner = Runner(Manifest.model_validate(config), ledger)
    suite = AgentScenarios(runner)
    try:
        batch = suite.batch("search", 1, 1)
        assert {w["collection"] for w in batch["producers"][0]["work"]} == {"short-canary"}
    finally:
        runner.close()


def test_frozen_manifest_upgrade_adds_only_default_fixture_policy(manifest, tmp_path):
    from deployment_test.state import digest, private_file

    old = manifest.model_dump(mode="json")
    for fixture in old["fixtures"]:
        fixture.pop("collaboration")
    old["allowed_effects"] = sorted(old["allowed_effects"])
    old["optional_scenarios"] = sorted(old["optional_scenarios"])
    root = tmp_path / "old-format"
    ledger = Ledger(root, create=True)
    ledger.save("manifest", old)
    ledger.save("manifest_digest", digest(old))
    private_file(root / "manifest.json", json.dumps(old))
    ledger.close()
    restored, ledger = restore_run(root)
    try:
        assert all(f.collaboration for f in restored.fixtures)
        assert ledger.meta("manifest_digest") == restored.digest()
    finally:
        ledger.close()


@pytest.mark.parametrize("role", ["worker", "producer", "consumer"])
def test_stress_roles_receive_only_task_capabilities(manifest, ledger, monkeypatch, role):
    config = manifest.model_dump(mode="json")
    config["allowed_effects"] = ["agent_run", "gkb_publish", "detection"]
    config["agents"] = {
        role: {
            "agent_id": "a",
            "release_id": "r",
            "connection_id": "c",
            "model_id": "m",
            "definition_digest": "sha256:" + "0" * 64,
        }
    }
    runner = Runner(Manifest.model_validate(config), ledger)
    suite = AgentScenarios(runner)
    definition = {
        "description": "test",
        "system_instructions": "Observe vessels continually.",
        "task_instructions": "Keep scanning after each result.",
        "model_id": "m",
        "temperature": 0.1,
        "skills": [
            "./workspace/skills/geonemo-agent-execution",
            "./workspace/skills/geonemo-gkb-research",
            "./workspace/skills/geonemo-gkb-publish",
            "./workspace/skills/geonemo-imagery-discovery",
            "./workspace/skills/geonemo-sentinel-1-vessel-detection",
            "./workspace/skills/geonemo-sentinel-2-vessel-detection",
            "./workspace/skills/geonemo-ship-knowledge",
        ],
        "allowed_tools": [
            "agent_task_get",
            "agent_task_commit",
            "catalog_record",
            "catalog_scan",
            "gkb_publish",
            "gkb_read",
            "gkb_search",
            "sentinel_2_vessel_detection_start",
        ],
        "timeout_seconds": 30,
        "max_turns": 32,
        "lifecycle": {},
        "interaction_modes": [],
    }
    ledger.save("definitions", {role: definition})
    bodies = []

    def submit(key, kind, body, *args, **kwargs):
        bodies.append(body)
        return {
            "instance": {
                "id": "owned-instance",
                "project_id": body["project_id"],
                "release_id": "r",
            }
        }

    monkeypatch.setattr(runner.api, "submit", submit)
    try:
        suite.launch(role, "bounded-role", suite.worker_mission(), read_only=role == "worker")
        assert bodies[0]["publication_requested"] == (role != "worker")
        expected_project = runner.project if role == "worker" else suite.collaboration_project
        assert bodies[0]["project_id"] == expected_project
        assert suite.collaboration_project != runner.project
        specialization = bodies[0]["specialization"]
        assert "Observe vessels" not in specialization["system_instructions"]
        assert "finish immediately" in specialization["system_instructions"]
        assert "before any other tool" in specialization["system_instructions"]
        assert specialization["task_instructions"] == ""
        assert specialization["skills"] == definition["skills"][:4]
        assert specialization["expected_definition_digest"] == "sha256:" + "0" * 64
        expected = {
            "worker": {"catalog_record"},
            "producer": {"catalog_record", "gkb_publish", "gkb_read"},
            "consumer": {"gkb_search", "gkb_publish", "gkb_read"},
        }
        assert set(specialization["allowed_tools"]) == expected[role] | {
            "agent_task_get",
            "agent_task_commit",
        }
    finally:
        runner.close()


@pytest.mark.parametrize("overlaps", [True, False])
def test_mixed_work_waits_for_producers_and_requires_native_overlap(
    manifest, ledger, monkeypatch, overlaps
):
    from concurrent.futures import Future
    from types import SimpleNamespace

    config = manifest.model_dump(mode="json")
    config.update(
        scenarios=["embeddings", "vessels"],
        allowed_effects=["agent_run", "gkb_publish", "embedding", "detection"],
    )
    config["fixtures"][0]["records"][0]["media"] = True
    config["fixtures"][0]["collection_jobs"] = True
    config["setups"] = {"text": {"id": "00000000-0000-0000-0000-000000000001", "dimension": 2}}
    config["workload"]["variant"] = "computation"
    runner = Runner(Manifest.model_validate(config), ledger)
    suite = AgentScenarios(runner)
    runner.pool.shutdown(wait=True)
    ready, calls = [], []

    def immediate(function, *args, **kwargs):
        result = Future()
        try:
            result.set_result(function(*args, **kwargs))
        except Exception as exc:
            result.set_exception(exc)
        return result

    runner.pool = SimpleNamespace(submit=immediate, shutdown=lambda **kwargs: None)
    monkeypatch.setattr(runner.api, "read", lambda function: {})

    def embedding(*args, **kwargs):
        assert ready and kwargs["reembed"]
        calls.append("embedding")
        return {"id": "embedding"}

    def detection(**kwargs):
        assert ready and kwargs["namespace"] == "mixed-vessel"
        calls.append("detection")
        return {
            "runs": [
                {
                    "run_id": "detector",
                    "started_at": "2026-10-15T00:00:00Z",
                    "completed_at": "2026-10-15T00:00:02Z",
                }
            ]
        }

    monkeypatch.setattr(
        "deployment_test.scenarios.ServiceScenarios",
        lambda _: SimpleNamespace(
            embedding_job=embedding, finish_job=lambda job, setup: job, vessels=detection
        ),
    )

    def collaboration(name, producers, consumers, *, on_producers_ready):
        assert name == "mixed" and producers == consumers == 4 and not calls
        ready.append(True)
        on_producers_ready()
        ledger.save("agent-label:producer", "mixed-producer-0")
        ledger.event(
            "agent_run",
            {
                "instance_id": "producer",
                "started_at": "2026-10-15T00:00:01Z" if overlaps else "2026-10-15T00:00:03Z",
                "completed_at": "2026-10-15T00:00:04Z",
            },
        )
        return {"instance_ids": ["producer"]}

    monkeypatch.setattr(suite, "collaboration", collaboration)
    try:
        if overlaps:
            result = suite.mixed()
            assert result["embedding_jobs"] == result["detection_batches"] == 1
            assert result["detection_overlap"][0]["overlapped_producer_execution"]
        else:
            with pytest.raises(Incomplete, match="mixed_service_execution_overlap_not_observed"):
                suite.mixed()
    finally:
        runner.close()


def test_failed_task_identity_is_reported_without_private_reason(manifest, ledger, monkeypatch):
    runner = Runner(manifest, ledger)
    suite = AgentScenarios(runner)
    task = {
        "id": "failed-task",
        "run_id": "failed-run",
        "status": "needs_attention",
        "outcome": "needs_attention",
        "dependencies": [],
        "reason": "HTTP 403 Authorization: private-value-that-must-not-be-exported",
    }
    monkeypatch.setattr(suite, "tasks", lambda _: [task])
    try:
        with pytest.raises(CheckFailed, match="agent_task_failed"):
            suite.wait_task("owned-instance", task)
        result = report(ledger, manifest)
        assert result["agent_task_failures"][0]["task_id"] == "failed-task"
        assert result["agent_task_failures"][0]["reported_http_403"]
        assert "private-value-that-must-not-be-exported" not in json.dumps(result)
    finally:
        runner.close()


def test_agent_collection_preserves_order_and_surfaces_later_failure_immediately(manifest, ledger):
    from concurrent.futures import Future

    runner = Runner(manifest, ledger)
    suite = AgentScenarios(runner)
    first, second = Future(), Future()
    second.set_result("second")
    first.set_result("first")

    class Pending(Future):
        def result(self, timeout=None):
            raise AssertionError("must not wait on unrelated pending work before a known failure")

    pending, failed = Pending(), Future()
    failed.set_exception(CheckFailed("known_failure"))
    try:
        assert suite.collect([first, second]) == ["first", "second"]
        with pytest.raises(CheckFailed, match="known_failure"):
            suite.collect([pending, failed])
        assert not pending.done() and runner.api.budget.stopped.is_set()
    finally:
        runner.close()


def test_stop_preflight_ignores_workload_drift_but_requires_same_owner(
    manifest, ledger, monkeypatch
):
    runner = Runner(manifest, ledger)
    ledger.save("owner", "original-owner")
    ledger.save("fixtures", {"old": "changed"})
    ledger.save("target", {"server_version": "old-version"})
    monkeypatch.setattr(
        runner.api,
        "read",
        lambda _: {
            "server_identity": manifest.target.server_identity,
            "environment": manifest.target.environment,
            "server_version": "new-version",
        },
    )
    owner = ["original-owner"]

    def auth(method, path, **kwargs):
        assert method == "GET" and path == "/v1/auth/me"
        return {"id": owner[0]}

    monkeypatch.setattr(runner.api, "json", auth)
    try:
        runner.preflight_stop()
        owner[0] = "different-owner"
        with pytest.raises(CheckFailed, match="owner_changed"):
            runner.preflight_stop()
    finally:
        runner.close()


def test_report_cannot_claim_clean_shutdown_from_stale_metadata(manifest, ledger):
    ledger.save("status", "passed")
    ledger.save("remaining_work", [])
    ledger.track_resource("agent", "owned-agent", "original-intent")
    result = report(ledger, manifest)
    assert result["status"] == "incomplete"
    assert result["remaining_work"][0]["id"] == "owned-agent"
    ledger.resource_status("agent", "owned-agent", "terminal")
    ledger.intent("unknown-create", "detection", {}, maximum=1)
    ledger.save("status", "stopped")
    ledger.save("unresolved_operations", [])
    result = report(ledger, manifest)
    assert result["status"] == "incomplete" and not result["remaining_work"]
    assert result["unresolved_operations"][0]["key"] == "unknown-create"


@pytest.mark.parametrize(
    "case",
    ["found", "absent", "active", "wrong_input", "wrong_scope", "duplicate", "operation_scope"],
)
def test_stop_reconciles_task_intents_only_after_owned_execution_is_stopped(
    manifest, ledger, monkeypatch, case
):
    runner = Runner(manifest, ledger)
    ledger.intent("interrupted-task", "task", {"message": "frozen-input"}, maximum=1)
    tools = ["agent_task_get", "catalog_record", "agent_task_commit"]
    if case == "operation_scope":
        tools.append("sentinel_2_vessel_detection_start")
    ledger.intent("launch", "agent", {"specialization": {"allowed_tools": tools}}, maximum=1)
    ledger.receipt("launch", {}, resource_id="owned-agent")
    calls = []

    def control(method, path):
        calls.append((method, path))
        return {"instance": {"status": "running" if case == "active" else "stopped"}}

    task = {
        "id": "accepted-task",
        "instance_id": "other-agent" if case == "wrong_scope" else "owned-agent",
        "activation_id": "user:interrupted-task",
        "input": "changed-input" if case == "wrong_input" else "frozen-input",
    }
    items = [] if case == "absent" else [task] * (2 if case == "duplicate" else 1)
    monkeypatch.setattr(runner.api, "json", control)
    monkeypatch.setattr(runner.api, "read", lambda _: {"items": items, "total": len(items)})
    try:
        if case == "operation_scope":
            with pytest.raises(Incomplete, match="operation_scope_unconfirmed"):
                runner.reconcile_stopped_tasks(time.monotonic() + 1)
        elif case in {"wrong_input", "wrong_scope", "duplicate"}:
            with pytest.raises(CheckFailed, match="task_reconciliation_"):
                runner.reconcile_stopped_tasks(time.monotonic() + 1)
        else:
            runner.reconcile_stopped_tasks(time.monotonic() + 1)
        expected = "complete" if case == "found" else "absent" if case == "absent" else "pending"
        assert ledger.operation("interrupted-task")["status"] == expected
        assert calls[:2] == [
            ("POST", "/v1/agent-instances/owned-agent/stop"),
            ("GET", "/v1/agent-instances/owned-agent"),
        ]
    finally:
        runner.close()


@pytest.mark.parametrize("uncertain", [True, False])
def test_stop_command_preserves_uncertain_creates(manifest, ledger, monkeypatch, uncertain):
    import importlib.util
    from contextlib import nullcontext
    from types import SimpleNamespace

    spec = importlib.util.spec_from_file_location(
        "deployment_command", ROOT / "deploy/production/test-deployment.py"
    )
    command = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(command)
    if uncertain:
        ledger.intent("unknown-create", "detection", {}, maximum=1)

    class CleanupRunner:
        def __init__(self, manifest, journal):
            self.ledger = journal
            self.api = SimpleNamespace(budget=SimpleNamespace(cleanup=nullcontext))

        def preflight_stop(self):
            pass

        def drain(self):
            self.ledger.save("remaining_work", [])
            unknown = self.ledger.unresolved()
            self.ledger.save("unresolved_operations", unknown)
            self.ledger.save("status", "incomplete" if unknown else "running")

        def close(self):
            pass

    monkeypatch.setattr(command, "restore_run", lambda _: (manifest, ledger))
    monkeypatch.setattr(command, "Runner", CleanupRunner)
    monkeypatch.setattr(command.signal, "signal", lambda *args: None)
    root = ledger.root
    assert command.main(["stop", "--run-dir", str(root)]) == (3 if uncertain else 0)
    value = json.loads((root / "results.json").read_text())
    assert value["status"] == ("incomplete" if uncertain else "stopped")


@pytest.mark.parametrize("consumer_count", [2, 4])
def test_collaboration_provisions_roles_together_and_keeps_wait_barrier(
    manifest, ledger, monkeypatch, consumer_count
):
    runner = Runner(manifest, ledger)
    suite = AgentScenarios(runner)
    created, waited, stopped, checked = [], [], [], []

    def launch(role, name, prompt, **kwargs):
        if role == "producer":
            assert len(waited) == consumer_count
        created.append((role, name))
        return name

    def ready(identifier):
        role = "consumer" if "consumer" in identifier else "producer"
        expected = consumer_count if role == "consumer" else 4
        assert sum(r == role for r, _ in created) == expected

    def submit(identifier, key, prompt):
        checkpoint = json.loads(prompt)["agent_task_commit_result"]["checkpoint"]
        for receipt in checkpoint["publication_receipts"]:
            receipt["content_hash"] = "1" * 64
        return {"id": identifier + ":" + key, "instance_id": identifier, "checkpoint": checkpoint}

    def wait(identifier, task, *, waiting=False, **kwargs):
        if waiting:
            waited.append(identifier)
        return {
            **task,
            "run_id": task["id"],
            "conversation_id": "conversation:" + task["id"],
            "dependencies": [{"kind": "event", "event": "knowledge"}] if waiting else [],
        }

    monkeypatch.setattr(suite, "launch", launch)
    monkeypatch.setattr(suite, "ready", ready)
    monkeypatch.setattr(suite, "submit_task", submit)
    monkeypatch.setattr(suite, "wait_task", wait)

    def verify_receipts(task, expected):
        ids = [receipt["artifact_id"] for receipt in task["checkpoint"]["publication_receipts"]]
        assert set(ids) == set(expected)
        checked.append(ids)

    monkeypatch.setattr(suite, "verify_publication_receipts", verify_receipts)
    monkeypatch.setattr(suite, "verify_collaboration", lambda _: {"source_ids": []})
    monkeypatch.setattr(suite, "stop_instances", lambda ids: stopped.extend(ids))
    monkeypatch.setattr(
        runner.api, "read", lambda _: {"items": [{"cause": "manual", "outcome": "complete"}]}
    )
    try:
        result = suite.collaboration("fan", 4, consumer_count)
        assert len(result["instance_ids"]) == 4 + consumer_count
        assert set(stopped) == {name for _, name in created}
        assert len(checked) == 2 * (16 + consumer_count)
    finally:
        runner.close()


def test_partial_role_provisioning_keeps_all_successful_launch_ids(manifest, ledger, monkeypatch):
    runner = Runner(manifest, ledger)
    suite = AgentScenarios(runner)
    owned = []

    def launch(role, name, prompt, **kwargs):
        if name == "bad":
            raise CheckFailed("launch_failed")
        return name

    monkeypatch.setattr(suite, "launch", launch)
    try:
        with pytest.raises(CheckFailed, match="launch_failed"):
            suite.provision("consumer", [("bad", "p"), ("good", "p")], owned)
        assert owned == ["good"] and runner.api.budget.stopped.is_set()
    finally:
        runner.close()


@pytest.mark.parametrize("owned", [True, False])
def test_operation_wait_records_exact_owned_dependencies(manifest, ledger, monkeypatch, owned):
    runner = Runner(manifest, ledger)
    suite = AgentScenarios(runner)
    dependency = "detection:" + ("instance" if owned else "foreign") + ":detector"
    waiting = {
        "id": "task",
        "status": "waiting",
        "outcome": "wait",
        "dependencies": [{"kind": "operation", "id": dependency}],
    }
    states = iter(
        [
            waiting,
            waiting,
            {**waiting, "status": "complete", "outcome": "complete", "dependencies": []},
        ]
    )
    monkeypatch.setattr(suite, "tasks", lambda _: [next(states)])
    monkeypatch.setattr(suite, "capture", lambda *_: None)
    try:
        assert suite.wait_task("instance", {"id": "task"})["outcome"] == "complete"
        assert ledger.meta("operation-wait-runs:task", []) == (["detector"] if owned else [])
        assert bool(ledger.meta("operation-wait:task")) is owned
    finally:
        runner.close()


def test_interrupted_retry_replaces_previous_scenario_failure(manifest, ledger):
    runner = Runner(manifest, ledger)
    ledger.save(
        "scenario:catalog", {"name": "catalog", "status": "incomplete", "code": "http_error_rate"}
    )

    def interrupted():
        raise KeyboardInterrupt

    try:
        with pytest.raises(KeyboardInterrupt):
            runner.scenario("catalog", interrupted)
        assert ledger.meta("scenario:catalog") == {
            "name": "catalog",
            "status": "incomplete",
            "code": "interrupted",
        }
    finally:
        runner.close()


@pytest.mark.parametrize(
    "case,code",
    [
        ("valid", None),
        ("collection", "agent_detection_result"),
        ("record", "agent_detection_result"),
        ("total", "agent_detection_result"),
        ("boolean_total", "agent_detection_result"),
        ("unobserved", "agent_operation_receipt_mismatch"),
        ("multiple_operations", "agent_operation_receipt_mismatch"),
        ("wait_missing", "agent_operation_wait_not_observed"),
        ("barrier_missing", "agent_operation_event_barrier_missing"),
        ("detector_failed", "agent_detection_outcome"),
        ("source", "agent_detection_outcome"),
    ],
)
def test_operation_resume_verifies_actual_result_and_wait_receipt(
    manifest, ledger, monkeypatch, case, code
):
    from types import SimpleNamespace

    from geonemo.reference.orchestration.agent_service.client.agent_execution import TaskCommit

    data = manifest.model_dump(mode="json")
    data["fixtures"][0]["records"][0]["sensor"] = "sentinel-2"
    runner = Runner(Manifest.model_validate(data), ledger)
    suite = AgentScenarios(runner)
    expected = {"collection": "imagery", "record_id": "a"}
    output = {"detection_run_id": "detector", **expected, "total": 35}
    if case == "collection":
        output["collection"] = "wrong"
    elif case == "record":
        output["record_id"] = "wrong"
    elif case == "total":
        output["total"] = 34
    elif case == "boolean_total":
        output["total"] = False
    ledger.save("operation-wait:task", case != "wait_missing")
    ledger.save(
        "operation-wait-runs:task",
        ["other"]
        if case == "unobserved"
        else ["detector", "other"]
        if case == "multiple_operations"
        else ["detector"],
    )
    prompts, result_reads, order = [], [], []

    def submit(identifier, name, prompt):
        prompts.append(json.loads(prompt))
        return {"id": "task"}

    def get_result(identifier, *, limit):
        result_reads.append((identifier, limit))
        return {"total": 0 if case == "boolean_total" else 35}

    def get_status(identifier):
        assert identifier == "detector"
        order.append("status")
        return {
            "status": "failed" if case == "detector_failed" else "succeeded",
            "source": expected if case != "source" else {**expected, "record_id": "wrong"},
        }

    def wake(identifier, *, idempotency_key):
        assert order == ["wait", "status"]
        assert identifier == "instance"
        assert idempotency_key == runner.key("operation-release:task")
        order.append("wake")

    def wait_task(identifier, task, *, waiting=False):
        assert identifier == "instance" and task["id"] == "task"
        if waiting:
            assert not order
            order.append("wait")
            return {
                "checkpoint": {"detection_run_id": "detector"},
                "dependencies": []
                if case == "barrier_missing"
                else [{"kind": "event", "event": "manual"}],
            }
        assert order == ["wait", "status", "wake"]
        order.append("complete")
        return {"checkpoint": {"result": output}}

    client = SimpleNamespace(
        vessel_detection=SimpleNamespace(
            get_status=get_status,
            get_result=get_result,
        ),
        agents=SimpleNamespace(wake=wake),
    )
    monkeypatch.setattr(suite, "submit_task", submit)
    monkeypatch.setattr(suite, "wait_task", wait_task)
    monkeypatch.setattr(runner.api, "read", lambda callback: callback(client))
    try:
        if code:
            with pytest.raises(CheckFailed, match=code):
                suite.operation_wait("instance")
        else:
            evidence = suite.operation_wait("instance")
            assert evidence["total"] == 35 and evidence["wait_observed"]
            assert result_reads == [("detector", 1)]
            prompt = prompts[0]
            wait = json.loads(
                json.dumps(prompt["wait_commit_result"]).replace(
                    "COPY_ACTUAL_DETECTION_RUN_ID", "detector"
                )
            )
            complete = prompt["complete_commit_result"]
            complete["checkpoint"]["result"] = dict(output)
            assignment = {"assignment_token": "x" * 32, "lease_epoch": 1}
            assert TaskCommit(**wait, **assignment).dependencies[0].id == (
                "detection:instance:detector"
            )
            assert TaskCommit(**wait, **assignment).dependencies[1].event == "manual"
            assert TaskCommit(**complete, **assignment).outcome == "complete"
        if case in {
            "unobserved",
            "multiple_operations",
            "wait_missing",
            "source",
            "barrier_missing",
            "detector_failed",
        }:
            assert not result_reads
        if case in {"unobserved", "multiple_operations", "wait_missing", "barrier_missing"}:
            assert order == ["wait"]
        elif case == "detector_failed":
            assert order == ["wait", "status"]
        else:
            assert order == ["wait", "status", "wake", "complete", "status"]
    finally:
        runner.close()

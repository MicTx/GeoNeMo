# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Preflight, scenario orchestration, monitoring and test-owned shutdown."""

from __future__ import annotations

import json
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from geonemo.client.catalog import CatalogBrowseRequest

from .config import EFFECTS, READ_ONLY, Manifest
from .state import (
    AbortRun,
    CheckFailed,
    Incomplete,
    Ledger,
    digest,
    private_file,
    private_json,
    utc,
)
from .transport import API, idempotency, is_incomplete, path_id, public_error, wire


class Unavailable(CheckFailed):
    """A missing prerequisite, skippable only if the manifest marks it optional."""


def require(condition, code):
    if not condition:
        raise CheckFailed(code)


def paginate(fetch, *, items="items", identity="id", maximum=10000):
    result, seen, cursors = [], set(), set()
    cursor = None
    while True:
        page = wire(fetch(cursor))
        entries = page[items]
        for item in entries:
            key = item[identity]
            require(key not in seen, "duplicate_page_identity")
            seen.add(key)
            result.append(item)
        require(len(result) <= maximum, "pagination_budget")
        following = page.get("next_cursor")
        if following is None:
            return result
        require(bool(entries) and following not in cursors, "pagination_no_progress")
        cursors.add(following)
        cursor = following


def record_fingerprint(record):
    # The API removes private derived fields. All remaining public fields are factual.
    return digest(record)


class Runner:
    def __init__(self, manifest: Manifest, ledger: Ledger, *, api_factory=API):
        self.manifest, self.ledger = manifest, ledger
        self.run_id = ledger.meta("run_id")
        if not self.run_id:
            self.run_id = uuid.uuid4().hex[:16]
            ledger.save("run_id", self.run_id)
            ledger.save("created_at", utc())
            ledger.save("manifest", manifest.model_dump(mode="json"))
            ledger.save("manifest_digest", manifest.digest())
        require(ledger.meta("manifest_digest") == manifest.digest(), "manifest_changed")
        self.project = manifest.project_prefix + "-" + self.run_id
        self.api = api_factory(manifest, ledger, self.project)
        self.stop_monitor = threading.Event()
        self.monitor_thread = None
        self.pool = ThreadPoolExecutor(max_workers=manifest.limits.http_workers)

    def close(self):
        self.stop_monitor.set()
        if self.monitor_thread:
            self.monitor_thread.join(timeout=self.manifest.limits.request_timeout + 1)
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.api.budget.checkpoint()
        self.api.close()

    def progress(self, stage, **values):
        event = {"stage": stage, **values}
        self.ledger.event("progress", event)
        print(json.dumps({"run_id": self.run_id, **event}), flush=True)

    def wait(self, fetch, predicate, *, code="operation_deadline", timeout=None):
        deadline = time.monotonic() + (timeout or self.manifest.limits.operation_timeout)
        while True:
            self.api.budget.check_limits()
            result = wire(fetch())
            if predicate(result):
                return result
            if time.monotonic() >= deadline:
                raise Incomplete(code)
            time.sleep(self.manifest.limits.poll_seconds)

    def key(self, name):
        return idempotency(self.run_id, name)

    def prerequisites(self, scenario):
        selected = self.manifest
        if scenario in {
            "catalog",
            "media",
            "embeddings",
            "clay",
            "vessels",
            "agent",
        } or scenario.startswith("collaboration-"):
            if not selected.fixtures:
                raise Unavailable("fixtures_missing")
        if scenario == "embeddings" and not {"text", "imagery"} <= set(selected.setups):
            raise Unavailable("text_imagery_setups_missing")
        if scenario == "embeddings" and not all(
            any(f.collection_jobs and kind in f.embedding_kinds for f in selected.fixtures)
            for kind in ("record_text", "asset_preview")
        ):
            raise Unavailable("text_imagery_job_fixtures_missing")
        if scenario == "clay" and "clay" not in selected.setups:
            raise Unavailable("clay_setup_missing")
        if scenario == "embeddings" and not {"text", "imagery"} <= selected.retrieval.keys():
            raise Unavailable("shared_retrieval_fixtures_missing")
        if scenario == "clay" and "clay" not in selected.retrieval:
            raise Unavailable("shared_clay_retrieval_fixture_missing")
        if scenario == "gkb" and (
            "gkb" not in selected.retrieval or not selected.retrieval["gkb"].query_artifact_id
        ):
            raise Unavailable("shared_gkb_retrieval_fixture_missing")
        if scenario in {"embeddings", "clay"} and not any(
            f.collection_jobs for f in selected.fixtures
        ):
            raise Unavailable("bounded_collection_job_fixture_missing")
        if scenario == "vessels":
            available = {r.sensor for f in selected.fixtures for r in f.records}
            if not set(selected.required_sensors) <= available:
                raise Unavailable("sensor_fixtures_missing")
        if scenario == "agent" and "worker" not in selected.agents:
            raise Unavailable("worker_release_missing")
        if scenario.startswith("collaboration-") and not {"producer", "consumer"} <= set(
            selected.agents
        ):
            raise Unavailable("collaboration_releases_missing")
        require(
            EFFECTS.get(scenario, set()) <= selected.allowed_effects, "scenario_effect_not_allowed"
        )

    def preflight_stop(self):
        """Fence cleanup by target and owner, without workload prerequisites."""
        discovery = self.api.read(lambda c: c.discover_console())
        require(
            discovery["server_identity"] == self.manifest.target.server_identity,
            "target_identity",
        )
        require(discovery["environment"] == self.manifest.target.environment, "target_environment")
        me = self.api.json("GET", "/v1/auth/me")
        owner = me.get("id") or me.get("user_id") or me.get("subject")
        require(bool(owner), "authenticated_owner_missing")
        require(self.ledger.meta("owner", owner) == owner, "owner_changed")

    def preflight(self, profile):
        selected = self.manifest.selected(profile)
        for scenario in selected:
            try:
                self.prerequisites(scenario)
            except Unavailable:
                if scenario not in self.manifest.optional_scenarios:
                    raise
        if profile.startswith("parallel-") or profile in {"mixed", "all"}:
            require("worker" in self.manifest.agents, "worker_release_missing")
            if profile in {"mixed", "all"}:
                require(
                    {"producer", "consumer"} <= set(self.manifest.agents),
                    "collaboration_releases_missing",
                )
            require(bool(self.manifest.fixtures), "fixtures_missing")
        discovery = self.api.read(lambda c: c.discover_console())
        require(
            discovery["server_identity"] == self.manifest.target.server_identity, "target_identity"
        )
        require(discovery["environment"] == self.manifest.target.environment, "target_environment")
        identity = {
            k: discovery[k]
            for k in ("server_identity", "environment", "api_version", "server_version")
        }
        previous = self.ledger.meta("target")
        require(previous is None or previous == identity, "target_changed")
        capabilities = {c["name"] for c in discovery["capabilities"] if c["available"]}
        require(
            set(self.manifest.required_capabilities) <= capabilities,
            "required_capability_unavailable",
        )
        health = self.api.json("GET", "/v1/health/ready", monitor=True)
        require(health.get("ready", health.get("status") == "ready"), "required_readiness")
        me = self.api.json("GET", "/v1/auth/me")
        require(
            bool(me.get("id") or me.get("user_id") or me.get("subject")),
            "authenticated_owner_missing",
        )
        owner = me.get("id") or me.get("user_id") or me.get("subject")
        require(self.ledger.meta("owner", owner) == owner, "owner_changed")
        inventory = {v["name"]: v for v in self.api.read(lambda c: c.catalog.list_collections())}
        snapshot = {}
        for fixture in self.manifest.fixtures:
            collection = inventory.get(fixture.collection)
            require(collection is not None and collection["status"] == "ready", "fixture_not_ready")
            require(collection["record_count"] == fixture.expected_count, "fixture_collection_size")
            records = paginate(
                lambda cursor, fixture=fixture: self.api.read(
                    lambda c, fixture=fixture: c.catalog.browse(
                        CatalogBrowseRequest(collection=fixture.collection, cursor=cursor, limit=2)
                    )
                ),
                maximum=fixture.expected_count,
            )
            require(len(records) == fixture.expected_count, "fixture_scan_coverage")
            by_id = {r["id"]: r for r in records}
            for record in fixture.records:
                require(record.id in by_id, "fixture_record_missing")
                for name, expected in record.expected_metadata.items():
                    require(
                        by_id[record.id].get("metadata", {}).get(name) == expected,
                        "fixture_metadata",
                    )
            snapshot[fixture.collection] = {r["id"]: record_fingerprint(r) for r in records}
        previous = self.ledger.meta("fixtures")
        require(previous is None or previous == snapshot, "fixture_changed")
        setups = {}
        if self.manifest.setups:
            setups = {s["id"]: s for s in self.api.read(lambda c: c.embeddings.setups())["items"]}
            for setup in self.manifest.setups.values():
                actual = setups.get(setup.id)
                require(actual is not None and actual["available"], "embedding_setup_unavailable")
                require(actual["dimension"] == setup.dimension, "embedding_setup_dimension")
        roles = {}
        if self.manifest.agents:
            connections = self.api.read(lambda c: c.inference.connections())
            connections = {c["id"]: c for c in connections}
            for name, role in self.manifest.agents.items():
                definition = self.api.json(
                    "GET",
                    "/v1/agent-definitions/" + path_id(role.agent_id),
                    params={"release_id": role.release_id},
                )
                require(definition["release_id"] == role.release_id, "agent_release_identity")
                require(
                    definition["definition_digest"] == role.definition_digest,
                    "agent_definition_digest",
                )
                registration = self.api.json(
                    "GET",
                    "/v1/agents/"
                    + path_id(role.agent_id)
                    + "/releases/"
                    + path_id(role.release_id)
                    + "/platform-registration",
                )
                require(registration["status"] == "registered", "agent_release_registration")
                releases = self.api.json(
                    "GET", "/v1/agents/" + path_id(role.agent_id) + "/releases"
                )["items"]
                release = next(r for r in releases if r["id"] == role.release_id)
                require(
                    release["ci_provenance"].get("execution_contract")
                    == "geonemo-agent-execution/v1",
                    "agent_execution_contract",
                )
                require(
                    release["ci_provenance"].get("scope_contract") == "geonemo-agent-scope/v3",
                    "agent_scope_contract",
                )
                require(
                    {"agent_task_get", "agent_task_commit"} <= set(definition["allowed_tools"]),
                    "agent_lifecycle_tools",
                )
                if name == "worker" and "agent" in selected and "vessels" in selected:
                    require(
                        "sentinel_2_vessel_detection_start" in definition["allowed_tools"],
                        "worker_operation_tool",
                    )
                if name == "producer":
                    require(
                        {"gkb_publish", "catalog_record"} <= set(definition["allowed_tools"]),
                        "producer_publication_tool",
                    )
                if name == "worker":
                    require(
                        "catalog_record" in definition["allowed_tools"],
                        "worker_catalog_tool_missing",
                    )
                if name == "consumer":
                    require(
                        {"gkb_read", "gkb_search", "gkb_publish"}
                        <= set(definition["allowed_tools"]),
                        "consumer_gkb_tools",
                    )
                require(role.connection_id in connections, "inference_connection_missing")
                models = self.api.read(lambda c, r=role: c.inference.models(r.connection_id))
                require(
                    any(m.get("id", m.get("model_id")) == role.model_id for m in models),
                    "inference_model_missing",
                )
                roles[name] = definition
        self.ledger.save("target", identity)
        self.ledger.save("owner", owner)
        self.ledger.save("fixtures", snapshot)
        self.ledger.save("definitions", roles)
        self.ledger.save("setups", setups)
        self.ledger.save(
            "preflight",
            {
                "identity": identity,
                "capabilities": sorted(capabilities),
                "collections": len(snapshot),
                "roles": sorted(roles),
            },
        )
        self.progress("preflight", status="passed", profiles=[profile])
        return self.ledger.meta("preflight")

    def check_sources(self):
        for fixture in self.manifest.fixtures:
            stats = self.api.read(lambda c, f=fixture: c.catalog.collection_stats(f.collection))
            require(stats["record_count"] == fixture.expected_count, "fixture_collection_size")
            for record in fixture.records:
                actual = self.api.read(
                    lambda c, f=fixture, r=record: c.catalog.get_record(f.collection, r.id)
                )
                require(
                    actual is not None
                    and record_fingerprint(actual)
                    == self.ledger.meta("fixtures")[fixture.collection][record.id],
                    "fixture_changed",
                )

    def monitor(self):
        failures = 0
        while not self.stop_monitor.wait(self.manifest.limits.poll_seconds):
            try:
                value = self.api.json(
                    "GET", "/v1/health/ready", monitor=True, accepted_statuses=(503,)
                )
                healthy = value.get("ready", value.get("status") == "ready")
                failures = 0 if healthy else failures + 1
                self.ledger.event(
                    "health",
                    {
                        "ready": healthy,
                        "consecutive_failures": failures,
                        "unready_checks": [
                            {"name": c["name"], "state": c["state"]}
                            for c in value.get("checks", [])
                            if c["state"] != "ready"
                        ],
                    },
                )
            except AbortRun:
                # Budget exhaustion/cancellation is local, not a failed health probe.
                return
            except Exception as exc:
                failures += 1
                self.ledger.event("health", {"ready": False, "code": public_error(exc)})
            if failures >= self.manifest.limits.readiness_failures:
                self.api.budget.stop("required_readiness_failed", consecutive_failures=failures)
                return

    def scenario(self, name, function):
        if self.ledger.meta("scenario:" + name, {}).get("status") == "passed":
            return
        self.progress(name, status="running")
        started = time.monotonic()
        try:
            self.prerequisites(name)
            if name not in READ_ONLY:
                self.check_sources()
            evidence = function() or {}
            result = {"name": name, "status": "passed", "evidence": evidence}
        except Unavailable as exc:
            result = {
                "name": name,
                "status": "skipped" if name in self.manifest.optional_scenarios else "failed",
                "code": public_error(exc),
            }
            if result["status"] == "failed":
                self.ledger.save("scenario:" + name, result)
                raise
        except (Exception, KeyboardInterrupt) as exc:
            result = {
                "name": name,
                "status": "incomplete"
                if is_incomplete(exc) or isinstance(exc, KeyboardInterrupt)
                else "failed",
                "code": "interrupted" if isinstance(exc, KeyboardInterrupt) else public_error(exc),
            }
            self.ledger.save("scenario:" + name, result)
            self.progress(name, **result)
            raise
        result["duration_seconds"] = time.monotonic() - started
        self.ledger.save("scenario:" + name, result)
        self.progress(name, status=result["status"], duration_seconds=result["duration_seconds"])

    def run(self, profile):
        from .agents import AgentScenarios
        from .scenarios import ServiceScenarios

        self.ledger.save("profile", profile)
        self.ledger.save("planned_scenarios", self.manifest.planned(profile))
        self.ledger.save("status", "running")
        self.preflight(profile)
        services, agents = ServiceScenarios(self), AgentScenarios(self)
        self.monitor_thread = threading.Thread(target=self.monitor, daemon=True)
        self.monitor_thread.start()
        functions = services.functions() | agents.functions()
        try:
            for name in self.manifest.selected(profile):
                self.scenario(name, functions[name])
            if profile.startswith("parallel-"):
                self.scenario(profile, lambda: agents.parallel(profile))
            elif profile == "mixed":
                self.scenario("mixed", agents.mixed)
            elif profile == "all":
                for name in ("parallel-ramp", "parallel-burst", "parallel-soak", "mixed"):
                    self.scenario(
                        name, lambda n=name: agents.mixed() if n == "mixed" else agents.parallel(n)
                    )
            self.ledger.save("status", "passed")
            self.ledger.save("failure_code", None)
        except BaseException as exc:
            self.api.budget.stopped.set()
            self.ledger.save(
                "status",
                "incomplete"
                if is_incomplete(exc) or isinstance(exc, KeyboardInterrupt)
                else "failed",
            )
            self.ledger.save(
                "failure_code",
                "interrupted" if isinstance(exc, KeyboardInterrupt) else public_error(exc),
            )
            raise
        finally:
            self.stop_monitor.set()
            # In-flight submissions must finish journaling their receipts before shutdown snapshots.
            self.pool.shutdown(wait=True, cancel_futures=True)
            if self.monitor_thread:
                self.monitor_thread.join(timeout=self.manifest.limits.request_timeout + 1)
            self.drain()

    def reconcile_stopped_tasks(self, deadline):
        unresolved = [op for op in self.ledger.unresolved() if op["kind"] == "task"]
        if not unresolved:
            return
        owned = [r for r in self.ledger.resources() if r["kind"] == "agent"]
        if not owned:
            return
        tasks = {}
        for resource in owned:
            require(time.monotonic() < deadline, "task_reconciliation_deadline")
            identifier = resource["id"]
            self.api.json("POST", "/v1/agent-instances/" + path_id(identifier) + "/stop")
            value = self.api.json("GET", "/v1/agent-instances/" + path_id(identifier))
            if value["instance"]["status"] not in {"stopped", "expired", "failed"}:
                return
            offset = 0
            while True:
                require(time.monotonic() < deadline, "task_reconciliation_deadline")
                page = self.api.read(
                    lambda c, i=identifier, o=offset: c.execution.tasks(i, limit=100, offset=o)
                )
                for task in page["items"]:
                    require(task["instance_id"] == identifier, "task_reconciliation_scope")
                    tasks.setdefault(task["activation_id"], []).append(task)
                offset += len(page["items"])
                if offset >= page["total"]:
                    break
                require(bool(page["items"]), "task_history_no_progress")
                require(offset < self.manifest.limits.max_tasks, "task_reconciliation_budget")
        # Stopped execution rejects new follow-ups. A complete history after that
        # barrier resolves an interrupted submission without replaying task creation.
        for operation in unresolved:
            matches = tasks.get("user:" + operation["key"], [])
            require(len(matches) <= 1, "task_reconciliation_ambiguous")
            if matches:
                task = matches[0]
                request = self.ledger.operation(operation["key"])["request"]
                require(task["input"] == request["message"], "task_reconciliation_input")
                origin = next(r for r in owned if r["id"] == task["instance_id"])
                launch = self.ledger.operation(origin["operation_key"])
                tools = (
                    launch["request"].get("specialization", {}).get("allowed_tools")
                    if launch
                    else None
                )
                # A broader task may have spawned an unobserved provider job.
                # Resolving its task identity alone cannot certify that shutdown.
                if tools is None or not set(tools) <= {
                    "agent_task_get",
                    "agent_task_commit",
                    "catalog_record",
                    "gkb_search",
                    "gkb_read",
                    "gkb_publish",
                }:
                    raise Incomplete("task_reconciliation_operation_scope_unconfirmed")
                self.ledger.receipt(operation["key"], task)
            else:
                self.ledger.absent(operation["key"], "task_absent_after_owned_shutdown")
            self.ledger.event(
                "submission_reconciled",
                {"kind": "task", "key": operation["key"], "found": bool(matches)},
            )

    def drain(self):
        self.api.budget.draining = True
        deadline = time.monotonic() + self.manifest.limits.drain_seconds
        pending = []
        for resource in self.ledger.resources(active_only=True):
            kind, identifier = resource["kind"], resource["id"]
            try:
                if kind == "agent":
                    path = "/v1/agent-instances/" + path_id(identifier)
                    self.api.json("POST", path + "/stop")
                    while True:
                        value = self.api.json("GET", path, monitor=True)["instance"]
                        if value["status"] in {"stopped", "expired", "failed"}:
                            break
                        if time.monotonic() >= deadline:
                            raise Incomplete("agent_shutdown_deadline")
                        time.sleep(self.manifest.limits.poll_seconds)
                elif kind == "detection":
                    value = self.api.read(lambda c, i=identifier: c.vessel_detection.get_status(i))
                    if value["status"] not in {"succeeded", "failed", "cancelled"}:
                        self.api.read(lambda c, i=identifier: c.vessel_detection.cancel(i))
                        self.wait(
                            lambda i=identifier: self.api.read(
                                lambda c: c.vessel_detection.get_status(i)
                            ),
                            lambda v: v["status"] in {"succeeded", "failed", "cancelled"},
                            timeout=max(0.01, deadline - time.monotonic()),
                        )
                elif kind == "embedding":
                    from geonemo.client.retrieval import RetrievalJobAction

                    if "/" not in identifier:
                        raise Incomplete("legacy_embedding_resource_requires_review")
                    corpus_id, job_id = identifier.split("/", 1)
                    value = self.api.read(
                        lambda c, corpus=corpus_id, job=job_id: c.retrieval.job(corpus, job)
                    )
                    if value["state"] not in {"completed", "cancelled", "failed"}:
                        self.api.read(
                            lambda c, corpus=corpus_id, job=job_id: c.retrieval.action(
                                corpus, job, RetrievalJobAction(action="cancel")
                            )
                        )
                        self.wait(
                            lambda corpus=corpus_id, job=job_id: self.api.read(
                                lambda c: c.retrieval.job(corpus, job)
                            ),
                            lambda value: value["state"] in {"completed", "cancelled", "failed"},
                            timeout=max(0.01, deadline - time.monotonic()),
                        )
                self.ledger.resource_status(
                    kind, identifier, "retained" if kind == "publication" else "terminal"
                )
            except Exception as exc:
                pending.append({"kind": kind, "id": identifier, "code": public_error(exc)})
        if not pending:
            try:
                self.reconcile_stopped_tasks(deadline)
            except Exception as exc:
                self.ledger.event("reconciliation", {"code": public_error(exc)})
        self.ledger.save("remaining_work", pending)
        uncertain = self.ledger.unresolved()
        self.ledger.save("unresolved_operations", uncertain)
        if pending or uncertain:
            self.ledger.save("status", "incomplete")
        self.progress("shutdown", remaining=len(pending), unresolved=len(uncertain))
        self.api.budget.draining = False


def create_run(manifest, output: Path):
    ledger = Ledger(output, create=True)
    private_file(output / "manifest.json", json.dumps(manifest.model_dump(mode="json"), indent=2))
    return ledger


def restore_run(output: Path):
    ledger = Ledger(output)
    try:
        saved = ledger.meta("manifest")
        frozen = private_json(ledger.root / "manifest.json")
        # Early journals removed harmless credential reference names while sanitizing.
        for field in ("token_env", "mcp_token_env"):
            if field not in saved["target"] and field in frozen["target"]:
                saved["target"][field] = frozen["target"][field]
        manifest = Manifest.model_validate(saved)
        original = Manifest.model_validate(frozen)
        require(manifest.digest() == original.digest(), "manifest_changed")
        previous_format = {
            **frozen,
            "allowed_effects": sorted(frozen.get("allowed_effects", [])),
            "optional_scenarios": sorted(frozen.get("optional_scenarios", [])),
        }
        require(
            ledger.meta("manifest_digest")
            in {original.digest(), digest(frozen), digest(previous_format)},
            "manifest_changed",
        )
        ledger.save("manifest", original.model_dump(mode="json"))
        ledger.save("manifest_digest", original.digest())
        return original, ledger
    except BaseException:
        ledger.close()
        raise

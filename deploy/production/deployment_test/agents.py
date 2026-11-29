# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"Launch existing releases and independently verify their test task outcomes."

from __future__ import annotations

import json
import secrets
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime, timedelta

from geonemo.client.artifacts import ArtifactDraft, EvidenceRef, Source, stable_artifact_id
from geonemo.client.gkb import GkbBrowseRequest, public_artifact_uri

from .runner import paginate, require
from .state import Incomplete, digest
from .transport import is_incomplete, path_id, public_error


def overlap(intervals):
    """Peak distinct instances executing, using half-open server-time intervals."""
    changes = []
    for value in intervals:
        if not value.get("started_at") or not value.get("completed_at"):
            continue
        start = datetime.fromisoformat(value["started_at"])
        end = datetime.fromisoformat(value["completed_at"])
        require(end >= start, "run_time_order")
        if start != end:
            changes.extend(((start, 1, value["instance_id"]), (end, -1, value["instance_id"])))
    counts, peak = {}, 0
    for _, change, identifier in sorted(changes):
        counts[identifier] = counts.get(identifier, 0) + change
        peak = max(peak, sum(v > 0 for v in counts.values()))
    return peak


def measure(artifact, name):
    value = artifact.metadata.get("measures", {}).get(name)
    return value.get("value") if isinstance(value, dict) else value


def committed_without_final_message(run, task):
    """A durable outcome survives this documented optional-chat failure."""
    return (
        run["status"] == "failed"
        and run.get("error")
        == "NeMoPlatformInvocationError: NeMo Platform returned no assistant message"
        and (task.get("status"), task.get("outcome"))
        in {("complete", "complete"), ("waiting", "wait")}
    )


class AgentScenarios:
    def __init__(self, runner):
        self.r, self.api, self.m = runner, runner.api, runner.manifest
        self.collaboration_project = self.r.ledger.meta("collaboration_project")
        if self.collaboration_project is None:
            # Existing journals keep their original publication scope on resume.
            legacy = self.r.ledger.db.execute(
                "SELECT 1 FROM meta WHERE key LIKE 'collaboration-batch:%' LIMIT 1"
            ).fetchone()
            self.collaboration_project = self.r.project + ("" if legacy else "-collaboration")
            self.r.ledger.save("collaboration_project", self.collaboration_project)

    def functions(self):
        return {
            "agent": self.agent,
            "collaboration-search": lambda: self.collaboration("search", 1, 1),
            "collaboration-events": lambda: self.collaboration("events", 1, 1),
            "collaboration-fan": lambda: self.collaboration("fan", 4, 2),
        }

    def detail(self, identifier):
        return self.api.json("GET", "/v1/agent-instances/" + path_id(identifier))

    def collect(self, futures):
        """Preserve assignment order while surfacing completed failures immediately."""
        values = [None] * len(futures)
        positions = {future: index for index, future in enumerate(futures)}
        try:
            for future in as_completed(futures):
                values[positions[future]] = future.result()
        except BaseException as exc:
            if not is_incomplete(exc):
                self.api.budget.stopped.set()
            raise
        return values

    def provision(self, role, prompts, owned, *, events=False):
        futures = [
            self.r.pool.submit(self.launch, role, name, prompt, events=events)
            for name, prompt in prompts
        ]
        identifiers, errors = [], []
        try:
            for future in futures:
                try:
                    identifier = future.result()
                    identifiers.append(identifier)
                    owned.append(identifier)
                except Exception as exc:
                    errors.append(exc)
            if errors:
                raise errors[0]
            self.collect([self.r.pool.submit(self.ready, i) for i in identifiers])
        except BaseException as exc:
            if not is_incomplete(exc):
                self.api.budget.stopped.set()
            raise
        return identifiers

    def launch(self, role_name, name, prompt, *, events=False, read_only=False):
        role = self.m.agents[role_name]
        project = (
            self.collaboration_project if role_name in {"producer", "consumer"} else self.r.project
        )
        definition = self.r.ledger.meta("definitions")[role_name]
        specialization = {
            k: definition[k]
            for k in (
                "description",
                "system_instructions",
                "task_instructions",
                "model_id",
                "temperature",
                "skills",
                "allowed_tools",
                "timeout_seconds",
                "max_turns",
                "lifecycle",
                "interaction_modes",
            )
        }
        specialization.update(
            model_id=role.model_id,
            max_turns=role.max_turns,
            timeout_seconds=role.timeout_seconds,
            expected_definition_digest=role.definition_digest,
            system_instructions=(
                "You are a bounded GeoNeMo deployment acceptance worker. Execute only "
                "the current assigned durable task using the scoped tools. The task's "
                "JSON input defines the exact source identifiers, requested work and "
                "commit shape. Call agent_task_get BY ITSELF as the first tool call, "
                "then WAIT for its successful response before any other tool. Never "
                "batch or parallelize lease acquisition with catalog/GKB calls: the "
                "bridge binds the lease only after agent_task_get returns. "
                "Keep lease credentials private. Preserve all input identifiers exactly. "
                "Read actual catalog/GKB facts; never fabricate values or receipts. "
                "Commit only after the assigned work is verified. After any successful "
                "agent_task_commit (including needs_attention), call no more tools and "
                "finish immediately with 'Task committed.'. Perform the current task input "
                "without adding background work. For complete outcomes include every "
                "requested result field in the opaque checkpoint. For wait outcomes "
                "include the exact typed dependencies requested by the task. "
                "Acquire the assigned task only once per invocation. A commit response "
                "whose task status is complete or waiting means your invocation is "
                "finished: immediately send the final assistant response 'Task committed.' "
                "Do not reacquire a task, inspect files, recheck GKB, or repeat the commit."
            ),
            # NeMo 0.5 supports instructions.system only; a nonempty task field is
            # accepted by the Services request schema but rejected at native admission.
            task_instructions="",
        )
        if read_only or role_name in {"producer", "consumer"}:
            # These bounded tasks do not perform the release's vessel missions.
            unrelated = {
                "geonemo-sentinel-1-vessel-detection",
                "geonemo-sentinel-2-vessel-detection",
                "geonemo-ship-knowledge",
            }
            skills = [s for s in specialization["skills"] if s.rsplit("/", 1)[-1] not in unrelated]
            if skills:
                specialization["skills"] = skills
            tools = {"agent_task_get", "agent_task_commit"}
            if role_name != "consumer":
                tools.add("catalog_record")
            if role_name in {"producer", "consumer"}:
                tools |= {"gkb_publish", "gkb_read"}
            if role_name == "consumer":
                tools.add("gkb_search")
            specialization["allowed_tools"] = [
                t for t in specialization["allowed_tools"] if t in tools
            ]
        generation_key = "agent-generation:" + name
        generation = self.r.ledger.meta(generation_key, 0)
        key = self.r.key("launch:" + name + ":" + str(generation))
        old = self.r.ledger.operation(key)
        if old and old["status"] == "complete":
            identifier = old["response"]["instance"]["id"]
            status = self.detail(identifier)["instance"]["status"]
            if status in {"stopped", "expired", "failed"}:
                self.r.ledger.resource_status("agent", identifier, "terminal")
                generation += 1
                self.r.ledger.save(generation_key, generation)
                key = self.r.key("launch:" + name + ":" + str(generation))
        body = {
            "agent_id": role.agent_id,
            "release_id": role.release_id,
            "connection_id": role.connection_id,
            "model_id": role.model_id,
            "name": "Deployment test " + self.r.run_id + " " + name,
            "swarm_name": self.r.project,
            "initial_prompt": prompt,
            "specialization": specialization,
            "run_immediately": False,
            "project_id": project,
            "collections": [f.collection for f in self.m.fixtures],
            "publication_requested": role_name in {"producer", "consumer"}
            and "gkb_publish" in self.m.allowed_effects,
            "ttl_seconds": min(
                86400,
                max(3600, int(self.m.limits.duration_seconds + self.m.limits.drain_seconds + 60)),
            ),
        }
        if events:
            body["wake_policy"] = {"gkb_project_changes": True, "debounce_seconds": 10}
        response = self.api.submit(
            key,
            "agent",
            body,
            lambda k: self.api.client.agents.launch(body, idempotency_key=k),
            resource=lambda v: v["instance"]["id"],
        )
        instance = response["instance"]
        require(
            instance["project_id"] == project and instance["release_id"] == role.release_id,
            "launched_agent_scope",
        )
        self.r.ledger.save("agent-label:" + instance["id"], name)
        return instance["id"]

    def ready(self, identifier):
        def predicate(value):
            state = value["instance"]["status"]
            require(state not in {"failed", "expired", "stopped"}, "agent_startup_failed")
            return state not in {"starting", "pending", "deploying"}

        return self.r.wait(
            lambda: self.detail(identifier), predicate, code="agent_startup_deadline"
        )

    def submit_task(self, identifier, name, prompt):
        body = {"message": prompt}
        key = self.r.key("task:" + identifier + ":" + name)
        task = self.api.submit(
            key,
            "task",
            body,
            lambda k: self.api.json(
                "POST", "/v1/agent-instances/" + path_id(identifier) + "/tasks", body, key=k
            ),
        )
        require(task.get("instance_id") == identifier, "generic_task_instance_identity")
        return task

    def tasks(self, identifier):
        result, offset = [], 0
        while True:
            page = self.api.read(
                lambda c, offset=offset: c.execution.tasks(identifier, limit=100, offset=offset)
            )
            result.extend(page["items"])
            if len(result) >= page["total"]:
                return result
            require(bool(page["items"]), "task_history_no_progress")
            offset += len(page["items"])

    def wait_task(self, identifier, task, *, waiting=False, required_marker_ids=None):
        def fetch():
            value = next(t for t in self.tasks(identifier) if t["id"] == task["id"])
            prefix = "detection:" + identifier + ":"
            for dependency in value["dependencies"]:
                operation = dependency.get("id", "") or ""
                if dependency["kind"] == "operation" and operation.startswith(prefix):
                    self.r.ledger.track_resource("detection", operation[len(prefix) :], task["id"])
                    self.r.ledger.save("operation-wait:" + task["id"], True)
                    key = "operation-wait-runs:" + task["id"]
                    observed = self.r.ledger.meta(key, [])
                    if operation[len(prefix) :] not in observed:
                        self.r.ledger.save(key, [*observed, operation[len(prefix) :]])
            return value

        def failed(value, code):
            self.r.ledger.event(
                "agent_task_failure",
                {
                    "instance_id": identifier,
                    "task_id": value["id"],
                    "code": code,
                    **{k: value.get(k) for k in ("run_id", "status", "outcome")},
                    "reported_http_403": "403" in (value.get("reason") or ""),
                },
            )
            require(False, code)

        def predicate(value):
            if value["status"] in {"needs_attention", "cancelled"}:
                failed(value, "agent_task_failed")
            if waiting and value["status"] == "complete":
                if required_marker_ids and any(
                    self.api.client.gkb.get(marker) is None for marker in required_marker_ids
                ):
                    failed(value, "consumer_completed_before_inputs")
                raise Incomplete("event_wait_inputs_already_present_use_fresh_run")
            return value["status"] == ("waiting" if waiting else "complete")

        result = self.r.wait(fetch, predicate, code="agent_task_deadline")
        if not waiting:
            require(result["outcome"] == "complete", "agent_task_outcome")
        self.capture(identifier, result)
        return result

    def capture(self, identifier, task):
        if task.get("run_id"):
            run = self.r.wait(
                lambda: self.api.json("GET", "/v1/runs/" + path_id(task["run_id"])),
                lambda value: value["status"] in {"succeeded", "failed", "cancelled"},
                code="agent_run_settlement_deadline",
            )
            optional_message_missing = committed_without_final_message(run, task)
            self.r.ledger.event(
                "agent_run",
                {
                    "instance_id": identifier,
                    "task_id": task["id"],
                    "run_id": task["run_id"],
                    "durable_commit_without_final_message": optional_message_missing,
                    **{
                        k: run.get(k)
                        for k in ("status", "created_at", "started_at", "completed_at")
                    },
                },
            )
            require(
                run["status"] == "succeeded" or optional_message_missing,
                "agent_run_failed_after_commit",
            )

            def fetch_trace():
                return self.api.read(lambda c: c.agent_traces.relations(task["run_id"]))

            traces = (
                self.r.wait(
                    fetch_trace,
                    lambda v: bool(v.get("run") and v["run"]["trace_available"]),
                    code="agent_trace_receipt_missing",
                    timeout=min(self.m.limits.telemetry_timeout, self.m.limits.operation_timeout),
                )
                if self.m.require_traces
                else fetch_trace()
            )
            trace = traces.get("run")
            if self.m.require_traces:
                require(
                    trace is not None and trace["trace_available"], "agent_trace_receipt_missing"
                )
                require(
                    trace["context"]["agent_instance_id"] == identifier, "agent_trace_attribution"
                )
            self.r.ledger.event(
                "trace",
                {
                    "instance_id": identifier,
                    "run_id": task["run_id"],
                    "trace_available": bool(trace and trace["trace_available"]),
                    "relations": len(traces["relations"]),
                    "trace_id": trace.get("trace_id") if trace else None,
                },
            )
            activity = self.model_activity(task["run_id"])
            model_calls = [
                a for a in activity["items"] if a["kind"] == "model" and a["status"] == "succeeded"
            ]
            observed = {
                "run_id": task["run_id"],
                "model_calls": len(model_calls),
                "input_tokens": sum(a["input_tokens"] for a in model_calls)
                if model_calls and all(a.get("input_tokens") is not None for a in model_calls)
                else None,
                "output_tokens": sum(a["output_tokens"] for a in model_calls)
                if model_calls and all(a.get("output_tokens") is not None for a in model_calls)
                else None,
                "cost_usd": sum(a["cost_usd"] for a in model_calls)
                if model_calls and all(a.get("cost_usd") is not None for a in model_calls)
                else None,
                "publication_times": [
                    a["ended_at"]
                    for a in activity["items"]
                    if a["kind"] == "tool"
                    and "gkb_publish" in (a.get("tool") or a.get("name", ""))
                    and a.get("ended_at")
                ],
                "gkb_read_times": [
                    a["started_at"]
                    for a in activity["items"]
                    if a["kind"] == "tool"
                    and any(
                        name in (a.get("tool") or a.get("name", ""))
                        for name in ("gkb_read", "gkb_get_artifact", "gkb_search")
                    )
                ],
            }
            self.r.ledger.save("model-calls:" + task["run_id"], observed)
            self.r.ledger.event("model_calls", observed)
        detail = (
            self.r.wait(
                lambda: self.detail(identifier),
                lambda v: bool(
                    v["instance"]["resources"]["available"]
                    and v["instance"]["resources"].get("sample")
                ),
                code="agent_resource_sample_missing",
                timeout=min(self.m.limits.telemetry_timeout, self.m.limits.operation_timeout),
            )
            if self.m.require_resource_samples
            else self.detail(identifier)
        )
        resources = detail["instance"]["resources"]
        if self.m.require_resource_samples:
            require(
                resources["available"] and resources.get("sample") is not None,
                "agent_resource_sample_missing",
            )
        self.r.ledger.event("resources", {"instance_id": identifier, "resources": resources})

    def model_activity(self, run_id):
        def fetch():
            return self.api.json("GET", "/v1/runs/" + path_id(run_id) + "/activity")

        if self.m.workload.variant == "computation":
            return self.r.wait(
                fetch,
                lambda value: any(
                    a["kind"] == "model" and a["status"] == "succeeded" for a in value["items"]
                ),
                timeout=min(self.m.limits.telemetry_timeout, self.m.limits.operation_timeout),
                code="fresh_agent_inference_not_observed",
            )
        return fetch()

    def stop_instances(self, identifiers):
        with self.api.budget.cleanup():
            self._stop_instances(identifiers)

    def _stop_instances(self, identifiers):
        if not identifiers:
            return
        deadline = time.monotonic() + self.m.limits.drain_seconds

        def stop(identifier):
            with self.api.budget.cleanup():
                if time.monotonic() >= deadline:
                    raise Incomplete("agent_shutdown_deadline")
                self.api.json("POST", "/v1/agent-instances/" + path_id(identifier) + "/stop")

        def confirm(identifier):
            with self.api.budget.cleanup():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise Incomplete("agent_shutdown_deadline")
                self.r.wait(
                    lambda: self.detail(identifier),
                    lambda v: v["instance"]["status"] in {"stopped", "expired", "failed"},
                    code="agent_shutdown_deadline",
                    timeout=remaining,
                )
                self.r.ledger.resource_status("agent", identifier, "terminal")

        # A separate pool remains available when workload readiness waits occupy
        # the main pool. Deliver every stop before waiting on any slow instance.
        with ThreadPoolExecutor(
            max_workers=min(len(identifiers), self.m.limits.http_workers)
        ) as pool:
            for future in [pool.submit(stop, i) for i in identifiers]:
                try:
                    future.result()
                except Exception as exc:
                    self.r.ledger.event("agent_stop_request", {"code": public_error(exc)})
            errors = []
            for future in [pool.submit(confirm, i) for i in identifiers]:
                try:
                    future.result()
                except Exception as exc:
                    errors.append(exc)
            if errors:
                raise errors[0]

    def worker_prompt(self, work_id, fixture, record):
        facts = record.expected_metadata
        selected = list(facts)[:1]
        return json.dumps(
            {
                "task": (
                    "First call agent_task_get alone and wait for success. Then "
                    "read the exact approved catalog record with your catalog tool. "
                    "Complete the durable task with checkpoint.result containing "
                    "work_id, collection, record_id, and facts (the selected metadata "
                    "fields copied exactly from the tool result). Do not publish or "
                    "start detection/embedding. Use agent_task_get/agent_task_commit "
                    "for the assigned task. Copy work_id from this current task input. "
                    "Fill agent_task_commit_arguments with the CURRENT private task "
                    "assignment from agent_task_get and tool-read facts, then call "
                    "agent_task_commit with that complete argument object. Preserve "
                    "result.checkpoint.result and all its identifiers exactly. "
                    "Never omit checkpoint, use an empty checkpoint, or put the result "
                    "in instance_checkpoint. Before committing, check that all four "
                    "result fields are present and facts contains every metadata_fields "
                    "entry copied from the actual catalog result. After the commit succeeds, "
                    "end the turn with the short final message 'Task committed.' "
                    "Do not call further tools after a successful commit."
                ),
                "work_id": work_id,
                "collection": fixture.collection,
                "record_id": record.id,
                "metadata_fields": selected,
                "agent_task_commit_arguments": {
                    "task_id": "COPY_CURRENT_ASSIGNED_TASK_ID",
                    "assignment_token": "COPY_CURRENT_PRIVATE_ASSIGNMENT_TOKEN",
                    "lease_epoch": "COPY_CURRENT_LEASE_EPOCH",
                    "result": {
                        "outcome": "complete",
                        "checkpoint": {
                            "result": {
                                "work_id": work_id,
                                "collection": fixture.collection,
                                "record_id": record.id,
                                "facts": {field: None for field in selected},
                            }
                        },
                    },
                },
            }
        )

    def worker_mission(self):
        return json.dumps(
            {
                "mission": (
                    "Complete the bounded catalog-read request in each assigned task input. "
                    "The current task supplies its own work_id, source and commit result shape. "
                    "Read it with agent_task_get, preserve its exact identifiers, fill facts "
                    "from catalog tools and commit it. Publication, detection and embedding "
                    "are outside these assigned tasks."
                )
            }
        )

    def verify_worker(self, task, work_id, fixture, record):
        result = task["checkpoint"].get("result", task["checkpoint"])
        require(isinstance(result, dict), "worker_committed_result")
        require(
            result.get("work_id") == work_id
            and result.get("collection") == fixture.collection
            and result.get("record_id") == record.id,
            "worker_committed_result",
        )
        for field in list(record.expected_metadata)[:1]:
            require(
                result.get("facts", {}).get(field) == record.expected_metadata[field],
                "worker_catalog_fact",
            )

    def verify_computation(self, task):
        if self.m.workload.variant == "computation":
            require(
                self.r.ledger.meta("model-calls:" + task["run_id"], {}).get("model_calls", 0) > 0,
                "fresh_agent_inference_not_observed",
            )
            activity = self.r.wait(
                lambda: self.api.json("GET", "/v1/runs/" + path_id(task["run_id"]) + "/activity"),
                lambda value: any(
                    a["kind"] == "tool"
                    and a["status"] == "succeeded"
                    and "catalog_record" in (a.get("tool") or a.get("name", ""))
                    for a in value["items"]
                ),
                timeout=min(self.m.limits.telemetry_timeout, self.m.limits.operation_timeout),
                code="worker_catalog_read_not_observed",
            )
            self.r.ledger.event(
                "catalog_reads",
                {
                    "run_id": task["run_id"],
                    "successful_reads": sum(
                        a["kind"] == "tool"
                        and a["status"] == "succeeded"
                        and "catalog_record" in (a.get("tool") or a.get("name", ""))
                        for a in activity["items"]
                    ),
                },
            )

    def agent(self):
        fixture, record = self.m.fixtures[0], self.m.fixtures[0].records[0]
        work = "agent-initial"
        prompt = self.worker_prompt(work, fixture, record)
        identifier = self.launch("worker", "generic", prompt)
        try:
            self.ready(identifier)
            task = self.submit_task(identifier, work, prompt)
            replay = self.api.json(
                "POST",
                "/v1/agent-instances/" + path_id(identifier) + "/tasks",
                {"message": prompt},
                key=self.r.key("task:" + identifier + ":" + work),
            )
            require(replay["id"] == task["id"], "agent_submission_idempotency")
            first = self.wait_task(identifier, task)
            self.verify_worker(first, work, fixture, record)
            initial = self.api.stream_events(first["run_id"], disconnect_after=1)
            require(bool(initial), "agent_events_missing")
            remaining = self.api.stream_events(first["run_id"], after=initial[-1]["id"])
            sequence = [int(e["id"]) for e in initial + remaining]
            require(sequence == sorted(set(sequence)), "agent_event_order")
            self.api.read(lambda c: c.execution.control(identifier, "pause"))
            follow_prompt = self.worker_prompt("agent-followup", fixture, record)
            follow = self.submit_task(identifier, "followup", follow_prompt)
            paused = next(t for t in self.tasks(identifier) if t["id"] == follow["id"])
            require(paused["status"] == "ready", "paused_task_started")
            self.api.read(lambda c: c.execution.control(identifier, "resume"))
            completed = self.wait_task(identifier, follow)
            self.verify_worker(completed, "agent-followup", fixture, record)
            self.api.read(lambda c: c.agents.wake_policy(identifier, {}))
            self.api.read(
                lambda c: c.agents.wake(identifier, idempotency_key=self.r.key("manual-wake"))
            )
            wakes = self.r.wait(
                lambda: self.api.read(lambda c: c.agents.wake_history(identifier)),
                lambda p: any(w["outcome"] == "complete" for w in p["items"]),
                code="manual_wake_deadline",
            )
            # Continue the same instance once, then stop it after observing the timer.
            self.api.read(
                lambda c: c.agents.wake_policy(
                    identifier, {"wake_at": (datetime.now(UTC) + timedelta(seconds=2)).isoformat()}
                )
            )
            self.r.wait(
                lambda: self.api.read(lambda c: c.agents.wake_history(identifier)),
                lambda p: (
                    len(p["items"]) > len(wakes["items"])
                    and any(
                        w["cause"] == "timer" and w["outcome"] == "complete" for w in p["items"]
                    )
                ),
                code="timer_wake_deadline",
            )
            history = self.api.json(
                "GET", "/v1/agent-instances/" + path_id(identifier) + "/history"
            )
            require(history["total"] >= 2, "agent_durable_history")
            operation = None
            if "vessels" in self.m.scenarios and "detection" in self.m.allowed_effects:
                operation = self.operation_wait(identifier)
            return {
                "instance_id": identifier,
                "tasks": [first["id"], completed["id"]],
                "event_count": len(sequence),
                "history_count": history["total"],
                "operation_wait": operation,
            }
        finally:
            self.stop_instances([identifier])

    def operation_wait(self, identifier):
        fixture, record = next(
            (f, r) for f in self.m.fixtures for r in f.records if r.sensor == "sentinel-2"
        )
        prompt = json.dumps(
            {
                "task": (
                    "Call agent_task_get alone first and await its response. Read the "
                    "returned checkpoint.detection_run_id before choosing a phase. "
                    "INITIAL PHASE: only if that checkpoint ID is absent, call "
                    "sentinel_2_vessel_detection_start exactly once using the supplied "
                    "collection, record_id and unchanged idempotency_key. Copy the actual "
                    "returned run ID into wait_commit_result and its operation dependency. "
                    "Include BOTH dependencies: the owner holds the manual event until "
                    "it has observed your wait and the completed detector. Commit that "
                    "wait and finish. RESUMED PHASE: when the checkpoint ID "
                    "already exists, never start detection again. Call "
                    "vessel_detection_get_status once for that ID. If succeeded, call "
                    "vessel_detection_get_result with limit=1, copy its actual total and "
                    "the checkpoint ID into complete_commit_result, then commit complete "
                    "and finish. A succeeded detection must not produce another wait. "
                    "If still queued/running, commit the same typed operation wait once "
                    "and finish; do not poll. If failed/cancelled, commit needs_attention. "
                    "Use the current assigned lease; replace template placeholders with "
                    "actual tool results, and call no tools after a successful commit."
                ),
                "instance_id": identifier,
                "collection": fixture.collection,
                "record_id": record.id,
                "idempotency_key": self.r.key("agent-detection:" + identifier),
                "wait_commit_result": {
                    "outcome": "wait",
                    "checkpoint": {"detection_run_id": "COPY_ACTUAL_DETECTION_RUN_ID"},
                    "dependencies": [
                        {
                            "kind": "operation",
                            "id": "detection:" + identifier + ":COPY_ACTUAL_DETECTION_RUN_ID",
                        },
                        {"kind": "event", "event": "manual"},
                    ],
                },
                "complete_commit_result": {
                    "outcome": "complete",
                    "checkpoint": {
                        "result": {
                            "detection_run_id": "COPY_ACTUAL_DETECTION_RUN_ID",
                            "collection": fixture.collection,
                            "record_id": record.id,
                            "total": "COPY_ACTUAL_RESULT_TOTAL",
                        }
                    },
                },
            }
        )
        task = self.submit_task(identifier, "operation-wait", prompt)
        waiting = self.wait_task(identifier, task, waiting=True)
        detector = waiting["checkpoint"].get("detection_run_id")
        require(isinstance(detector, str) and bool(detector), "agent_detection_receipt_missing")
        require(
            self.r.ledger.meta("operation-wait:" + task["id"], False),
            "agent_operation_wait_not_observed",
        )
        require(
            self.r.ledger.meta("operation-wait-runs:" + task["id"], []) == [detector],
            "agent_operation_receipt_mismatch",
        )
        require(
            any(
                dep["kind"] == "event" and dep.get("event") == "manual"
                for dep in waiting["dependencies"]
            ),
            "agent_operation_event_barrier_missing",
        )

        def completed(value):
            require(value["status"] not in {"failed", "cancelled"}, "agent_detection_outcome")
            return value["status"] == "succeeded"

        self.r.wait(
            lambda: self.api.read(lambda c: c.vessel_detection.get_status(detector)),
            completed,
            code="agent_detection_deadline",
        )
        self.api.read(
            lambda c: c.agents.wake(
                identifier, idempotency_key=self.r.key("operation-release:" + task["id"])
            )
        )
        result = self.wait_task(identifier, task)
        output = result["checkpoint"].get("result", result["checkpoint"])
        require(isinstance(output, dict), "agent_detection_receipt_missing")
        detector = output.get("detection_run_id")
        require(isinstance(detector, str) and bool(detector), "agent_detection_receipt_missing")
        require(
            self.r.ledger.meta("operation-wait:" + task["id"], False),
            "agent_operation_wait_not_observed",
        )
        require(
            self.r.ledger.meta("operation-wait-runs:" + task["id"], []) == [detector],
            "agent_operation_receipt_mismatch",
        )
        run = self.api.read(lambda c: c.vessel_detection.get_status(detector))
        require(
            run["status"] == "succeeded"
            and run["source"] == {"collection": fixture.collection, "record_id": record.id},
            "agent_detection_outcome",
        )
        page = self.api.read(lambda c: c.vessel_detection.get_result(detector, limit=1))
        require(
            output.get("collection") == fixture.collection
            and output.get("record_id") == record.id
            and type(output.get("total")) is int
            and output["total"] == page["total"],
            "agent_detection_result",
        )
        self.r.ledger.track_resource("detection", detector, task["id"])
        self.r.ledger.resource_status("detection", detector, "terminal")
        return {
            "task_id": task["id"],
            "detection_run_id": detector,
            "wait_observed": True,
            "total": page["total"],
        }

    def batch(self, name, producers, consumers):
        key = "collaboration-batch:" + name
        saved = self.r.ledger.meta(key)
        if saved:
            return saved
        sources = [(f, r) for f in self.m.fixtures if f.collaboration for r in f.records]
        require(bool(sources), "collaboration_source_fixtures_missing")
        saved = {
            "name": name,
            "created_at": self.r.ledger.meta("created_at"),
            "producers": [],
            "consumers": [],
        }
        for i in range(producers):
            work = []
            for j in range(3):
                fixture, record = sources[(i * 3 + j) % len(sources)]
                work.append(
                    {
                        "artifact_id": stable_artifact_id(digest([self.r.run_id, name, i, j])),
                        "collection": fixture.collection,
                        "record_id": record.id,
                        "proof_value": secrets.randbelow(1000) + 1,
                    }
                )
            saved["producers"].append(
                {
                    "work": work,
                    "marker_id": stable_artifact_id(digest([self.r.run_id, name, "marker", i])),
                }
            )
        for i in range(consumers):
            saved["consumers"].append(
                {"assessment_id": stable_artifact_id(digest([self.r.run_id, name, "consumer", i]))}
            )
        self.r.ledger.save(key, saved)
        return saved

    def producer_prompt(self, batch, producer, *, work=None, marker=True):
        if work == [] and marker:
            identifier = producer["marker_id"]
            return json.dumps(
                {
                    "task": (
                        "This task publishes exactly one completion marker. Call agent_task_get "
                        "first. Then gkb_read marker_draft.artifact_id. If it is absent, replace "
                        "the draft summary and finding with a completion statement and call "
                        "gkb_publish(artifact=marker_draft), preserving its supplied artifact_id, "
                        "created_at, derived_from, tags and extensions. Publication is explicitly "
                        "requested. Exact-read the marker after publication. Fill the commit "
                        "checkpoint's content_hash from this marker's gkb_read result. Commit "
                        "agent_task_commit_result as the result argument after the marker exists; "
                        "do not use a source artifact's hash or invent publication success. "
                        "After the first successful commit, immediately send the final "
                        "assistant response 'Task committed.' without any further tools."
                    ),
                    "artifact_drafts": [],
                    "marker_draft": self.canonical_template(
                        batch,
                        identifier,
                        "producer",
                        derived_from=[w["artifact_id"] for w in producer["work"]],
                    ),
                    "agent_task_commit_result": {
                        "outcome": "complete",
                        "receipts": [],
                        "checkpoint": {
                            "result": {"marker_id": identifier, "produced_ids": []},
                            "publication_receipts": [
                                {
                                    "artifact_id": identifier,
                                    "content_hash": "REPLACE_WITH_ACTUAL_MARKER_HASH",
                                }
                            ],
                        },
                    },
                }
            )
        selected = producer["work"] if work is None else work
        templates = [
            self.canonical_template(
                batch,
                work["artifact_id"],
                "producer",
                measures={"proof_value": work["proof_value"]},
                evidence=[EvidenceRef("catalog://" + work["collection"] + "/" + work["record_id"])],
            )
            for work in selected
        ]
        return json.dumps(
            {
                "task": (
                    "After agent_task_get succeeds by itself, gkb_read each supplied "
                    "artifact ID. Retain any committed "
                    "record with matching proof and extension. Read catalog data and "
                    "publish only the supplied artifact_drafts that are still missing. "
                    "Read each work item with catalog_record(collection=work.collection, "
                    "record_id=work.record_id). Its artifact_id is a GKB output identity, "
                    "never a catalog source ID. No catalog scan or collection discovery is needed. "
                    "Publish one "
                    "canonical GKB observation per work item by calling your agent bridge "
                    "gkb_publish(artifact=draft). Supply the exact "
                    "artifact_id, creation time and proof_value measure, "
                    "source evidence pointing to catalog://collection/record_id, tags "
                    "and the deployment-test/collaboration extension. Include a factual "
                    "source-backed finding plus the explicitly synthetic proof_value. "
                    "Freeze the draft before publication; preserve identity on retries. "
                    "The host supplies source, run, scope and idempotency. "
                    "Use gkb_publish with "
                    "the supplied valid artifact_drafts: replace summary and finding "
                    "with catalog-backed prose; preserve identity, measures and extensions. "
                    "Retain already committed records. "
                    "After publications succeed, commit the durable task "
                    "using a NEW checkpoint for THIS task only. Never carry forward "
                    "receipts from a previous task or another producer. Before committing, "
                    "compare each receipt.artifact_id with this task's artifact_drafts: "
                    "the identity set must match exactly. Exact-read each current draft's "
                    "artifact_id and copy that result's content_hash into its receipt. "
                    "Commit the task "
                    "complete with actual publication_receipts in the checkpoint. "
                    "Publication is explicitly requested. Do not start "
                    "detection or embedding. After successful publication, pass "
                    "agent_task_commit_result as the tool's result argument, with "
                    "fill checkpoint.publication_receipts with artifact_id and content_hash "
                    "from each successful publish or exact read. Leave operation receipts empty. "
                    "After the first successful commit, immediately send the final assistant "
                    "response 'Task committed.' without any further tools."
                )
                + (
                    "After acquiring the task lease, gkb_read marker_draft.artifact_id. "
                    "Reuse a committed marker "
                    "with matching derived_from; publish marker_draft only if missing. "
                    if marker
                    else ""
                ),
                "project_id": self.collaboration_project,
                "created_at": batch["created_at"],
                "tags": ["deployment-test", self.r.run_id, batch["name"], "producer"],
                "artifact_drafts": templates,
                **(
                    {
                        "marker_draft": self.canonical_template(
                            batch,
                            producer["marker_id"],
                            "producer",
                            derived_from=[w["artifact_id"] for w in producer["work"]],
                        )
                    }
                    if marker
                    else {}
                ),
                "agent_task_commit_result": {
                    "outcome": "complete",
                    "checkpoint": {
                        "result": {
                            "produced_ids": [w["artifact_id"] for w in selected],
                            **({"marker_id": producer["marker_id"]} if marker else {}),
                        },
                        "publication_receipts": [
                            {
                                "artifact_id": identifier,
                                "content_hash": "REPLACE_WITH_ACTUAL_GKB_HASH",
                            }
                            for identifier in [
                                *[w["artifact_id"] for w in selected],
                                *([producer["marker_id"]] if marker else []),
                            ]
                        ],
                    },
                    "receipts": [],
                },
                **producer,
                "work": selected,
            }
        )

    def marker_query(self, batch):
        # A single lexical token matches only completion markers, including when
        # the project contains large detector reports or other collaboration batches.
        return "dtmarker" + digest([self.r.run_id, batch["name"]])[:24]

    def canonical_template(
        self, batch, identifier, role, *, measures=None, evidence=(), derived_from=()
    ):
        phase = (
            "complete"
            if role == "producer" and derived_from
            else ("finding" if role == "producer" else "assessment")
        )
        draft = ArtifactDraft(
            artifact_id=identifier,
            project_id=self.collaboration_project,
            kind="observation" if role == "producer" else "inference",
            title="Deployment collaboration " + batch["name"] + " " + role,
            summary="Replace with source-backed summary.",
            source=Source("deployment-test", "1"),
            confidence=1.0,
            finding="Replace with findings from your tool reads; proof measures are synthetic.",
            created_at=datetime.fromisoformat(batch["created_at"]),
            measures=measures or {},
            evidence=list(evidence),
            derived_from=list(derived_from),
            tags=[
                "deployment-test",
                self.r.run_id,
                batch["name"],
                role,
                role + "-" + phase,
                *([self.marker_query(batch)] if phase == "complete" else []),
            ],
            extensions={
                "deployment-test/collaboration": {
                    "run_id": self.r.run_id,
                    "batch": batch["name"],
                    "role": role,
                    "phase": phase,
                }
            },
        )
        artifact = draft.to_artifact()
        result = {
            **artifact.metadata,
            "finding": draft.finding,
            "limitations": ["Synthetic proof measures exercise collaboration."],
        }
        # The admitted agent bridge supplies authoritative source/run/scope fields.
        for field in ("source", "run", "project_id", "visibility"):
            result.pop(field, None)
        return result

    def consumer_prompt(self, batch, consumer, *, events):
        return json.dumps(
            {
                "task": (
                    "First call agent_task_get alone and wait for success. Then "
                    "discover completion markers in your GKB project using gkb_search "
                    "with text EXACTLY marker_query and limit=50. Do not broaden the query: "
                    "unrelated detector reports can contain very large Markdown payloads. "
                    "Exact-read "
                    "canonical Markdown: search snippets are not authoritative. Only "
                    "consume matching deployment-test/collaboration extension and producer "
                    "tags. Filter search metadata before exact reads, then exact-read "
                    "matching markers: "
                    "compare its extension's run_id, batch and role with the corresponding "
                    "required_producer_extension values. All three MUST match exactly. "
                    "Other batches already exist in this project and MUST be ignored, even "
                    "when search returns them. Zero current-batch markers means inputs are "
                    "incomplete; never complete using an earlier batch's records. Wait until all "
                    "producer markers exist and each marker's derived_from findings "
                    "can be read. A completion marker MUST have extension phase=complete "
                    "and tag producer-complete; ordinary phase=finding records do not count "
                    "as markers. Require exactly expected_producers distinct completion markers "
                    "and expected_sources_per_producer distinct finding references per marker. "
                    "Count source findings and sum their proof_value "
                    "measures. Publish one canonical assessment with the supplied "
                    "assessment_id, frozen creation time, measures source_count and "
                    "proof_sum, derived_from listing all source finding IDs, and "
                    "evidence entries with uri gkb://artifact/<source artifact_id> and "
                    "sha256 copied from that gkb_read result's content_hash. Catalog "
                    "inventory hashes belong to the producer's original asset evidence. "
                    "Exact-read every source artifact and use its canonical content hash "
                    "for this derived assessment. Commit complete with its publication receipt and "
                    "checkpoint.result.assessment_id. Publication is explicitly "
                    "requested. Call your agent bridge "
                    "gkb_publish(artifact=assessment_draft) with the supplied inference draft. "
                    "Fill measures, derived_from and evidence from exact GKB reads. "
                    "Replace BOTH summary and finding placeholders with source-backed "
                    "assessment prose; no literal 'Replace with' text may remain. "
                    "Preserve its extension and ID. The host supplies source, run, scope "
                    "and idempotency. With the lease acquired, gkb_read your assessment ID "
                    "and reuse a committed assessment. "
                    "Checkpoint publication_receipts contain artifact_id and content_hash. "
                    "Publication is explicitly "
                    "requested. Do not infer proof values, resubmit producer work or "
                    "publish partial assessments. Ignore consumer-derived records and "
                    "duplicate wakes. After successful publication pass "
                    "agent_task_commit_result as the tool's result argument; "
                    "fill checkpoint.publication_receipts from the confirmed publication. "
                    "Leave registered operation receipts empty. "
                )
                + (
                    (
                        "If inputs are incomplete, checkpoint and commit a wait outcome "
                        "using agent_task_wait_result as the tool result argument "
                        "with a knowledge-event dependency; do not poll or complete early."
                    )
                    if events
                    else (
                        "Perform bounded GKB search/read retries until "
                        "the complete batch is available."
                    )
                ),
                "project_id": self.collaboration_project,
                "run_id": self.r.run_id,
                "batch": batch["name"],
                "marker_query": self.marker_query(batch),
                "expected_producers": len(batch["producers"]),
                "expected_sources_per_producer": 3,
                "required_producer_extension": {
                    "run_id": self.r.run_id,
                    "batch": batch["name"],
                    "role": "producer",
                },
                "created_at": batch["created_at"],
                "assessment_id": consumer["assessment_id"],
                "tags": ["deployment-test", self.r.run_id, batch["name"], "consumer"],
                "assessment_draft": self.canonical_template(
                    batch,
                    consumer["assessment_id"],
                    "consumer",
                    measures={"source_count": 0, "proof_sum": 0},
                ),
                "canonical_evidence_entry_shape": {
                    "uri": "gkb://artifact/<artifact_id from gkb_read>",
                    "sha256": "<content_hash from that same gkb_read result>",
                    "role": "derived-source",
                },
                "agent_task_commit_result": {
                    "outcome": "complete",
                    "checkpoint": {
                        "result": {"assessment_id": consumer["assessment_id"]},
                        "publication_receipts": [
                            {
                                "artifact_id": consumer["assessment_id"],
                                "content_hash": "REPLACE_WITH_ACTUAL_GKB_HASH",
                            }
                        ],
                    },
                    "receipts": [],
                },
                **(
                    {
                        "agent_task_wait_result": {
                            "outcome": "wait",
                            "checkpoint": {"batch": batch["name"]},
                            "dependencies": [{"kind": "event", "event": "knowledge"}],
                        }
                    }
                    if events
                    else {}
                ),
            }
        )

    def verify_publication_receipts(self, task, expected):
        receipts = task["checkpoint"].get("publication_receipts", [])
        require(
            isinstance(receipts, list) and all(isinstance(r, dict) for r in receipts),
            "publication_checkpoint_receipts_missing",
        )
        require(
            len(receipts) == len(expected)
            and {r.get("artifact_id") for r in receipts} == set(expected),
            "publication_checkpoint_receipt_identity",
        )
        for receipt in receipts:
            artifact = self.api.client.gkb.get(receipt["artifact_id"])
            require(
                artifact is not None and artifact.content_hash == receipt.get("content_hash"),
                "publication_checkpoint_receipt_hash",
            )
        self.r.ledger.event(
            "publication_receipts",
            {
                "instance_id": task["instance_id"],
                "task_id": task["id"],
                "run_id": task.get("run_id"),
                "receipts": receipts,
            },
        )

    def verify_collaboration(self, batch):
        def verify_identity(artifact, role, phase):
            require(
                artifact.metadata.get("project_id") == self.collaboration_project
                and artifact.metadata.get("extensions", {}).get("deployment-test/collaboration")
                == {"run_id": self.r.run_id, "batch": batch["name"], "role": role, "phase": phase},
                "collaboration_batch_identity",
            )
            require("Replace with" not in artifact.markdown, "collaboration_placeholder_unfilled")

        artifacts = {}
        for producer in batch["producers"]:
            for work in producer["work"]:
                artifact = self.api.client.gkb.get(work["artifact_id"])
                require(
                    artifact is not None
                    and artifact.metadata["project_id"] == self.collaboration_project,
                    "producer_canonical_record_missing",
                )
                verify_identity(artifact, "producer", "finding")
                require(
                    measure(artifact, "proof_value") == work["proof_value"], "producer_proof_value"
                )
                require(
                    any(
                        e["uri"] == "catalog://" + work["collection"] + "/" + work["record_id"]
                        for e in artifact.metadata.get("evidence", [])
                    ),
                    "producer_source_evidence",
                )
                artifacts[artifact.artifact_id] = artifact
            marker = self.api.client.gkb.get(producer["marker_id"])
            require(
                marker is not None
                and set(marker.metadata.get("derived_from", []))
                == {w["artifact_id"] for w in producer["work"]},
                "producer_completion_marker",
            )
            verify_identity(marker, "producer", "complete")
        expected_sum = sum(w["proof_value"] for p in batch["producers"] for w in p["work"])
        for consumer in batch["consumers"]:
            assessment = self.api.client.gkb.get(consumer["assessment_id"])
            require(assessment is not None, "consumer_canonical_assessment_missing")
            verify_identity(assessment, "consumer", "assessment")
            require(
                set(assessment.metadata.get("derived_from", [])) == set(artifacts),
                "consumer_source_coverage",
            )
            require(
                measure(assessment, "source_count") == len(artifacts)
                and measure(assessment, "proof_sum") == expected_sum,
                "consumer_proof_result",
            )
            evidence = assessment.metadata.get("evidence", [])
            for identifier, artifact in artifacts.items():
                require(
                    any(
                        e["uri"] == public_artifact_uri(identifier)
                        and e.get("sha256", "").removeprefix("sha256:")
                        == artifact.content_hash.removeprefix("sha256:")
                        for e in evidence
                    ),
                    "consumer_source_hash",
                )
        discovered = paginate(
            lambda cursor: self.api.read(
                lambda c: c.gkb.catalog_page(
                    GkbBrowseRequest(
                        project_id=self.collaboration_project, cursor=cursor, limit=100
                    )
                )
            ),
            items="rows",
            identity="artifact_id",
            maximum=self.m.limits.max_publications,
        )
        matching = []
        for row in discovered:
            artifact = self.api.client.gkb.get(row["artifact_id"])
            require(artifact is not None, "collaboration_discovery_readback")
            if artifact.metadata.get("extensions", {}).get("deployment-test/collaboration", {}).get(
                "batch"
            ) == batch["name"] or batch["name"] in artifact.metadata.get("tags", []):
                matching.append(artifact.artifact_id)
        expected_ids = (
            set(artifacts)
            | {p["marker_id"] for p in batch["producers"]}
            | {c["assessment_id"] for c in batch["consumers"]}
        )
        require(
            set(matching) == expected_ids and len(matching) == len(expected_ids),
            "collaboration_duplicate_outcomes",
        )
        return {
            "producer_records": len(artifacts),
            "consumer_assessments": len(batch["consumers"]),
            "source_ids": sorted(artifacts),
            "source_hashes": {
                identifier: artifact.content_hash for identifier, artifact in artifacts.items()
            },
            "expected_proof_sum": expected_sum,
            "assessment_ids": [c["assessment_id"] for c in batch["consumers"]],
        }

    def collaboration(self, name, producers, consumers, *, on_producers_ready=None):
        batch = self.batch(name, producers, consumers)
        identifiers, consumer_tasks = [], []
        events = name != "search"
        started = time.monotonic()
        try:
            # Subscribers are created first; no producer finding or proof value enters their tasks.
            prompts = [
                (name + "-consumer-" + str(index), self.consumer_prompt(batch, c, events=events))
                for index, c in enumerate(batch["consumers"])
            ]
            consumer_ids = self.provision("consumer", prompts, identifiers, events=events)
            if events:
                tasks = self.collect(
                    [
                        self.r.pool.submit(self.submit_task, i, "consume", prompt)
                        for i, (_, prompt) in zip(consumer_ids, prompts, strict=True)
                    ]
                )
                waiting_tasks = self.collect(
                    [
                        self.r.pool.submit(
                            self.wait_task,
                            i,
                            task,
                            waiting=True,
                            required_marker_ids=[p["marker_id"] for p in batch["producers"]],
                        )
                        for i, task in zip(consumer_ids, tasks, strict=True)
                    ]
                )
                for waiting in waiting_tasks:
                    require(
                        any(
                            d["kind"] == "event" and d.get("event") == "knowledge"
                            for d in waiting["dependencies"]
                        ),
                        "consumer_knowledge_dependency",
                    )
                consumer_tasks = list(zip(consumer_ids, tasks, strict=True))
            else:
                consumer_tasks = [
                    (i, prompt) for i, (_, prompt) in zip(consumer_ids, prompts, strict=True)
                ]
            prompts = [
                (
                    name + "-producer-" + str(index),
                    json.dumps(
                        {
                            "mission": (
                                "Publish only the collaboration work supplied in each task input. "
                                "Each task is bounded and supplies its own typed commit result."
                            ),
                            "batch": batch["name"],
                            "test_run_id": self.r.run_id,
                            "publication_requested": True,
                        }
                    ),
                )
                for index in range(len(batch["producers"]))
            ]
            producer_ids = self.provision("producer", prompts, identifiers)
            producer_tasks = list(zip(producer_ids, batch["producers"], strict=True))

            def produce(pair):
                identifier, producer = pair
                results = []
                for index, work in enumerate(producer["work"]):
                    prompt = self.producer_prompt(batch, producer, work=[work], marker=False)
                    task = self.submit_task(identifier, "produce-" + str(index), prompt)
                    result = self.wait_task(identifier, task)
                    self.verify_publication_receipts(result, [work["artifact_id"]])
                    results.append(result)
                prompt = self.producer_prompt(batch, producer, work=[], marker=True)
                task = self.submit_task(identifier, "produce-marker", prompt)
                result = self.wait_task(identifier, task)
                self.verify_publication_receipts(result, [producer["marker_id"]])
                return [*results, result]

            if on_producers_ready is not None:
                on_producers_ready()
            groups = self.collect([self.r.pool.submit(produce, pair) for pair in producer_tasks])
            producer_results = [result for group in groups for result in group]
            published_at = time.monotonic()
            if not events:
                consumer_tasks = [
                    (identifier, self.submit_task(identifier, "consume", prompt))
                    for identifier, prompt in consumer_tasks
                ]
            consumer_results = self.collect(
                [self.r.pool.submit(self.wait_task, *pair) for pair in consumer_tasks]
            )
            require(
                len(set(identifiers)) == len(identifiers), "collaboration_instance_identity_reused"
            )
            conversations = [t.get("conversation_id") for t in producer_results + consumer_results]
            require(
                all(conversations) and len(set(conversations)) == len(conversations),
                "collaboration_conversation_identity_reused",
            )
            for result, consumer in zip(consumer_results, batch["consumers"], strict=True):
                self.verify_publication_receipts(result, [consumer["assessment_id"]])
            evidence = self.verify_collaboration(batch)
            if events:
                for identifier, _ in consumer_tasks:
                    deliveries = self.api.read(
                        lambda c, identifier=identifier: c.agents.wake_deliveries(identifier)
                    )["items"]
                    serialized = json.dumps(deliveries)
                    for source_id in evidence["source_ids"]:
                        require(source_id in serialized, "gkb_wake_source_delivery_missing")
                    self.api.read(
                        lambda c, identifier=identifier: c.agents.wake(
                            identifier, idempotency_key=self.r.key("duplicate-wake:" + identifier)
                        )
                    )
                    self.r.wait(
                        lambda identifier=identifier: self.api.read(
                            lambda c, identifier=identifier: c.agents.wake_history(identifier)
                        ),
                        lambda p: any(
                            w["cause"] == "manual" and w["outcome"] == "complete"
                            for w in p["items"]
                        ),
                        code="duplicate_wake_deadline",
                    )
                self.verify_collaboration(batch)
                # Frozen receipts also reject revisions under an existing artifact ID.
                for result in producer_results + consumer_results:
                    expected = [
                        receipt["artifact_id"]
                        for receipt in result["checkpoint"]["publication_receipts"]
                    ]
                    self.verify_publication_receipts(result, expected)
            producer_times = [
                datetime.fromisoformat(t)
                for result in producer_results
                for t in self.r.ledger.meta("model-calls:" + result["run_id"], {}).get(
                    "publication_times", []
                )
            ]
            consumer_times = [
                datetime.fromisoformat(t)
                for result in consumer_results
                for t in self.r.ledger.meta("model-calls:" + result["run_id"], {}).get(
                    "publication_times", []
                )
            ]
            reads = [
                datetime.fromisoformat(t)
                for result in consumer_results
                for t in self.r.ledger.meta("model-calls:" + result["run_id"], {}).get(
                    "gkb_read_times", []
                )
            ]
            discovery_seconds, consumption_seconds = None, None
            if producer_times:
                after_publication = [t for t in reads if t >= min(producer_times)]
                if after_publication:
                    discovery_seconds = (
                        min(after_publication) - min(producer_times)
                    ).total_seconds()
                if consumer_times:
                    consumption_seconds = (
                        max(consumer_times) - max(producer_times)
                    ).total_seconds()
                    require(consumption_seconds >= 0, "collaboration_span_clock_order")
            evidence.update(
                elapsed_seconds=time.monotonic() - started,
                producer_completion_to_consumer_completion_seconds=time.monotonic() - published_at,
                publication_to_discovery_seconds=discovery_seconds,
                publication_to_consumption_seconds=consumption_seconds,
                latency_basis="native_tool_spans" if producer_times else "unavailable",
                wake_mode=events,
                instance_ids=identifiers,
            )
            return evidence
        finally:
            self.stop_instances(identifiers)

    def assignment_sources(self, count, assignment):
        sources = [(f, r) for f in self.m.fixtures for r in f.records]
        if assignment == "disjoint":
            if len(sources) < count:
                raise Incomplete("disjoint_source_fixture_count")
            return sources[:count]
        return [sources[0]] * count

    def parallel_stage(self, name, count, assignment, waves):
        saved = self.r.ledger.meta("parallel-stage:" + name)
        if saved:
            require(
                count == 1 or saved["observed_peak"] >= 2, "parallel_execution_not_demonstrated"
            )
            if self.m.workload.require_target_concurrency and saved["observed_peak"] < count:
                raise Incomplete("parallel_stage_capacity_limited")
            return saved
        require(count <= self.m.limits.max_instances, "parallel_instance_budget")
        sources = self.assignment_sources(count, assignment)
        identifiers = []
        intervals = []
        provisioning_started = time.monotonic()
        try:
            batch_size = self.m.workload.startup_batch_size
            for start in range(0, count, batch_size):
                futures = [
                    self.r.pool.submit(
                        self.launch,
                        "worker",
                        name + "-" + str(i),
                        self.worker_mission(),
                        read_only=True,
                    )
                    for i in range(start, min(start + batch_size, count))
                ]
                # Own every successful create before surfacing a partial batch failure.
                group, errors = [], []
                for future in futures:
                    try:
                        identifier = future.result()
                        identifiers.append(identifier)
                        group.append(identifier)
                    except Exception as exc:
                        errors.append(exc)
                if errors:
                    raise errors[0]
                self.collect([self.r.pool.submit(self.ready, i) for i in group])
            startup_seconds = time.monotonic() - provisioning_started
            for wave in range(waves):
                tasks = []
                for index, identifier in enumerate(identifiers):
                    work_id = name + "-" + str(wave) + "-" + str(index)
                    prompt = self.worker_prompt(work_id, *sources[index])
                    tasks.append(self.r.pool.submit(self.submit_task, identifier, work_id, prompt))
                tasks = self.collect(tasks)
                completed = self.collect(
                    [
                        self.r.pool.submit(self.wait_task, i, t)
                        for i, t in zip(identifiers, tasks, strict=True)
                    ]
                )
                for index, task in enumerate(completed):
                    self.verify_worker(
                        task, name + "-" + str(wave) + "-" + str(index), *sources[index]
                    )
                    value = self.api.json("GET", "/v1/runs/" + path_id(task["run_id"]))
                    intervals.append({"instance_id": identifiers[index], **value})
                    self.verify_computation(task)
            peak = overlap(intervals)
            result = {
                "target": count,
                "observed_peak": peak,
                "tasks": len(intervals),
                "assignment": assignment,
                "capacity_limited": peak < count,
                "startup_batch_size": batch_size,
                "startup_seconds": startup_seconds,
                "intervals": [
                    {k: v.get(k) for k in ("instance_id", "id", "started_at", "completed_at")}
                    for v in intervals
                ],
            }
            self.r.ledger.save("parallel-stage:" + name, result)
            require(count == 1 or peak >= 2, "parallel_execution_not_demonstrated")
            if peak < count and self.m.workload.require_target_concurrency:
                raise Incomplete("parallel_stage_capacity_limited")
            return result
        finally:
            self.stop_instances(identifiers)

    def parallel(self, profile):
        assignments = (
            ("disjoint", "shared")
            if self.m.workload.assignment == "both"
            else (self.m.workload.assignment,)
        )
        results = []
        if profile == "parallel-soak":
            return self.soak()
        counts = (
            self.m.workload.concurrency
            if profile == "parallel-ramp"
            else (self.m.workload.burst_agents,)
        )
        for assignment in assignments:
            for count in counts:
                name = profile + "-" + assignment + "-" + str(count)
                self.r.progress(name, status="running", target=count)
                results.append(
                    self.parallel_stage(
                        name,
                        count,
                        assignment,
                        self.m.workload.waves if profile == "parallel-ramp" else 1,
                    )
                )
        return {
            "stages": results,
            "variant": self.m.workload.variant,
            "work": "catalog_reads_with_new_agent_invocations",
        }

    def soak(self):
        count = self.m.workload.soak_agents
        sources = self.assignment_sources(count, "shared")
        identifiers = []
        intervals = []
        provisioning_started = time.monotonic()
        try:
            identifiers = list(
                self.r.pool.map(
                    lambda i: self.launch(
                        "worker", "soak-" + str(i), self.worker_mission(), read_only=True
                    ),
                    range(count),
                )
            )
            list(self.r.pool.map(self.ready, identifiers))
            started = time.monotonic()
            startup_seconds = started - provisioning_started
            wave = 0
            while time.monotonic() - started < self.m.workload.soak_seconds:
                wave_start = time.monotonic()
                tasks = [
                    self.submit_task(
                        identifier,
                        "soak-" + str(wave),
                        self.worker_prompt("soak-" + str(wave) + "-" + str(i), *sources[i]),
                    )
                    for i, identifier in enumerate(identifiers)
                ]
                results = self.collect(
                    [
                        self.r.pool.submit(self.wait_task, i, t)
                        for i, t in zip(identifiers, tasks, strict=True)
                    ]
                )
                for i, task in enumerate(results):
                    self.verify_worker(task, "soak-" + str(wave) + "-" + str(i), *sources[i])
                    self.verify_computation(task)
                    intervals.append(
                        {
                            "instance_id": identifiers[i],
                            **self.api.json("GET", "/v1/runs/" + path_id(task["run_id"])),
                        }
                    )
                wave += 1
                remaining = min(
                    self.m.workload.task_interval_seconds - (time.monotonic() - wave_start),
                    self.m.workload.soak_seconds - (time.monotonic() - started),
                )
                if remaining > 0:
                    self.api.budget.stopped.wait(remaining)
            peak = overlap(intervals)
            require(peak >= 2, "soak_parallel_execution_not_demonstrated")
            return {
                "agents": count,
                "waves": wave,
                "observed_peak": peak,
                "elapsed_seconds": time.monotonic() - started,
                "startup_seconds": startup_seconds,
            }
        finally:
            self.stop_instances(identifiers)

    def mixed(self):
        from .scenarios import ServiceScenarios

        readers_done = threading.Event()
        reader_errors = []

        def reader():
            try:
                while not readers_done.is_set():
                    fixture, record = next(
                        (f, r) for f in self.m.fixtures for r in f.records if r.media
                    )
                    self.api.read(
                        lambda c, fixture=fixture, record=record: c.catalog.get_record(
                            fixture.collection, record.id
                        )
                    )
                    if record.media:
                        self.api.read(
                            lambda c, fixture=fixture, record=record: c.media.preview(
                                fixture.collection, record.id, max_width=128, asset=record.asset
                            )
                        )
                    readers_done.wait(self.m.limits.poll_seconds)
            except Exception as exc:
                reader_errors.append(exc)

        readers = [threading.Thread(target=reader) for _ in range(self.m.workload.reader_workers)]
        for thread in readers:
            thread.start()
        try:
            jobs = []
            services = ServiceScenarios(self.r)

            def start_jobs():
                if "embeddings" in self.m.scenarios and "embedding" in self.m.allowed_effects:
                    # A distinct logical job namespace makes its receipts independently recoverable.
                    fixture = next(
                        f
                        for f in self.m.fixtures
                        if f.collection_jobs and "record_text" in f.embedding_kinds
                    )
                    setup = self.m.setups["text"]
                    jobs.append(
                        (
                            "embedding",
                            self.r.pool.submit(
                                lambda: services.finish_job(
                                    services.embedding_job(
                                        "mixed-text",
                                        fixture,
                                        setup,
                                        "record_text",
                                        reembed=self.m.workload.variant == "computation",
                                    ),
                                    setup,
                                )
                            ),
                        )
                    )
                if "vessels" in self.m.scenarios and "detection" in self.m.allowed_effects:
                    jobs.append(
                        (
                            "detection",
                            self.r.pool.submit(lambda: services.vessels(namespace="mixed-vessel")),
                        )
                    )

            evidence = self.collaboration("mixed", 4, 4, on_producers_ready=start_jobs)
            service_results = [(kind, job.result()) for kind, job in jobs]
            producer_intervals = [
                event
                for event in self.r.ledger.events("agent_run")
                if self.r.ledger.meta("agent-label:" + event["instance_id"], "").startswith(
                    "mixed-producer-"
                )
            ]
            detection_overlap = [
                {
                    "run_id": run["run_id"],
                    "overlapped_producer_execution": any(
                        overlap(
                            [
                                {**run, "instance_id": "service"},
                                {**agent, "instance_id": "agent"},
                            ]
                        )
                        == 2
                        for agent in producer_intervals
                    ),
                }
                for kind, result in service_results
                if kind == "detection"
                for run in result["runs"]
            ]
            if any(kind == "detection" for kind, _ in jobs) and not any(
                item["overlapped_producer_execution"] for item in detection_overlap
            ):
                raise Incomplete("mixed_service_execution_overlap_not_observed")
            if reader_errors:
                raise reader_errors[0]
            return {
                **evidence,
                "reader_workers": len(readers),
                "service_start": "after_producers_ready",
                "detection_overlap": detection_overlap,
                "embedding_jobs_reembed": self.m.workload.variant == "computation",
                "embedding_jobs": sum(kind == "embedding" for kind, _ in jobs),
                "detection_batches": sum(kind == "detection" for kind, _ in jobs),
            }
        finally:
            readers_done.set()
            for thread in readers:
                thread.join(timeout=self.m.limits.request_timeout + 1)

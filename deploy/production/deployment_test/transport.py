# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded measured HTTP, audience-aware MCP and safe intent submission."""

from __future__ import annotations

import asyncio
import contextvars
import json
import os
import re
import sqlite3
import threading
import time
from collections import deque
from contextlib import asynccontextmanager, contextmanager
from urllib.parse import quote

import httpx

from geonemo.client import GeoNeMoClient
from geonemo.client.errors import ServicesClientError
from geonemo.packs.maritime.client.vessel_detection import VesselDetectionClient
from geonemo.reference.application.monitoring.client.agent_traces import AgentTracesClient
from geonemo.reference.application.monitoring.client.telemetry import TelemetryClient
from geonemo.reference.orchestration.agent_service.client.agent_execution import (
    AgentExecutionClient,
)
from geonemo.reference.orchestration.agent_service.client.inference import (
    AgentsClient,
    InferenceClient,
)

from .state import AbortRun, CheckFailed, Incomplete, digest

_monitor = contextvars.ContextVar("deployment_test_monitor", default=False)
_expected = contextvars.ContextVar("deployment_test_expected_error", default=False)
_cleanup = contextvars.ContextVar("deployment_test_cleanup", default=False)


def wire(value):
    if isinstance(getattr(value, "content", None), bytes):
        return value
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, (tuple, list)):
        return [wire(v) for v in value]
    return value


def path_id(value):
    return quote(value, safe="")


class DeploymentClient(GeoNeMoClient):
    """The toolkit client plus the optional parts' areas that the deployment test checks."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.inference = InferenceClient(transport=self.transport)
        self.agents = AgentsClient(transport=self.transport)
        self.agent_traces = AgentTracesClient(transport=self.transport)
        self.execution = AgentExecutionClient(transport=self.transport)
        self.telemetry = TelemetryClient(transport=self.transport)
        self.vessel_detection = VesselDetectionClient(transport=self.transport)


def route_name(path):
    parts = path.split("/")
    dynamic_after = {
        "agent-instances",
        "agent-definitions",
        "agents",
        "releases",
        "runs",
        "conversations",
        "corpora",
        "jobs",
        "sources",
        "spaces",
        "snapshots",
        "records",
        "collections",
        "artifacts",
        "errors",
        "events",
    }
    return "/".join(
        "{record_id}"
        if p.startswith("b64.")
        else "{id}"
        if i and parts[i - 1] in dynamic_after and p not in {"validate", "batch"}
        else p
        for i, p in enumerate(parts)
    )


class Budget:
    def __init__(self, manifest, ledger, *, clock=time.monotonic, sleep=time.sleep):
        self.limits, self.ledger = manifest.limits, ledger
        self.clock, self.sleep = clock, sleep
        self.started = clock()
        self.previous_elapsed = ledger.meta("elapsed_seconds", 0)
        self.deadline = self.started + max(0, self.limits.duration_seconds - self.previous_elapsed)
        self.mutex = threading.Lock()
        self.semaphore = threading.BoundedSemaphore(self.limits.http_workers)
        self.next_request = clock()
        self.count = ledger.meta("request_count", 0)
        self.bytes = ledger.meta("response_bytes", 0)
        self.recent = deque()
        self.stopped = threading.Event()
        self.stop_code = None
        self.stop_mutex = threading.Lock()

    @property
    def draining(self):
        return _cleanup.get()

    @draining.setter
    def draining(self, value):
        _cleanup.set(value)

    @contextmanager
    def cleanup(self):
        token = _cleanup.set(True)
        try:
            yield
        finally:
            _cleanup.reset(token)

    def check_limits(self):
        if self.draining:
            return
        if self.stopped.is_set():
            raise AbortRun(self.stop_code or "operational_stop")
        if self.clock() >= self.deadline:
            raise AbortRun("duration_budget")
        if self.count >= self.limits.max_requests:
            raise AbortRun("request_budget")

    def stop(self, code, **evidence):
        with self.stop_mutex:
            try:
                if self.stop_code is None:
                    self.stop_code = code
                    self.ledger.event("operational_stop", {"code": code, **evidence})
            finally:
                self.stopped.set()

    def reserve(self, reserved):
        with self.mutex:
            self.check_limits()
            self.count += 1
            delay = 0 if reserved else max(0, self.next_request - self.clock())
            if not reserved:
                self.next_request = (
                    max(self.next_request, self.clock()) + 1 / self.limits.requests_per_second
                )
            self.ledger.save("request_count", self.count)
            self.ledger.save(
                "elapsed_seconds", self.previous_elapsed + max(0, self.clock() - self.started)
            )
            return delay

    @contextmanager
    def admission(self):
        reserved = _monitor.get() or self.draining
        if not reserved:
            self.semaphore.acquire()
        try:
            delay = self.reserve(reserved)
            if delay:
                self.sleep(delay)
            yield
        finally:
            if not reserved:
                self.semaphore.release()

    @asynccontextmanager
    async def async_admission(self):
        reserved = _monitor.get() or self.draining
        if not reserved:
            # Cancellation while queued must not leave a background thread that
            # later acquires a permit without an owning response stream.
            while not self.semaphore.acquire(blocking=False):
                self.check_limits()
                await asyncio.sleep(0.01)
        try:
            delay = self.reserve(reserved)
            if delay:
                await asyncio.sleep(delay)
            yield
        finally:
            if not reserved:
                self.semaphore.release()

    def consume(self, size):
        with self.mutex:
            self.bytes += size
            self.ledger.save("response_bytes", self.bytes)
            if not self.draining and self.bytes > self.limits.max_bytes:
                self.stop("response_byte_budget", bytes=self.bytes, limit=self.limits.max_bytes)
                raise AbortRun("response_byte_budget")

    def checkpoint(self):
        with self.mutex:
            self.ledger.save(
                "elapsed_seconds", self.previous_elapsed + max(0, self.clock() - self.started)
            )

    def measured(self, operation, started, status, size, *, expected=False):
        now = self.clock()
        unexpected = not expected and (status is None or status == 429 or status >= 500)
        self.ledger.event(
            "request",
            {
                "operation": operation,
                "duration_ms": (now - started) * 1000,
                "status": status,
                "bytes": size,
                "expected_error": expected,
            },
        )
        with self.mutex:
            self.recent.append((now, unexpected))
            while self.recent and self.recent[0][0] < now - 60:
                self.recent.popleft()
            samples = len(self.recent)
            if (
                not self.draining
                and samples >= self.limits.error_min_samples
                and sum(v for _, v in self.recent) / samples > self.limits.error_fraction
            ):
                self.stop(
                    "http_error_rate",
                    samples=samples,
                    unexpected_failures=sum(v for _, v in self.recent),
                    error_fraction=self.limits.error_fraction,
                    window_seconds=60,
                )


class MeasuredStream(httpx.SyncByteStream):
    def __init__(self, response, budget, operation, started, expected, admission):
        self.response, self.budget = response, budget
        self.operation, self.started, self.expected = operation, started, expected
        self.size, self.recorded = 0, False
        self.admission = admission

    def __iter__(self):
        try:
            for chunk in self.response.stream:
                self.size += len(chunk)
                self.budget.consume(len(chunk))
                if self.size > self.budget.limits.max_response_bytes:
                    raise AbortRun("individual_response_byte_budget")
                yield chunk
        finally:
            self.record()

    def record(self):
        if not self.recorded:
            self.recorded = True
            self.budget.measured(
                self.operation,
                self.started,
                self.response.status_code,
                self.size,
                expected=self.expected,
            )

    def close(self):
        try:
            self.response.close()
            self.record()
        finally:
            if self.admission is not None:
                admission, self.admission = self.admission, None
                admission.__exit__(None, None, None)


class MeasuredTransport(httpx.BaseTransport):
    def __init__(self, inner, budget):
        self.inner, self.budget = inner, budget

    def handle_request(self, request):
        operation = request.method + " " + route_name(request.url.path)
        admission = self.budget.admission()
        admission.__enter__()
        started = self.budget.clock()
        try:
            response = self.inner.handle_request(request)
        except BaseException:
            try:
                self.budget.measured(operation, started, None, 0, expected=_expected.get())
            finally:
                admission.__exit__(None, None, None)
            raise
        try:
            return httpx.Response(
                response.status_code,
                headers=response.headers,
                extensions=response.extensions,
                stream=MeasuredStream(
                    response, self.budget, operation, started, _expected.get(), admission
                ),
            )
        except BaseException:
            response.close()
            admission.__exit__(None, None, None)
            raise

    def close(self):
        self.inner.close()


class API:
    def __init__(self, manifest, ledger, project, *, inner_factory=None):
        self.manifest, self.ledger, self.project = manifest, ledger, project
        self.budget = Budget(manifest, ledger)
        self.local = threading.local()
        self.clients = []
        self.clients_lock = threading.Lock()
        self.inner_factory = inner_factory or httpx.HTTPTransport

    @property
    def client(self):
        if not hasattr(self.local, "client"):
            token = os.environ.get(self.manifest.target.token_env)
            transport = MeasuredTransport(self.inner_factory(), self.budget)
            http = httpx.Client(transport=transport, follow_redirects=False)
            client = DeploymentClient(
                self.manifest.target.api_url,
                token=token,
                project_id=self.project,
                timeout=self.manifest.limits.request_timeout,
                client=http,
            )
            self.local.client = client
            with self.clients_lock:
                self.clients.append((client, http))
        return self.local.client

    def close(self):
        for client, http in self.clients:
            client.close()
            http.close()

    def json(
        self,
        method,
        path,
        body=None,
        *,
        key=None,
        params=None,
        monitor=False,
        expected=False,
        accepted_statuses=(),
    ):
        marker, error = _monitor.set(monitor), _expected.set(expected)
        try:
            return self.client.transport.request_json(
                method,
                path,
                dict,
                operation="deployment test",
                json=body,
                params=params,
                headers={"Idempotency-Key": key} if key else None,
                accepted_statuses=accepted_statuses,
            )
        finally:
            _monitor.reset(marker)
            _expected.reset(error)

    def read(self, function):
        for attempt in range(3):
            try:
                return wire(function(self.client))
            except ServicesClientError as exc:
                if not exc.retryable or attempt == 2:
                    raise
                self.ledger.event("retry", {"attempt": attempt + 1, "http_status": exc.status_code})
                self.budget.sleep(min(2**attempt, self.manifest.limits.poll_seconds))

    def submit(self, key, kind, body, function, *, idempotent=True, reconcile=None, resource=None):
        maximum = {
            "agent": self.manifest.limits.max_launches,
            "task": self.manifest.limits.max_tasks,
            "detection": self.manifest.limits.max_detection_jobs,
            "embedding": self.manifest.limits.max_embedding_jobs,
            "publication": self.manifest.limits.max_publications,
            "telemetry": self.manifest.limits.max_publications,
            "control": self.manifest.limits.max_requests,
        }[kind]
        with self.ledger.mutex:
            existing = self.ledger.operation(key)
            if kind == "agent" and existing is None:
                active = sum(r["kind"] == "agent" for r in self.ledger.resources(active_only=True))
                pending = self.ledger.db.execute(
                    "SELECT count(*) FROM operations WHERE kind='agent' "
                    "AND status IN ('pending','uncertain')"
                ).fetchone()[0]
                if active + pending >= self.manifest.limits.max_instances:
                    raise AbortRun("active_instance_budget")
            intent = self.ledger.intent(key, kind, body, maximum=maximum)
        if intent["status"] == "complete":
            return intent["response"]
        if existing and existing["status"] in {"pending", "uncertain"} and not idempotent:
            result = reconcile(intent) if reconcile else None
            if result is None:
                raise Incomplete("uncertain_create_" + kind)
        else:
            try:
                result = wire(function(key))
            except ServicesClientError as exc:
                if exc.status_code in {400, 401, 403, 404, 409, 413, 422} and (
                    existing is None or existing["status"] == "rejected"
                ):
                    self.ledger.rejected(key, exc.status_code)
                    raise
                self.ledger.uncertain(key)
                if idempotent and exc.retryable:
                    result = wire(self.read(lambda _: function(key)))
                elif reconcile:
                    result = reconcile(intent)
                    if result is None:
                        raise Incomplete("uncertain_create_" + kind) from None
                else:
                    raise
        identifier = resource(result) if resource else None
        self.ledger.receipt(key, result, resource_id=identifier)
        return result

    def stream_events(self, run_id, *, after=None, disconnect_after=None):
        path = "/v1/runs/" + path_id(run_id) + "/events"
        headers = {"Last-Event-ID": str(after)} if after is not None else None
        result, event_id = [], None
        with self.client.transport.stream(
            "GET", path, operation="deployment run events", headers=headers
        ) as response:
            for line in response.iter_lines():
                if line.startswith("id:"):
                    event_id = line[3:].strip()
                elif line.startswith("data:"):
                    value = json.loads(line[5:].strip())
                    result.append({"id": event_id, "value": value})
                    if disconnect_after and len(result) >= disconnect_after:
                        break
        return result

    def mcp(self, *, record=None):
        previous_requests = len(self.ledger.events("request"))
        try:
            return asyncio.run(self._mcp(record=record))
        except Exception as exc:
            if is_incomplete(exc) or isinstance(exc, CheckFailed):
                raise
            requests = [
                r
                for r in self.ledger.events("request")[previous_requests:]
                if r["operation"].endswith(" MCP")
            ]
            if requests and requests[-1]["status"] in {401, 403}:
                code = (
                    "mcp_authentication_required"
                    if requests[-1]["status"] == 401
                    else "mcp_scope_denied"
                )
                raise Incomplete(code) from None
            raise

    async def _mcp(self, *, record=None):
        from mcp import Client

        from .mcp_transport import authenticated

        endpoint = self.manifest.target.mcp_url
        if not endpoint:
            raise CheckFailed("mcp_endpoint_missing")
        token = os.environ.get(self.manifest.target.mcp_token_env)
        if not token:
            from geonemo.client.credentials import load_credentials

            token = load_credentials(endpoint).get("access_token")
        transport = authenticated(
            endpoint, token, self.budget, self.manifest.limits.request_timeout
        )
        started = time.monotonic()
        async with Client(
            transport, read_timeout_seconds=self.manifest.limits.request_timeout
        ) as client:
            resources = (await client.list_resources()).resources
            tools = (await client.list_tools()).tools
            if not resources or not tools:
                raise CheckFailed("empty_mcp_catalog")
            first = await client.read_resource(str(resources[0].uri))
            if not first.contents:
                raise CheckFailed("unreadable_skill_resource")
            names = sorted(t.name for t in tools)
            result = {"tools": names, "resources": len(resources)}
            if record:
                for name, args in (
                    ("catalog_list_collections", {}),
                    ("catalog_get_record", record),
                ):
                    reply = await client.call_tool(name, args)
                    if reply.is_error or not reply.structured_content:
                        raise CheckFailed("mcp_" + name)
                    if name == "catalog_get_record" and (
                        reply.structured_content.get("id") != record["record_id"]
                        or reply.structured_content.get("collection") != record["collection"]
                    ):
                        raise CheckFailed("mcp_record_identity")
        self.ledger.event(
            "mcp", {"operation": "catalog", "duration_ms": (time.monotonic() - started) * 1000}
        )
        return result


def public_error(exc):
    if isinstance(exc, BaseExceptionGroup):
        return public_error(exc.exceptions[0])
    if isinstance(exc, (CheckFailed, Incomplete)):
        code = str(exc)
        return code if re.fullmatch(r"[a-z][a-z0-9_:-]{0,160}", code) else "check_failed"
    if isinstance(exc, ServicesClientError):
        return "http_" + str(exc.status_code or "unavailable")
    if isinstance(exc, sqlite3.OperationalError):
        code = getattr(exc, "sqlite_errorcode", 0) & 0xFF
        return {
            sqlite3.SQLITE_BUSY: "journal_locked",
            sqlite3.SQLITE_LOCKED: "journal_locked",
            sqlite3.SQLITE_FULL: "journal_storage_exhausted",
            sqlite3.SQLITE_READONLY: "journal_readonly",
        }.get(code, "unexpected_OperationalError")
    return "unexpected_" + type(exc).__name__


def is_incomplete(exc):
    return (
        isinstance(exc, Incomplete)
        or (isinstance(exc, sqlite3.OperationalError) and public_error(exc).startswith("journal_"))
        or (isinstance(exc, BaseExceptionGroup) and any(is_incomplete(e) for e in exc.exceptions))
    )


def idempotency(run, name):
    return "deployment-test-" + digest([run, name])[:48]

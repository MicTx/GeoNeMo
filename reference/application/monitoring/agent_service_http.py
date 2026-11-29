# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Monitoring's reads of the agent service over HTTP (#96, decisions P117, P118).

This implements the reader port (``geonemo.core.agent_service_reader``) on the typed
client's transport, for a process where the agent service runs in another process. Each
method is one agent service API read and returns the port's models.

The reads authenticate with a read-only service credential (P94). ``agent_service_read_token``
is used when set; otherwise the process issues itself one from the shared access store, as
the agent-controller does for the event feeds (P93): named ``monitoring.<host name>``, so
two generations never replace each other's token, lasting a day, renewed at half its life
and once more when the API refuses it. Issuing deletes the names of earlier containers once
their credential has expired (decision P200).

Listing runs returns each run's trace relations too (``GET /v1/run-traces``). The reader
keeps them for a few seconds, so monitoring's per-run relation reads that follow a listing
do not each cost a request.
"""

from __future__ import annotations

import re
import socket
import threading
import time
from collections.abc import Callable
from datetime import datetime
from typing import Any
from urllib.parse import quote

from pydantic import BaseModel, ConfigDict, Field

from geonemo.client.agent_records import Agent, AgentDeployment, DeploymentLog, Run
from geonemo.client.agent_runs import AgentTraceContext, AgentTraceRelation
from geonemo.client.errors import (
    ServicesClientError,
    ServicesNotFoundError,
    ServicesValidationError,
)
from geonemo.client.transport import HttpTransport
from geonemo.core.agent_service_reader import AgentServiceUnavailableError
from geonemo.core.conflicts import RecordNotFoundError

LIFETIME_SECONDS = 86_400
# How long the relations a run listing returned stand in for a per-run read.
RELATIONS_SECONDS = 10.0
_RELATIONS_KEPT = 5_000
TIMEOUT_SECONDS = 30.0


def process_credential_name(hostname: str | None = None) -> str:
    """``monitoring.<host>``, within the service-name rules (1 to 64 of ``[A-Za-z0-9._-]``)."""
    host = re.sub(r"[^A-Za-z0-9._-]", "-", hostname or socket.gethostname()) or "host"
    return ("monitoring." + host)[:64]


class _Model(BaseModel):
    model_config = ConfigDict(extra="ignore")


class _Agents(_Model):
    items: list[Agent]


class _Deployments(_Model):
    items: list[AgentDeployment]


class _DeploymentPage(_Deployments):
    total: int = Field(ge=0)


class _Logs(_Model):
    items: list[DeploymentLog]


class _RunTrace(_Model):
    """``RunTrace``: the API's run fields, its trace identity and its relations."""

    run: dict[str, Any]
    trace_context: AgentTraceContext | None = None
    trace_root_span_id: str | None = None
    trace_relations: list[AgentTraceRelation] = Field(default_factory=list)


def _run_trace(payload: Any) -> _RunTrace:
    if not isinstance(payload, dict):
        raise ValueError("run trace must be an object")
    fields = {
        key: value
        for key, value in payload.items()
        if key not in {"trace_context", "trace_root_span_id", "trace_relations"}
    }
    return _RunTrace(
        run=fields,
        trace_context=payload.get("trace_context"),
        trace_root_span_id=payload.get("trace_root_span_id"),
        trace_relations=payload.get("trace_relations") or [],
    )


def _run(trace: _RunTrace) -> Run:
    return Run.model_validate(
        {
            **trace.run,
            "trace_context": trace.trace_context,
            "trace_root_span_id": trace.trace_root_span_id,
        }
    )


def _time(value: datetime | None) -> str | None:
    return value.isoformat() if value is not None else None


class HttpAgentServiceReader:
    """``AgentServiceReader`` over the agent service's HTTP API."""

    def __init__(
        self,
        endpoint: str,
        *,
        token: str | None = None,
        access: Callable[[], Any] | None = None,
        name: str | None = None,
        clock: Callable[[], float] = time.monotonic,
        transport_factory: Callable[[str, str], HttpTransport] | None = None,
    ) -> None:
        self._endpoint = endpoint
        self._token = token
        self._access = access
        self.name = name or process_credential_name()
        self._clock = clock
        self._factory = transport_factory or (
            lambda url, value: HttpTransport(url, token=value, timeout=TIMEOUT_SECONDS)
        )
        self._transport: HttpTransport | None = None
        self._retired: HttpTransport | None = None
        self._renew_at = 0.0
        # One issue at a time: a second would replace the first one's token.
        self._lock = threading.Lock()
        self._relations: dict[str, tuple[float, list[AgentTraceRelation]]] = {}
        self._relations_lock = threading.Lock()

    @property
    def available(self) -> bool:
        """Whether this process has a credential for the reads: its own setting, or the
        shared access store to issue one from."""
        if self._token is not None:
            return True
        return self._access is not None and self._access() is not None

    def close(self) -> None:
        with self._lock:
            for transport in (self._transport, self._retired):
                if transport is not None:
                    transport.close()
            self._transport = self._retired = None

    # The credential and the requests.

    def _current(self, refused: HttpTransport | None = None) -> HttpTransport:
        with self._lock:
            now = self._clock()
            if self._token is not None:
                if self._transport is None:
                    self._transport = self._factory(self._endpoint, self._token)
                return self._transport
            # A refused transport is replaced unless another read already replaced it.
            if self._transport is None or now >= self._renew_at or self._transport is refused:
                access = self._access() if self._access is not None else None
                if access is None:
                    raise AgentServiceUnavailableError(
                        "no credential for the agent service: the access store is unavailable"
                    )
                try:
                    issued = access.issue_service_token(self.name, lifetime=LIFETIME_SECONDS)
                except Exception as exc:  # the access store failed; the next read retries
                    raise AgentServiceUnavailableError(
                        "no credential for the agent service: the access store failed"
                    ) from exc
                # A read in progress may still use the replaced transport, so it closes at
                # the next renewal, half a credential's life later.
                if self._retired is not None:
                    self._retired.close()
                self._retired = self._transport
                self._transport = self._factory(self._endpoint, issued["token"])
                self._renew_at = now + LIFETIME_SECONDS / 2
            return self._transport

    def _get(
        self,
        path: str,
        response_type: Any,
        *,
        operation: str,
        params: dict[str, Any] | None = None,
        record: bool = False,
    ) -> Any:
        """GET ``path``. A 404 is a missing record for ``record`` reads; for collections it
        means the API has no agent service."""
        query = {key: value for key, value in (params or {}).items() if value is not None}
        transport = self._current()
        try:
            try:
                return transport.request_json(
                    "GET", path, response_type, operation=operation, params=query
                )
            except ServicesClientError as exc:
                if exc.status_code != 401 or self._token is not None:
                    raise
                transport = self._current(refused=transport)
                return transport.request_json(
                    "GET", path, response_type, operation=operation, params=query
                )
        except ServicesNotFoundError as exc:
            if record:
                raise RecordNotFoundError(f"{operation}: not found") from exc
            raise AgentServiceUnavailableError(f"{operation}: the agent service is absent") from exc
        except ServicesValidationError as exc:
            raise ValueError(f"{operation}: the agent service refused the request") from exc
        except ServicesClientError as exc:
            # Unreachable, failing, refusing the credential or answering out of contract.
            raise AgentServiceUnavailableError(
                f"{operation}: the agent service is unavailable"
            ) from exc

    # Trace relations a listing returned.

    def _remember(self, traces: list[_RunTrace]) -> None:
        expires = self._clock() + RELATIONS_SECONDS
        with self._relations_lock:
            if len(self._relations) + len(traces) > _RELATIONS_KEPT:
                now = self._clock()
                self._relations = {
                    key: value for key, value in self._relations.items() if value[0] > now
                }
                if len(self._relations) + len(traces) > _RELATIONS_KEPT:
                    self._relations.clear()
            for trace in traces:
                self._relations[trace.run["id"]] = (expires, list(trace.trace_relations))

    def _remembered(self, run_id: str) -> list[AgentTraceRelation] | None:
        with self._relations_lock:
            kept = self._relations.get(run_id)
            if kept is None or kept[0] <= self._clock():
                return None
            return list(kept[1])

    # The port's reads.

    def list_agents(self) -> list[Agent]:
        return self._get("/v1/agents", _Agents, operation="list agents").items

    def get_agent(self, agent_id: str) -> Agent:
        return self._get(
            "/v1/agents/" + quote(agent_id, safe=""), Agent, operation="get agent", record=True
        )

    def list_deployments(self, agent_id: str) -> list[AgentDeployment]:
        return self._get(
            f"/v1/agents/{quote(agent_id, safe='')}/deployments",
            _Deployments,
            operation="list agent deployments",
            record=True,
        ).items

    def list_all_deployments(
        self,
        *,
        agent_id: str | None = None,
        project_id: str | None = None,
        status: Any = None,
        from_time: datetime | None = None,
        to_time: datetime | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[AgentDeployment], int]:
        page = self._get(
            "/v1/deployments",
            _DeploymentPage,
            operation="list deployments",
            params={
                "agent_id": agent_id,
                "project_id": project_id,
                "status": getattr(status, "value", status),
                "from_time": _time(from_time),
                "to_time": _time(to_time),
                "limit": limit,
                "offset": offset,
            },
        )
        return page.items, page.total

    def deployment_logs(
        self, deployment_id: str, *, after_sequence: int = 0
    ) -> list[DeploymentLog]:
        return self._get(
            f"/v1/deployments/{quote(deployment_id, safe='')}/logs",
            _Logs,
            operation="read deployment logs",
            params={"after_sequence": after_sequence},
            record=True,
        ).items

    def list_runs(
        self,
        *,
        agent_id: str | None = None,
        agent_instance_id: str | None = None,
        release_id: str | None = None,
        conversation_id: str | None = None,
        workflow_execution_id: str | None = None,
        related_to_run_id: str | None = None,
        deployment_id: str | None = None,
        project_id: str | None = None,
        status: Any = None,
        from_time: datetime | None = None,
        to_time: datetime | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[Run], int]:
        page = self._get(
            "/v1/run-traces",
            dict[str, Any],
            operation="list run traces",
            params={
                "agent_id": agent_id,
                "agent_instance_id": agent_instance_id,
                "release_id": release_id,
                "conversation_id": conversation_id,
                "workflow_execution_id": workflow_execution_id,
                "related_to_run_id": related_to_run_id,
                "deployment_id": deployment_id,
                "project_id": project_id,
                "status": getattr(status, "value", status),
                "from_time": _time(from_time),
                "to_time": _time(to_time),
                "limit": limit,
                "offset": offset,
            },
        )
        try:
            traces = [_run_trace(item) for item in page["items"]]
            runs = [_run(trace) for trace in traces]
            total = int(page["total"])
        except (KeyError, TypeError, ValueError) as exc:
            raise AgentServiceUnavailableError("list run traces: invalid response") from exc
        self._remember(traces)
        return runs, total

    def _trace(self, run_id: str) -> _RunTrace:
        payload = self._get(
            "/v1/run-traces/" + quote(run_id, safe=""),
            dict[str, Any],
            operation="get run trace",
            record=True,
        )
        try:
            trace = _run_trace(payload)
            _run(trace)
        except (TypeError, ValueError) as exc:
            raise AgentServiceUnavailableError("get run trace: invalid response") from exc
        self._remember([trace])
        return trace

    def get_run(self, run_id: str) -> Run:
        return _run(self._trace(run_id))

    def run_trace_relations(self, run_id: str) -> list[AgentTraceRelation]:
        kept = self._remembered(run_id)
        if kept is not None:
            return kept
        return list(self._trace(run_id).trace_relations)


def attach(runtime: Any) -> None:
    """Read the agent service over HTTP where it runs in another process (the tools stage).

    The agent service runs elsewhere when this process is told its address
    (``api_service_endpoints``), when this process is monitoring's own API process, or when
    no part attached an in-process reader. Then monitoring reads at that address, or at
    the toolkit API's, which forwards the agent service's paths. Otherwise the agent part's
    in-process reader stays (the combined ``all`` role, development and tests).
    """
    settings = runtime.settings
    endpoint = (getattr(settings, "api_service_endpoints", None) or {}).get("agent-service")
    remote = endpoint is not None or getattr(settings, "api_role", "all") == "monitoring"
    if not remote and getattr(runtime, "agent_service_reader", None) is not None:
        return
    token = getattr(settings, "agent_service_read_token", None)
    runtime.agent_service_reader = HttpAgentServiceReader(
        endpoint or settings.services_api_endpoint,
        token=token.get_secret_value() if token is not None and token.get_secret_value() else None,
        access=lambda: getattr(runtime, "access", None),
    )


__all__ = [
    "LIFETIME_SECONDS",
    "HttpAgentServiceReader",
    "attach",
    "process_credential_name",
]

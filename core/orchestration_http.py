# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The orchestration port over the agent service's HTTP API (#95, decisions P210, P211).

Core attaches this as ``runtime.orchestration`` in a process that does not load the
agent service part but names its endpoint, such as the toolkit's API process. Each method
is one ``/v1/orchestration/`` operation, called at the agent service's own endpoint.

The calls authenticate with a service credential the process issues itself from the
shared access store, as the agent-controller and monitoring do (P93, P118): named
``toolkit.<host name>``, so two generations never replace each other's, lasting a day,
renewed at half its life and once more when the agent service refuses it. Besides
``services:read`` it carries ``toolkit:delegate``, which these operations require and only
an in-process issuer can grant (P211).
"""

from __future__ import annotations

import re
import socket
import threading
import time
from collections.abc import Callable
from typing import Any
from urllib.parse import quote

import httpx
from fastapi import HTTPException
from pydantic import TypeAdapter, ValidationError

from geonemo.client.errors import ServicesClientError
from geonemo.client.orchestration import (
    ConnectionResolution,
    ConnectionResolutionRequest,
    FreezePublicationRequest,
    FrozenPublication,
    OrchestrationCapabilities,
    OrchestrationUnavailableError,
    OrderedCapability,
    PageKey,
    PublicationReceiptRequest,
    RecordCallRequest,
    RecordedCall,
    ReplayedPage,
    SavePageRequest,
    WorkloadAdmission,
    WorkloadAssignment,
    WorkloadState,
)
from geonemo.client.transport import HttpTransport

from .conflicts import ConflictError

LIFETIME_SECONDS = 86_400
TIMEOUT_SECONDS = 30.0
# How long discovery uses the capabilities the agent service last reported.
CAPABILITIES_SECONDS = 30.0
_PREFIX = "/v1/orchestration"


def process_credential_name(hostname: str | None = None) -> str:
    """``toolkit.<host>``, within the service-name rules (1 to 64 of ``[A-Za-z0-9._-]``)."""
    host = re.sub(r"[^A-Za-z0-9._-]", "-", hostname or socket.gethostname()) or "host"
    return ("toolkit." + host)[:64]


def _segment(value: str) -> str:
    return quote(str(value), safe="")


def _detail(response: httpx.Response) -> Any:
    try:
        return response.json().get("detail")
    except (ValueError, AttributeError):
        return None


class HttpOrchestration:
    """``Orchestration`` over the agent service's ``/v1/orchestration/`` operations."""

    # It runs in another process, so discovery lists its capabilities (P216).
    remote = True

    def __init__(
        self,
        endpoint: str,
        *,
        access: Callable[[], Any],
        name: str | None = None,
        clock: Callable[[], float] = time.monotonic,
        transport_factory: Callable[[str, str], HttpTransport] | None = None,
    ) -> None:
        self.endpoint = endpoint.rstrip("/")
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
        self._capabilities: tuple[float, list[OrderedCapability]] | None = None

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
            if self._transport is None or now >= self._renew_at or self._transport is refused:
                access = self._access()
                if access is None:
                    raise OrchestrationUnavailableError(
                        "no credential for the agent service: the access store is unavailable"
                    )
                try:
                    issued = access.issue_service_token(
                        self.name, lifetime=LIFETIME_SECONDS, delegate=True
                    )
                except Exception as exc:  # the access store failed; the next call retries
                    raise OrchestrationUnavailableError(
                        "no credential for the agent service: the access store failed"
                    ) from exc
                # A call in progress may still use the replaced transport, so it closes at
                # the next renewal, half a credential's life later.
                if self._retired is not None:
                    self._retired.close()
                self._retired = self._transport
                self._transport = self._factory(self.endpoint, issued["token"])
                self._renew_at = now + LIFETIME_SECONDS / 2
            return self._transport

    def _request(
        self, method: str, path: str, *, operation: str, json: Any = None
    ) -> httpx.Response:
        """The response, with 404, 409 and 422 returned for the caller to read."""
        accepted = (404, 409, 422)
        transport = self._current()
        try:
            response = transport.request(
                method, path, operation=operation, json=json, accepted_statuses=(401, *accepted)
            )
            if response.status_code == 401:
                transport = self._current(refused=transport)
                response = transport.request(
                    method, path, operation=operation, json=json, accepted_statuses=accepted
                )
        except ServicesClientError as exc:
            # Unreachable, failing or refusing the credential.
            raise OrchestrationUnavailableError(
                f"{operation}: the agent service is unavailable"
            ) from exc
        return response

    def _call(
        self,
        method: str,
        path: str,
        response_type: Any,
        *,
        operation: str,
        json: Any = None,
        missing: bool = False,
    ) -> Any:
        response = self._request(method, path, operation=operation, json=json)
        if response.status_code == 404 and missing:
            return None
        if response.status_code == 409:
            raise ConflictError(str(_detail(response) or f"{operation} conflicts"))
        if response.status_code >= 400:
            raise OrchestrationUnavailableError(
                f"{operation}: the agent service refused the request (HTTP {response.status_code})"
            )
        try:
            return TypeAdapter(response_type).validate_python(response.json())
        except (ValueError, ValidationError) as exc:
            raise OrchestrationUnavailableError(
                f"{operation}: the agent service answered out of contract"
            ) from exc

    @staticmethod
    def _workload(deployment_id: str) -> str:
        return f"{_PREFIX}/workloads/{_segment(deployment_id)}"

    # The port.

    def admit(self, deployment_id: str, assignment: WorkloadAssignment) -> WorkloadAdmission | None:
        return self._call(
            "POST",
            self._workload(deployment_id) + "/admission",
            WorkloadAdmission,
            operation="admit workload request",
            json=assignment.model_dump(mode="json"),
            missing=True,
        )

    def workload(self, deployment_id: str) -> WorkloadState | None:
        return self._call(
            "GET",
            self._workload(deployment_id),
            WorkloadState,
            operation="read workload",
            missing=True,
        )

    def record_call(self, deployment_id: str, call: RecordCallRequest) -> str | None:
        recorded = self._call(
            "POST",
            self._workload(deployment_id) + "/calls",
            RecordedCall,
            operation="record durable call",
            json=call.model_dump(mode="json"),
            missing=True,
        )
        return recorded.identifier if recorded is not None else None

    def publication(self, deployment_id: str, key: str) -> FrozenPublication | None:
        return self._call(
            "GET",
            self._workload(deployment_id) + "/publications/" + _segment(key),
            FrozenPublication,
            operation="read frozen publication",
            missing=True,
        )

    def freeze_publication(
        self, deployment_id: str, key: str, publication: FreezePublicationRequest
    ) -> FrozenPublication:
        return self._call(
            "PUT",
            self._workload(deployment_id) + "/publications/" + _segment(key),
            FrozenPublication,
            operation="freeze publication",
            json=publication.model_dump(mode="json"),
        )

    def publication_committed(
        self, deployment_id: str, key: str, receipt: dict[str, Any]
    ) -> FrozenPublication:
        return self._call(
            "POST",
            self._workload(deployment_id) + "/publications/" + _segment(key) + "/receipt",
            FrozenPublication,
            operation="record publication receipt",
            json=PublicationReceiptRequest(receipt=receipt).model_dump(mode="json"),
        )

    def page(
        self, deployment_id: str, kind: str, activation_id: str, key: str
    ) -> ReplayedPage | None:
        return self._call(
            "POST",
            self._workload(deployment_id) + "/pages/lookup",
            ReplayedPage,
            operation="read replayed page",
            json=PageKey(kind=kind, activation_id=activation_id, key=key).model_dump(mode="json"),
            missing=True,
        )

    def save_page(
        self, deployment_id: str, kind: str, activation_id: str, key: str, page: Any
    ) -> ReplayedPage:
        return self._call(
            "POST",
            self._workload(deployment_id) + "/pages",
            ReplayedPage,
            operation="save replayed page",
            json=SavePageRequest(
                kind=kind, activation_id=activation_id, key=key, page=page
            ).model_dump(mode="json"),
        )

    def resolve_connection(
        self, connection_id: str, request: ConnectionResolutionRequest
    ) -> ConnectionResolution:
        operation = "resolve inference connection"
        response = self._request(
            "POST",
            f"{_PREFIX}/connections/{_segment(connection_id)}/resolution",
            operation=operation,
            json=request.model_dump(mode="json"),
        )
        if response.status_code in (404, 409, 422):
            # The connection service's own refusal, with its message.
            detail = _detail(response)
            raise HTTPException(
                response.status_code,
                detail if isinstance(detail, str) else "connection not found",
            )
        try:
            return ConnectionResolution.model_validate(response.json())
        except (ValueError, ValidationError) as exc:
            raise OrchestrationUnavailableError(
                f"{operation}: the agent service answered out of contract"
            ) from exc

    def capabilities(self) -> list[OrderedCapability]:
        """The capabilities last read, for 30 seconds; marked unavailable when unread."""
        now = self._clock()
        kept = self._capabilities
        if kept is not None and now < kept[0]:
            return kept[1]
        try:
            read = self._call(
                "GET",
                f"{_PREFIX}/capabilities",
                OrchestrationCapabilities,
                operation="read orchestration capabilities",
            ).items
        except (OrchestrationUnavailableError, ConflictError):
            # The agent service cannot answer: its pages are unavailable until it can.
            read = [
                item.model_copy(
                    update={"capability": item.capability.model_copy(update={"available": False})}
                )
                for item in (kept[1] if kept is not None else [])
            ]
            self._capabilities = (now + CAPABILITIES_SECONDS, read)
            return read
        self._capabilities = (now + CAPABILITIES_SECONDS, read)
        return read


def attach(runtime: Any) -> None:
    """Attach the HTTP port where no part attached one and the agent service runs elsewhere.

    Core calls this after the access service, so the credential can be issued.
    """
    if getattr(runtime, "orchestration", None) is not None:
        return
    endpoint = (getattr(runtime.settings, "api_service_endpoints", None) or {}).get("agent-service")
    if not endpoint:
        return
    runtime.orchestration = HttpOrchestration(
        endpoint, access=lambda: getattr(runtime, "access", None)
    )


__all__ = ["HttpOrchestration", "LIFETIME_SECONDS", "attach", "process_credential_name"]

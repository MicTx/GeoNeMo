# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Registered inference gateways and their protocol adapters (deployment configuration, R3).

The operator registers gateways in ``inference-gateways.yaml``; embeddings call them with a
service credential, and agent launches bind them. A user's own provider connections and
private gateways belong to the agent service (``agents/connections.py``). When its part is
loaded it sets ``InferenceGateways.connections``, and the connection calls go to it. Where
it runs in another process, ``OrchestrationConnections`` asks it through core's
orchestration port instead (decision P215).
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Protocol

import httpx
import yaml
from fastapi import HTTPException

# A gateway's registration and a model's public capabilities are the contract the agent
# service shares (decision P215); knowledge's readers keep importing them from here.
from geonemo.client.inference_gateways import MODEL_CAPABILITIES, Gateway, model_metadata


class GatewayAdapter(Protocol):
    """Protocol codecs and runtime settings; execution remains in the companion runtime.

    Streaming, tool and image encodings must be supported by the matching published
    runtime. Operator metadata can further restrict individual models/gateways.
    """

    supported_inputs: dict[str, bool]

    def headers(self, gateway: Gateway, credential: str) -> dict[str, str]: ...
    def models(self, gateway: Gateway, credential: str) -> list[str]: ...
    def discover_models(self, gateway: Gateway, credential: str) -> list[dict]: ...
    def runtime(self, gateway: Gateway, model_id: str) -> dict: ...


class OpenAICompatibleAdapter:
    supported_inputs = {
        "chat": True,
        "streaming": True,
        "tools": True,
        "images": True,
        "temperature": True,
    }

    def __init__(self, client=None):
        self.client = client

    def headers(self, gateway, credential):
        if gateway.authentication != "bearer":
            raise HTTPException(422, "gateway authentication adapter is unavailable")
        return {"Authorization": "Bearer " + credential}

    def models(self, gateway, credential):
        return [row["id"] for row in self.discover_models(gateway, credential)]

    def discover_models(self, gateway, credential):
        if gateway.models_path is None:
            raise HTTPException(409, "gateway requires an explicit model identifier")
        owned = self.client is None
        client = self.client or httpx.Client(timeout=120, follow_redirects=False)
        try:
            response = client.get(
                gateway.base_url.rstrip("/") + gateway.models_path,
                headers=self.headers(gateway, credential),
                follow_redirects=False,
            )
            if response.status_code in {401, 403}:
                raise HTTPException(422, "gateway rejected the credential")
            if 300 <= response.status_code < 400:
                raise HTTPException(502, "gateway redirects are not permitted")
            if response.status_code >= 400:
                raise HTTPException(502, "gateway model discovery failed")
            payload = response.json()
            found = {}
            for row in payload["data"]:
                if not isinstance(row, dict) or not isinstance(row.get("id"), str):
                    continue
                if not 0 < len(row["id"]) <= 256:
                    continue
                metadata = model_metadata(row)
                previous = found.setdefault(
                    metadata["id"], {"id": metadata["id"], "capabilities": {}}
                )
                # Conflicting duplicate rows must not advertise a denied capability.
                for name, value in metadata["capabilities"].items():
                    if previous["capabilities"].get(name) is not False:
                        previous["capabilities"][name] = value
            return [found[key] for key in sorted(found)]
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            raise HTTPException(502, "gateway model discovery unavailable") from exc
        finally:
            if owned:
                client.close()

    def runtime(self, gateway, model_id):
        return {
            "base_url": gateway.base_url.rstrip("/"),
            "provider": "openai-compatible",
            "model_id": model_id,
            "timeout_seconds": 120,
            "max_retries": 2,
            "input_encoding": {"streaming": "sse", "tools": "openai", "images": "openai"},
        }


class TritonV2Adapter(OpenAICompatibleAdapter):
    """Private tensor inference destinations, never an agent chat transport."""

    supported_inputs = dict.fromkeys(OpenAICompatibleAdapter.supported_inputs, False)

    def discover_models(self, gateway, credential):
        raise HTTPException(409, "Triton models are selected through configured embedding profiles")

    def runtime(self, gateway, model_id):
        raise HTTPException(422, "Triton gateways do not support agent chat")


def load_adapters() -> dict[str, Any]:
    """The gateway protocol adapters: the toolkit's own only.

    Installed packages are never loaded as plugins (design rule R4); a new protocol is a
    reviewed adapter here.
    """
    return {
        "openai-compatible": OpenAICompatibleAdapter(),
        "triton-v2": TritonV2Adapter(),
    }


class InferenceGateways:
    """The operator's registered gateways, for embeddings and agent launches."""

    def __init__(self, access, registry, adapters=None):
        self.access, self.store = access, access.store
        self.gateways = {g.id: g for g in registry}
        if len(self.gateways) != len(registry):
            raise ValueError("duplicate gateway identifiers")
        self.adapters = adapters or {
            "openai-compatible": OpenAICompatibleAdapter(),
            "triton-v2": TritonV2Adapter(),
        }
        for gateway in registry:
            if gateway.protocol not in self.adapters:
                raise ValueError("gateway adapter is not registered")
        # The agent service's user-owned connections, when its part is loaded.
        self.connections = None

    @classmethod
    def from_file(cls, access, path: Path):
        raw = yaml.safe_load(path.read_text())
        return cls(access, [Gateway.model_validate(g) for g in raw["gateways"]], load_adapters())

    def _connections(self):
        if self.connections is None:
            raise HTTPException(409, "provider connections are unavailable")
        return self.connections

    def gateway(self, identifier, principal=None):
        if identifier in self.gateways:
            return self.gateways[identifier]
        if self.connections is not None:
            return self.connections.gateway(identifier, principal)
        raise HTTPException(404, "gateway not found")

    def connection(self, principal, identifier, *, active=False):
        return self._connections().connection(principal, identifier, active=active)

    def snapshot_connection(self, principal, identifier):
        return self._connections().snapshot_connection(principal, identifier)

    def resolve_connection(self, principal, identifier, *, binding=None):
        return self._connections().resolve_connection(principal, identifier, binding=binding)

    def credential(self, row):
        """The current secret of a resolved user connection."""
        return self._connections().credential(row)


class OrchestrationConnections:
    """Users' connections through the orchestration port, for ``InferenceGateways``.

    Each call asks the agent service to resolve the connection for its owner
    (``POST /v1/orchestration/connections/{id}/resolution``), with the connection
    service's own checks, statuses and messages. The secret is asked for only when a
    caller reads it, against the binding it resolved, and is never kept (P215).
    """

    _KEPT = 1_024

    def __init__(self, gateways: InferenceGateways, port: Callable[[], Any]) -> None:
        self.registered = gateways
        self._port = port
        # Private gateways the last resolutions returned, by owner, for ``gateway``.
        self._private: dict[tuple[str, str], Gateway] = {}

    def _resolve(self, principal, identifier, *, active, binding=None, credential=False):
        from geonemo.client.orchestration import (
            ConnectionResolutionRequest,
            OrchestrationUnavailableError,
        )

        port = self._port()
        if port is None:
            raise HTTPException(409, "provider connections are unavailable")
        try:
            resolved = port.resolve_connection(
                identifier,
                ConnectionResolutionRequest(
                    owner_id=principal.user_id,
                    binding=binding,
                    active=active,
                    credential=credential,
                ),
            )
        except OrchestrationUnavailableError as exc:
            raise HTTPException(503, "provider connections are unavailable") from exc
        gateway = Gateway.model_validate(resolved.gateway)
        if gateway.id not in self.registered.gateways:
            if len(self._private) >= self._KEPT:
                self._private.clear()
            self._private[(principal.user_id, gateway.id)] = gateway
        return resolved, gateway

    def gateway(self, identifier, principal=None):
        if identifier in self.registered.gateways:
            return self.registered.gateways[identifier]
        private = self._private.get((principal.user_id, identifier)) if principal else None
        if private is None:
            raise HTTPException(404, "gateway not found")
        return private

    def connection(self, principal, identifier, *, active=False):
        return dict(self._resolve(principal, identifier, active=active)[0].connection)

    def snapshot_connection(self, principal, identifier):
        return dict(self._resolve(principal, identifier, active=True)[0].binding)

    def resolve_connection(self, principal, identifier, *, binding=None):
        resolved, gateway = self._resolve(principal, identifier, active=True, binding=binding)
        return {**resolved.connection, "binding": dict(resolved.binding)}, gateway

    def credential(self, row):
        """The secret of the connection revision ``resolve_connection`` returned."""
        owner = SimpleNamespace(user_id=row["owner_id"])
        resolved, _ = self._resolve(
            owner, row["id"], active=True, binding=row.get("binding"), credential=True
        )
        return resolved.credential


__all__ = [
    "MODEL_CAPABILITIES",
    "Gateway",
    "GatewayAdapter",
    "InferenceGateways",
    "OrchestrationConnections",
    "OpenAICompatibleAdapter",
    "TritonV2Adapter",
    "load_adapters",
    "model_metadata",
]

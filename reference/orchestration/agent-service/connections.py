# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""User-owned provider connections, private gateways and launch bindings (agent service).

The operator's registered gateways are the toolkit's (``inference_gateways.py``); this
service adds each user's own connections and attaches itself to them, so embeddings can use
a user's connection when the agent service part is loaded.
"""

from __future__ import annotations

import time
import uuid

from fastapi import HTTPException

from geonemo.client.inference_gateways import Gateway, model_metadata


class PlatformSecretStore:
    def __init__(self, sdk, workspace):
        self.sdk, self.workspace = sdk, workspace

    def put(self, name, value):
        try:
            self.sdk.secrets.create(
                name=name,
                value=value,
                description="Private GeoNeMo credential",
                workspace=self.workspace,
            )
        except Exception as exc:
            raise HTTPException(503, "credential storage unavailable") from exc
        return self.workspace + "/" + name

    def get(self, reference):
        workspace, name = reference.split("/", 1)
        try:
            return self.sdk.secrets.access(name, workspace=workspace).value
        except Exception as exc:
            raise HTTPException(503, "credential storage unavailable") from exc


class ConnectionService:
    """User-owned connections on the toolkit's registered gateways.

    ``attach`` binds it to knowledge's ``InferenceGateways`` of the same process; the
    service imports only the gateway contract (``geonemo.client.inference_gateways``).
    """

    @classmethod
    def attach(cls, gateways, secrets):
        """Add user-owned connections to the toolkit's registered gateways."""
        service = cls.__new__(cls)
        service._bind(gateways, secrets)
        return service

    def _bind(self, gateways, secrets):
        self.registered = gateways
        self.access, self.store, self.secrets = gateways.access, gateways.store, secrets
        self.gateways, self.adapters = gateways.gateways, gateways.adapters
        gateways.connections = self

    def credential(self, row):
        return self.secrets.get(row["secret_ref"])

    def gateway(self, identifier, principal=None):
        if identifier in self.gateways:
            return self.gateways[identifier]
        row = self.store.get("private_gateway", identifier)
        if not row or principal is None or row["owner_id"] != principal.user_id:
            raise HTTPException(404, "gateway not found")
        return Gateway.model_validate(row["gateway"])

    def gateway_metadata(self, principal):
        """Registered metadata and the caller's private destinations only."""
        result = [gateway.public() | {"custom": False} for gateway in self.gateways.values()]
        for row in self.store.list("private_gateway"):
            if row["owner_id"] == principal.user_id:
                gateway = Gateway.model_validate(row["gateway"])
                result.append(gateway.public() | {"custom": True, "base_url": gateway.base_url})
        return result

    def connection(self, principal, identifier, *, active=False):
        row = self.store.get("connection", identifier)
        if not row or row["owner_id"] != principal.user_id:
            raise HTTPException(404, "connection not found")
        gateway = self.gateway(row["gateway_id"], principal)
        if active and (row["disabled"] or row["gateway_revision"] != gateway.revision):
            raise HTTPException(409, "connection is disabled or requires reconnection")
        return row

    def public(self, row):
        gateway = self.gateways.get(row["gateway_id"])
        custom = gateway is None
        if custom:
            private = self.store.get("private_gateway", row["gateway_id"])
            if private and private["owner_id"] == row["owner_id"]:
                gateway = Gateway.model_validate(private["gateway"])
        return {k: row[k] for k in ("id", "name", "gateway_id", "revision", "disabled")} | {
            "requires_reconnection": gateway is None or row["gateway_revision"] != gateway.revision,
            "verified_at": row.get("verified_at"),
            "custom_gateway": custom,
            "gateway_name": gateway.name if gateway else None,
            "gateway_url": gateway.base_url if custom and gateway else None,
        }

    def create(self, principal, gateway_id, name, credential, *, custom_gateway=None):
        principal.require("connections:manage")
        if custom_gateway is not None:
            if gateway_id is not None:
                raise HTTPException(422, "choose a registered or private gateway")
            gateway = Gateway.model_validate(
                {**custom_gateway, "id": "private-" + uuid.uuid4().hex}
            )
            if gateway.protocol not in self.adapters or gateway.authentication != "bearer":
                raise HTTPException(422, "private gateway protocol or authentication unavailable")
            gateway_id = gateway.id
        else:
            gateway = self.gateway(gateway_id, principal)
        identifier = str(uuid.uuid4())
        reference = self.secrets.put("geonemo-inference-" + identifier + "-1", credential)
        row = {
            "id": identifier,
            "owner_id": principal.user_id,
            "name": name,
            "gateway_id": gateway_id,
            "gateway_revision": gateway.revision,
            "revision": 1,
            "secret_ref": reference,
            "disabled": False,
        }
        with self.store.transaction():
            if custom_gateway is not None:
                self.store.put(
                    "private_gateway",
                    gateway.id,
                    {"owner_id": principal.user_id, "gateway": gateway.model_dump()},
                )
            self.store.put("connection", identifier, row)
            self.store.put("connection_revision", identifier + ":1", row)
        return self.public(row)

    def gateway_for_connection(self, principal, identifier, *, active=True):
        row = self.connection(principal, identifier, active=active)
        return row, self.gateway(row["gateway_id"], principal)

    def snapshot_connection(self, principal, identifier):
        """Capture an authorized binding without a credential or secret reference."""
        row, gateway = self.gateway_for_connection(principal, identifier)
        return {
            "owner_id": principal.user_id,
            "connection_id": row["id"],
            "connection_revision": row["revision"],
            "gateway_id": gateway.id,
            "gateway_revision": gateway.revision,
        }

    def resolve_connection(self, principal, identifier, *, binding=None):
        """Authorize a provider call before its caller reads the current secret.

        Captured embedding work is invalidated by credential rotation, destination
        changes or disabling; a worker never silently substitutes a new credential.
        """
        row, gateway = self.gateway_for_connection(principal, identifier)
        if binding is not None:
            expected = {
                "owner_id": principal.user_id,
                "connection_id": row["id"],
                "connection_revision": row["revision"],
                "gateway_id": gateway.id,
                "gateway_revision": gateway.revision,
            }
            if any(binding.get(key) != value for key, value in expected.items()):
                raise HTTPException(409, "embedding connection binding requires renewal")
        return row, gateway

    def rotate(self, principal, identifier, credential):
        principal.require("connections:manage")
        with self.store.transaction():
            row = self.connection(principal, identifier)
            revision = row["revision"] + 1
            reference = self.secrets.put(f"geonemo-inference-{identifier}-{revision}", credential)
            row.update(
                revision=revision,
                secret_ref=reference,
                disabled=False,
                gateway_revision=self.gateway(row["gateway_id"], principal).revision,
                verified_at=None,
            )
            self.store.put("connection_revision", identifier + ":" + str(revision), row)
            self.store.put("connection", identifier, row)
            return self.public(row)

    def models(self, principal, identifier, *, refresh=False):
        return [
            model["id"] for model in self.model_metadata(principal, identifier, refresh=refresh)
        ]

    def model_metadata(self, principal, identifier, *, refresh=False):
        row = self.connection(principal, identifier, active=True)
        key = f"{principal.user_id}:{identifier}:{row['revision']}:{row['gateway_revision']}"
        cached = self.store.get("model_cache", key)
        gateway = self.gateway(row["gateway_id"], principal)
        if (
            not refresh
            and cached
            and cached.get("metadata_version") == 1
            and cached["expires_at"] > time.time()
        ):
            return [self._model_metadata(gateway, model) for model in cached["models"]]
        adapter = self.adapters[gateway.protocol]
        discover = getattr(adapter, "discover_models", adapter.models)
        models = [
            model_metadata(model)
            for model in discover(gateway, self.secrets.get(row["secret_ref"]))
        ]
        with self.store.transaction():
            current = self.connection(principal, identifier, active=True)
            if current["revision"] == row["revision"]:
                current["verified_at"] = time.time()
                self.store.put("connection", identifier, current)
            self.store.put(
                "model_cache",
                key,
                {"models": models, "metadata_version": 1, "expires_at": time.time() + 300},
            )
        return [self._model_metadata(gateway, model) for model in models]

    def _model_metadata(self, gateway, model):
        metadata = model_metadata(model)
        sources = [
            {
                name: False
                for name, value in self.adapters[gateway.protocol].supported_inputs.items()
                if value is False
            },
            gateway.capabilities,
            metadata["capabilities"],
            gateway.model_capabilities.get(metadata["id"], {}),
        ]
        metadata["capabilities"] = {
            name: value for source in sources for name, value in source.items()
        }
        # Neither registry metadata nor a model can relax a known transport denial.
        metadata["capabilities"].update(
            {name: False for source in sources for name, value in source.items() if value is False}
        )
        return model_metadata(metadata)

    def binding(self, principal, connection_id, model_id):
        principal.require("agents:control")
        row = self.connection(principal, connection_id, active=True)
        gateway = self.gateway(row["gateway_id"], principal)
        key = f"{principal.user_id}:{connection_id}:{row['revision']}:{row['gateway_revision']}"
        cached = self.store.get("model_cache", key) or {}
        model = next(
            (
                model
                for model in cached.get("models", [])
                if (model if isinstance(model, str) else model["id"]) == model_id
            ),
            model_id,
        )
        capabilities = self._model_metadata(gateway, model)["capabilities"]
        return {
            "connection_id": row["id"],
            "connection_revision": row["revision"],
            "gateway_id": gateway.id,
            "gateway_revision": gateway.revision,
            "secret_ref": row["secret_ref"],
            "capabilities": {
                **getattr(self.adapters[gateway.protocol], "supported_inputs", {}),
                **gateway.capabilities,
                **capabilities,
            },
            **self.adapters[gateway.protocol].runtime(gateway, model_id),
        }

    def workload(self, deployment, tools, *, publication=False):
        """Stable secret binding; generate once, retry safely and never persist raw tokens."""
        with self.store.transaction():
            existing = self.store.get("workload", deployment.id)
            if existing and not self.store.get("revoked_workload", deployment.id):
                return existing["secret_ref"]
            if existing:
                self.access.revoke(existing["credential_id"])
            self.store.delete("revoked_workload", deployment.id)
            scopes = ["services:read", "tools:execute"] + (["gkb:publish"] if publication else [])
            token, record = self.access.issue(
                deployment.owner_id,
                scopes,
                self.access.api_resource,
                lifetime=10 * 365 * 86400,
                kind="workload",
                deployment_id=deployment.id,
                grant={
                    "project_id": deployment.project_id,
                    "collections": deployment.collections,
                    "datasets": deployment.datasets,
                    "tools": tools,
                    "publication": publication,
                },
            )
            reference = self.secrets.put(
                # Platform names permit at most 63 characters. Removing UUID
                # separators preserves all deployment bits and leaves a 62-char
                # name, including the nonce needed when issuing a replacement.
                "geonemo-workload-" + deployment.id.replace("-", "") + "-" + uuid.uuid4().hex[:12],
                token,
            )
            self.store.put(
                "workload", deployment.id, {"secret_ref": reference, "credential_id": record["id"]}
            )
            return reference


# The name before the agent service split (P39).
InferenceService = ConnectionService

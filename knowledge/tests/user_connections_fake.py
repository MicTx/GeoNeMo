# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A toolkit fake of the user-owned provider connections that embeddings can use.

The toolkit's registered gateways (``InferenceGateways``) hand user connections to whatever
attaches as ``InferenceGateways.connections``; in a deployment that is the agent service's
connection service. The embedding tests use this fake so they run without that part. It
keeps the observable rules embeddings rely on: a connection belongs to its owner (404 for
anyone else), a disabled or out-of-date connection cannot be used (409), and a captured
binding must match the connection's current revision (409). The agent service's tests run
the same embedding tests against its real connection service.
"""

from __future__ import annotations

import uuid

from fastapi import HTTPException

from geonemo.knowledge.inference_gateways import InferenceGateways


class UserConnections:
    """User connections over the registered gateways, kept in the access store."""

    def __init__(self, access, secrets, registry, adapters=None):
        self.registered = InferenceGateways(access, registry, adapters)
        self.access, self.store, self.secrets = access, access.store, secrets
        self.gateways, self.adapters = self.registered.gateways, self.registered.adapters
        self.registered.connections = self

    def credential(self, row):
        return self.secrets.get(row["secret_ref"])

    def gateway(self, identifier, principal=None):
        if identifier not in self.gateways:
            raise HTTPException(404, "gateway not found")
        return self.gateways[identifier]

    def connection(self, principal, identifier, *, active=False):
        row = self.store.get("connection", identifier)
        if not row or row["owner_id"] != principal.user_id:
            raise HTTPException(404, "connection not found")
        gateway = self.gateway(row["gateway_id"], principal)
        if active and (row["disabled"] or row["gateway_revision"] != gateway.revision):
            raise HTTPException(409, "connection is disabled or requires reconnection")
        return row

    def snapshot_connection(self, principal, identifier):
        row = self.connection(principal, identifier, active=True)
        return {
            "owner_id": principal.user_id,
            "connection_id": row["id"],
            "connection_revision": row["revision"],
            "gateway_id": row["gateway_id"],
            "gateway_revision": self.gateway(row["gateway_id"]).revision,
        }

    def resolve_connection(self, principal, identifier, *, binding=None):
        row = self.connection(principal, identifier, active=True)
        gateway = self.gateway(row["gateway_id"], principal)
        current = self.snapshot_connection(principal, identifier)
        if binding is not None and any(binding.get(key) != current[key] for key in current):
            raise HTTPException(409, "embedding connection binding requires renewal")
        return row, gateway

    def create(self, principal, gateway_id, name, credential):
        principal.require("connections:manage")
        gateway = self.gateway(gateway_id, principal)
        identifier = str(uuid.uuid4())
        row = {
            "id": identifier,
            "owner_id": principal.user_id,
            "name": name,
            "gateway_id": gateway_id,
            "gateway_revision": gateway.revision,
            "revision": 1,
            "secret_ref": self.secrets.put(f"fake-connection-{identifier}-1", credential),
            "disabled": False,
        }
        self.store.put("connection", identifier, row)
        return {key: row[key] for key in ("id", "name", "gateway_id", "revision", "disabled")}

    def rotate(self, principal, identifier, credential):
        principal.require("connections:manage")
        row = self.connection(principal, identifier)
        revision = row["revision"] + 1
        row.update(
            revision=revision,
            secret_ref=self.secrets.put(f"fake-connection-{identifier}-{revision}", credential),
            disabled=False,
            gateway_revision=self.gateway(row["gateway_id"], principal).revision,
        )
        self.store.put("connection", identifier, row)
        return {key: row[key] for key in ("id", "name", "gateway_id", "revision", "disabled")}

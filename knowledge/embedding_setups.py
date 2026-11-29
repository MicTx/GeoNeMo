# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Named private model/connection references backed by existing access records."""

from uuid import uuid4

from fastapi import HTTPException

from geonemo.client.embedding import EmbeddingSelection, EmbeddingSetupWrite

KIND = "embedding_setup"


class EmbeddingSetups:
    def __init__(self, embedding):
        self.embedding, self.store = embedding, embedding.store

    def _owned(self, principal, identifier):
        row = self.store.get(KIND, identifier)
        if row is None or row["owner_id"] != principal.user_id:
            raise HTTPException(404, "embedding setup not found")
        return row

    def _public(self, principal, row):
        result = {key: value for key, value in row.items() if key != "owner_id"}
        try:
            profile = self.embedding.profile(row["embedding"]["profile_id"])
            if profile.space_id != row["embedding_space_id"]:
                raise HTTPException(409, "embedding model contract changed; edit this setup")
            self.embedding.snapshot(principal, row["embedding"])
            result.update(available=True, unavailable_reason=None)
        except HTTPException as exc:
            result.update(available=False, unavailable_reason=str(exc.detail))
        return result

    def _row(self, principal, body, identifier, *, admit=True):
        body = EmbeddingSetupWrite.model_validate(body)
        if admit:
            self.embedding.snapshot(principal, body.embedding)  # No credential read or inference.
        profile = self.embedding.profiles.get(body.embedding.profile_id)
        connection_name = gateway_name = None
        if body.embedding.connection_id:
            try:
                conn = self.embedding.inference.connection(principal, body.embedding.connection_id)
                connection_name = conn["name"]
                gateway_name = self.embedding.inference.gateway(conn["gateway_id"], principal).name
            except HTTPException:
                if admit:
                    raise
        elif profile and profile.gateway_id:
            try:
                gateway_name = self.embedding.inference.gateway(profile.gateway_id).name
            except HTTPException:
                if admit:
                    raise
        return {
            "id": identifier,
            "owner_id": principal.user_id,
            "name": body.name.strip(),
            "embedding": body.embedding.model_dump(),
            "embedding_space_id": profile.space_id if profile else None,
            "profile_name": profile.name if profile else body.embedding.profile_id,
            "dimension": profile.dimension if profile else None,
            "input_types": profile.input_types if profile else [],
            "connection_name": connection_name,
            "gateway_name": gateway_name,
            "editable": admit,
        }

    def list(self, principal):
        rows = [r for r in self.store.list(KIND) if r["owner_id"] == principal.user_id]
        default = self.store.get("embedding_default", principal.user_id)
        default_id = None
        if default:
            match = next(
                (
                    r
                    for r in rows
                    if r["id"] == default.get("setup_id") and r["embedding"] == default["embedding"]
                ),
                None,
            )
            match = match or next((r for r in rows if r["embedding"] == default["embedding"]), None)
            if match:
                default_id = match["id"]
            else:
                # Read compatibility: GET never writes, fetches keys, or invokes a provider.
                profile = self.embedding.profiles.get(default["embedding"]["profile_id"])
                name = profile.name if profile else default["embedding"]["profile_id"]
                row = self._row(
                    principal,
                    {"name": name, "embedding": default["embedding"]},
                    "saved-default",
                    admit=False,
                )
                row["name"] += " · " + (row["connection_name"] or "saved default")
                rows.append(row)
                default_id = row["id"]
        return {
            "items": [
                self._public(principal, r)
                for r in sorted(rows, key=lambda r: (r["name"].casefold(), r["id"]))
            ],
            "default_setup_id": default_id,
        }

    def save(self, principal, body, identifier=None):
        principal.require("tools:execute")
        with self.store.transaction():
            if identifier is not None:
                self._owned(principal, identifier)
            identifier = identifier or str(uuid4())
            row = self._row(principal, body, identifier)
            others = [
                r
                for r in self.store.list(KIND)
                if r["owner_id"] == principal.user_id and r["id"] != identifier
            ]
            if len(others) >= 64:
                raise HTTPException(409, "embedding setup limit reached")
            if any(r["name"].casefold() == row["name"].casefold() for r in others):
                raise HTTPException(409, "embedding setup name already exists")
            self.store.put(KIND, identifier, row)
            profile = self.embedding.profile(row["embedding"]["profile_id"])
            # Retain immutable read metadata if a setup is removed or a profile changes.
            self.store.put(
                "embedding_contract",
                principal.user_id + ":" + profile.space_id,
                {
                    "owner_id": principal.user_id,
                    "space_id": profile.space_id,
                    "id": profile.id,
                    "name": profile.name,
                    "dimension": profile.dimension,
                    "adapter": profile.adapter,
                    "distance": profile.distance,
                },
            )
            default = self.store.get("embedding_default", principal.user_id)
            if default and (
                default.get("setup_id") == identifier
                or (not default.get("setup_id") and default["embedding"] == row["embedding"])
            ):
                self.store.put(
                    "embedding_default",
                    principal.user_id,
                    {"embedding": row["embedding"], "setup_id": identifier},
                )
        return self._public(principal, row)

    def delete(self, principal, identifier):
        principal.require("tools:execute")
        with self.store.transaction():
            self._owned(principal, identifier)
            self.store.delete(KIND, identifier)
            default = self.store.get("embedding_default", principal.user_id)
            if default and default.get("setup_id") == identifier:
                self.store.delete("embedding_default", principal.user_id)
        return self.list(principal)

    def set_default(self, principal, identifier):
        principal.require("tools:execute")
        with self.store.transaction():
            row = self._owned(principal, identifier)
            public = self._public(principal, row)
            if not public["available"]:
                raise HTTPException(409, public["unavailable_reason"])
            self.store.put(
                "embedding_default",
                principal.user_id,
                {"embedding": row["embedding"], "setup_id": identifier},
            )
        return self.list(principal)

    def selection(self, principal, identifier):
        row = self._owned(principal, identifier)
        public = self._public(principal, row)
        if not public["available"]:
            raise HTTPException(409, public["unavailable_reason"])
        return EmbeddingSelection.model_validate(row["embedding"])

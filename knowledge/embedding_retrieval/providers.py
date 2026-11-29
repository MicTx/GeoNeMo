# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Use existing private connection admission with the common retrieval lifecycle."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar

from fastapi import HTTPException

from geonemo.core.access.security import Principal

from ..embedding_setups import EmbeddingSetups
from .contracts import RetrievalError, identity


class ProviderBindings:
    """Opaque durable grants; provider credentials are resolved only for encoding."""

    def __init__(self, embedding, profiles_by_space):
        self.embedding, self.store = embedding, embedding.store
        self.profiles_by_space = dict(profiles_by_space)
        self.setups = EmbeddingSetups(embedding)
        self._current = ContextVar("retrieval_provider_binding", default=None)
        self._job = ContextVar("retrieval_provider_job", default=None)
        self.validate_job = None

    def grant(self, principal, setup_id, space):
        principal.require("tools:execute")
        if principal.deployment_id:
            if setup_id != "deployment":
                raise RetrievalError("DISABLED_CAPABILITY", "workload setup is fixed at admission")
            binding = self._deployment_binding(principal)
            profile_id = binding["profile_id"]
        else:
            selection = self.setups.selection(principal, setup_id)
            binding = self.embedding.snapshot(principal, selection)
            profile_id = selection.profile_id
        if profile_id != self.profiles_by_space.get(space.id):
            raise RetrievalError("INCOMPATIBLE_SPACE", "execution setup selects a different model")
        profile = self.embedding.profile(profile_id)
        if (
            profile.dimension != space.dimension
            or profile.model_identity != space.model
            or profile.model_revision != space.weights_digest
        ):
            raise RetrievalError("INCOMPATIBLE_SPACE", "provider contract differs from the space")
        record = {
            "owner_id": principal.user_id,
            "space_id": space.id,
            "setup_id": setup_id,
            "binding": binding,
            "deployment_id": principal.deployment_id,
        }
        identifier = identity("execution", record)
        # Upsert of the same immutable binding does not re-enable a revoked grant.
        with self.store.transaction():
            if self.store.get("retrieval_execution", identifier) is None:
                self.store.put("retrieval_execution", identifier, record | {"enabled": True})
        return identifier

    def _deployment_binding(self, principal):
        # The orchestration part's workload bindings (core/workload_bindings.py, P139).
        bindings = getattr(self.embedding, "workload_bindings", None)
        if bindings is None or self.store.get("revoked_workload", principal.deployment_id):
            raise RetrievalError("DISABLED_CAPABILITY", "workload execution is unavailable")
        state, binding = bindings.embedding_binding(principal)
        if state == "unavailable":
            raise RetrievalError("DISABLED_CAPABILITY", "workload execution is unavailable")
        if state != "active":
            raise RetrievalError("DISABLED_CAPABILITY", "workload execution is inactive")
        if not binding:
            raise RetrievalError("DISABLED_CAPABILITY", "workload has no admitted embedding model")
        return binding

    @contextmanager
    def admission(self, grant_id, space_id, stage):
        row = self.store.get("retrieval_execution", grant_id)
        if not row or not row["enabled"] or row["space_id"] != space_id:
            raise RetrievalError("DISABLED_CAPABILITY", "execution grant is unavailable")
        token = None
        try:
            principal = Principal(
                row["owner_id"], frozenset({"tools:execute"}), row.get("deployment_id")
            )
            if principal.deployment_id and self._deployment_binding(principal) != row["binding"]:
                raise RetrievalError("DISABLED_CAPABILITY", "workload embedding binding changed")
            if stage == "encode":
                try:
                    selection = (
                        None
                        if principal.deployment_id
                        else self.setups.selection(principal, row["setup_id"])
                    )
                    bound = self.embedding.resolve(principal, selection, binding=row["binding"])
                except HTTPException:
                    raise RetrievalError(
                        "DISABLED_CAPABILITY", "provider binding requires renewed admission"
                    ) from None
                token = self._current.set((space_id, bound, grant_id))
            yield
        finally:
            if token is not None:
                self._current.reset(token)

    @contextmanager
    def job_admit(self, job, stage):
        request = job["request"]
        token = self._job.set(job)
        try:
            with self.admission(request["grant_id"], request["space_id"], stage):
                if self.validate_job is not None:
                    self.validate_job(job)
                with self._gpu_admission(job, stage):
                    yield
        finally:
            self._job.reset(token)

    @contextmanager
    def _gpu_admission(self, job, stage):
        request = job["request"]
        profile_id = self.profiles_by_space.get(request["space_id"])
        profile = self.embedding.profile(profile_id) if profile_id else None
        if stage == "encode" and profile and self.embedding.admits_gpu(profile):
            row = self.store.get("retrieval_execution", request["grant_id"])
            principal = Principal(
                row["owner_id"], frozenset({"tools:execute"}), row.get("deployment_id")
            )
            with self.embedding.gpu_admission(
                principal,
                adapter=profile.adapter,
                metadata={"corpus_id": job["corpus_id"], "job_id": job["id"]},
            ):
                yield
        else:
            yield

    def query_admit(self, grant_id, space, stage):
        return self.admission(grant_id, space.id, stage)

    def maintenance_admit(self, policy, space_id):
        grant_id = dict(policy.grants)[space_id]
        row = self.store.get("retrieval_execution", grant_id)
        if not row or row["owner_id"] != policy.owner_id:
            raise RetrievalError(
                "DISABLED_CAPABILITY", "maintenance execution owner is unavailable"
            )
        return self.admission(grant_id, space_id, "schedule")

    def bound(self, space):
        current = self._current.get()
        if current is None or current[0] != space.id:
            raise RetrievalError("DISABLED_CAPABILITY", "encoder requires invocation admission")
        job = self._job.get()
        if job is not None and self.validate_job is not None:
            self.validate_job(job)
        # A compatible preparation batch may require several provider calls.
        # Re-admit each one so stop/revocation is observed between calls.
        with self.admission(current[2], space.id, "encode"):
            return self._current.get()[1]

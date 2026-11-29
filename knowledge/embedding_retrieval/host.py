# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit reference composition: one API facade and one bounded worker loop."""

from __future__ import annotations

import logging
from functools import partial

from .contracts import RetrievalError, SourceRevision
from .lifecycle import Lifecycle
from .maintenance import Maintenance
from .pipeline import Budget, Pipeline
from .query import QueryEncoder
from .retrieval import Retriever
from .service import RetrievalService
from .worker import Worker

logger = logging.getLogger(__name__)
MAX_ENABLED_SPACES = 64


def _contracts(values):
    result = {value.id: value for value in values}
    if len(result) != len(values):
        raise ValueError("duplicate enabled contract")
    return result


class RetrievalHost:
    """Wire supplied adapters without discovery, implicit migrations or fallbacks.

    Construct the same host in API and worker processes with the same registry,
    artifact root and contracts. Only the worker process calls run(). Admission
    callbacks must revalidate private grants and resource leases on each call.
    """

    def __init__(
        self,
        registry,
        artifacts,
        index,
        sources,
        recipes,
        spaces,
        profiles,
        preparers,
        encoders,
        *,
        authorize,
        execution_grant,
        admit,
        query_admit,
        maintenance_admit,
        maintenance_policies=None,
        budget=Budget(),
        allow_vector_imports=False,
        allow_prepared_inputs=False,
        external_space_ids=(),
        execution_profiles=None,
    ):
        recipes, spaces, profiles = map(_contracts, (recipes, spaces, profiles))
        if not recipes or not spaces or not profiles or len(spaces) > MAX_ENABLED_SPACES:
            raise ValueError("host requires enabled recipes, profiles and one to 64 spaces")
        for space in spaces.values():
            recipe = recipes.get(space.preparation_id)
            if recipe is None or (
                space.id not in external_space_ids
                and (recipe.preparer not in preparers or space.id not in encoders)
            ):
                raise ValueError("enabled space requires its recipe, preparer and encoder")
        if any(set(profile.spaces) - spaces.keys() for profile in profiles.values()):
            raise ValueError("profile refers to a disabled space")
        self.policies = dict(maintenance_policies or {})
        if len(self.policies) > 64 or any(
            set(policy.space_ids) - spaces.keys() for policy in self.policies.values()
        ):
            raise ValueError("maintenance policies exceed the host's enabled contract")
        self.spaces, self.index = spaces, index
        self.lifecycle = Lifecycle(registry)
        reader = Retriever(self.lifecycle, sources, spaces, index)
        pipeline = Pipeline(
            self.lifecycle, sources, preparers, encoders, artifacts, index, admit=admit
        )
        self.service = RetrievalService(
            self.lifecycle,
            reader,
            recipes,
            spaces,
            profiles,
            authorize=authorize,
            execution_grant=execution_grant,
            query_encoder=QueryEncoder(recipes, preparers, encoders, admit=query_admit),
            artifacts=artifacts,
            allow_vector_imports=allow_vector_imports,
            allow_prepared_inputs=allow_prepared_inputs,
            encoding_spaces=set(encoders),
            execution_profiles=execution_profiles,
        )
        self.worker = Worker(pipeline, recipes, spaces, budget=budget)
        self.maintenance = Maintenance(
            self.lifecycle,
            spaces,
            admit=maintenance_admit,
            sources=sources,
            recipes=recipes,
            index=index,
        )

    def validate_job(self, job):
        """Recheck each provider sub-call without borrowing another job's grant."""
        source = SourceRevision(**job["request"]["source"])
        corpus_id = job["corpus_id"]
        with self.lifecycle.registry.transaction(corpus_id) as tx:
            self.lifecycle._fenced(tx, corpus_id, job["id"], job["epoch"])
            member = tx.get(corpus_id, "source", source.key)
        adapter = self.service.reader.sources.get(source.authority)
        if (
            not member
            or not member["eligible"]
            or member["revision_id"] != source.id
            or adapter is None
            or source.id not in adapter.eligible([source], historical=False)
        ):
            raise RetrievalError("STALE_SOURCE", "source changed or became inaccessible")

    def run_once(self, *, limit=32, build_indexes=True):
        """Bounded maintenance, dispatch and shared index construction, in that order."""
        if not 1 <= limit <= 256:
            raise ValueError("invalid host work limit")
        results = []

        def step(kind, identifier, operation):
            try:
                results.append({"kind": kind, "id": identifier, "result": operation()})
            except Exception as exc:
                code = exc.code if isinstance(exc, RetrievalError) else "EXECUTION_FAILED"
                # Never log exception text, source payloads or private bindings.
                logger.warning("retrieval host stage=%s code=%s", kind, code)
                results.append({"kind": kind, "id": identifier, "error": code})

        for corpus_id, policy in self.policies.items():
            step(
                "maintenance",
                corpus_id,
                partial(self.maintenance.run_once, corpus_id, policy, limit=limit),
            )
        # Discovery is durable and rotates across fixed and maintained corpora.
        # A failed policy cannot monopolize the first page after a worker restart.
        partition, corpus_limit = "__maintenance__", min(limit, 8)
        with self.lifecycle.registry.transaction(partition) as tx:
            cursor = tx.get(partition, "host", "cursor") or {"after": ""}
        corpora = self.lifecycle.registry.corpora(after=cursor["after"], limit=corpus_limit)
        for corpus in corpora:
            corpus_id = corpus["id"]
            if corpus["maintained"] and corpus["automatic"]:
                step(
                    "maintenance",
                    corpus_id,
                    partial(self.maintenance.run_corpus, corpus_id, limit=limit),
                )
            with self.lifecycle.registry.transaction(partition) as tx:
                tx.put(partition, "host", "cursor", {"after": corpus_id})
        if len(corpora) < corpus_limit:
            with self.lifecycle.registry.transaction(partition) as tx:
                tx.put(partition, "host", "cursor", {"after": ""})
        step("jobs", self.worker.id, lambda: self.worker.run_once(limit=limit))
        flush = getattr(self.index, "flush", None)
        if flush is not None and build_indexes:
            for space in self.spaces.values():
                step("index", space.id, partial(flush, space))
        return results

    def run(self, stop, *, interval_seconds=1, limit=32, build_indexes=True):
        """Run in a worker executable; stop is a threading.Event set by its signal handler."""
        if not 0.1 <= interval_seconds <= 60:
            raise ValueError("worker polling interval must be bounded")
        while not stop.is_set():
            self.run_once(limit=limit, build_indexes=build_indexes)
            stop.wait(interval_seconds)

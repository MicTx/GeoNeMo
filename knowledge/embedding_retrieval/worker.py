# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One bounded service-worker pass over durable jobs; no new workflow engine."""

from __future__ import annotations

import threading
from uuid import uuid4

from .contracts import RetrievalError
from .pipeline import Budget


class Worker:
    def __init__(self, pipeline, recipes, spaces, *, budget=Budget()):
        self.pipeline, self.recipes, self.spaces, self.budget = pipeline, recipes, spaces, budget
        self.id = "retrieval-" + uuid4().hex
        self._guard = threading.Lock()

    def run_once(self, *, limit=32):
        if not self._guard.acquire(blocking=False):
            raise RetrievalError("LEASE_HELD", "worker pass is already running")
        lifecycle = self.pipeline.lifecycle
        outcomes = []
        try:
            jobs = lifecycle.registry.runnable(now=lifecycle.clock(), limit=limit)
            for job in jobs:
                request = job["request"]
                recipe, space = (
                    self.recipes.get(request["recipe_id"]),
                    self.spaces.get(request["space_id"]),
                )
                if recipe is None or space is None:
                    # Claim first, so disabling a contract cannot pause a job
                    # already admitted by another live worker.
                    try:
                        lifecycle.claim(
                            job["corpus_id"], job["id"], self.id, seconds=self.budget.lease_seconds
                        )
                    except RetrievalError:
                        continue
                    lifecycle.worker_error(
                        job["corpus_id"], job["id"], self.id, "DISABLED_CAPABILITY"
                    )
                    outcomes.append({"job_id": job["id"], "state": "paused"})
                    continue
                try:
                    result = self.pipeline.run(
                        job["corpus_id"],
                        job["id"],
                        recipe,
                        space,
                        worker=self.id,
                        budget=self.budget,
                    )
                    outcomes.append({"job_id": job["id"], "state": result["state"]})
                except Exception as exc:
                    code = exc.code if isinstance(exc, RetrievalError) else "EXECUTION_FAILED"
                    lifecycle.worker_error(job["corpus_id"], job["id"], self.id, code)
                    outcomes.append({"job_id": job["id"], "error": code})
            return outcomes
        finally:
            self._guard.release()

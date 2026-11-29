# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fixed bounded execution; all external work occurs outside registry transactions."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from itertools import islice

from .contracts import ArtifactRef, Representation, RetrievalError, SourceRevision


def artifact_ref(value):
    representation = value["representation"]
    return ArtifactRef(
        **(
            value
            | {
                "representation": Representation(
                    **(
                        representation
                        | {
                            "source": SourceRevision(**representation["source"]),
                        }
                    )
                ),
            }
        )
    )


@dataclass(frozen=True)
class Budget:
    input_bytes: int = 8 * 1024 * 1024
    prepared_bytes: int = 16 * 1024 * 1024
    representations: int = 256
    lease_seconds: int = 60

    def __post_init__(self):
        if not (
            0 < self.input_bytes <= 64 * 1024 * 1024
            and 0 < self.prepared_bytes <= 64 * 1024 * 1024
            and 0 < self.representations <= 256
            and 0 < self.lease_seconds <= 3600
        ):
            raise ValueError("invalid worker budget")


class Pipeline:
    def __init__(self, lifecycle, sources, preparers, encoders, artifacts, index, *, admit):
        self.lifecycle, self.sources = lifecycle, sources
        self.preparers, self.encoders = preparers, encoders
        self.artifacts, self.index, self.admit = artifacts, index, admit

    def run(self, corpus_id, job_id, recipe, space, *, worker="reference", budget=Budget()):
        if recipe.id != space.preparation_id:
            raise RetrievalError("INCOMPATIBLE_SPACE", "recipe does not match embedding space")
        job = self.lifecycle.job(corpus_id, job_id)
        request = job["request"]
        if request["recipe_id"] != recipe.id or request["space_id"] != space.id:
            raise RetrievalError("INCOMPATIBLE_SPACE", "job's immutable contracts differ")
        job = self.lifecycle.claim(corpus_id, job_id, worker, seconds=budget.lease_seconds)
        if job["state"] != "running":
            return job
        epoch = job["epoch"]
        if "document" not in space.roles:
            raise RetrievalError("INCOMPATIBLE_SPACE", "space does not admit document encoding")
        source = SourceRevision(**request["source"])
        try:
            adapter = self.sources[source.authority]
        except KeyError as exc:
            raise RetrievalError(
                "DISABLED_CAPABILITY", "source authority is not registered"
            ) from exc

        def checkpoint(**kwargs):
            return self.lifecycle.checkpoint(
                corpus_id,
                job_id,
                epoch,
                seconds=budget.lease_seconds,
                **kwargs,
            )

        def current():
            if source.id not in self.lifecycle.eligible(
                corpus_id, [source]
            ) or source.id not in adapter.eligible([source], historical=False):
                raise RetrievalError("STALE_SOURCE", "source changed or became inaccessible")

        current()
        retained = job["receipts"].get("artifacts")
        if retained is not None:
            refs = tuple(artifact_ref(row) for row in retained)
            self.artifacts.read_many(refs, space)
        else:
            if source.media_type not in recipe.media_types:
                raise RetrievalError("INCOMPATIBLE_RECIPE", "source media type differs from recipe")
            try:
                encoder = self.encoders[space.id]
            except KeyError as exc:
                raise RetrievalError(
                    "DISABLED_CAPABILITY", "job extension is not registered"
                ) from exc
            with (
                self.admit(job, "prepare"),
                self.lifecycle.keepalive(corpus_id, job_id, epoch, seconds=budget.lease_seconds),
            ):
                inputs = self._prepare(request, source, recipe, adapter, budget, checkpoint)
                checkpoint(stage="prepared")
            current()
            with (
                self.admit(job, "encode"),
                self.lifecycle.keepalive(corpus_id, job_id, epoch, seconds=budget.lease_seconds),
            ):
                descriptor = getattr(encoder, "execution_descriptor", None)
                checkpoint(
                    receipts={
                        "inference_started": True,
                        "encoder_execution": descriptor()
                        if descriptor
                        else {"kind": "trusted-built-in"},
                    }
                )
                vectors = encoder.encode(inputs, space, role="document")
                if len(vectors) != len(inputs):
                    raise ValueError("encoder returned a different number of vectors")
                checkpoint(stage="embedded")
                refs = self.artifacts.write(inputs, vectors, space, attempt_id=job["attempt_id"])
        current()
        self.lifecycle.persist(corpus_id, job_id, epoch, refs, seconds=budget.lease_seconds)
        if request.get("target") == "originals":
            current()
            return self.lifecycle.complete_originals(corpus_id, job_id, epoch)
        # Retained external vectors do not borrow a model/provider execution grant.
        # The index adapter still admits GPU construction independently.
        admission = (
            nullcontext()
            if request.get("kind") == "external-vectors" and retained is not None
            else self.admit(job, "index")
        )
        with admission:
            checkpoint()
            with self.lifecycle.keepalive(corpus_id, job_id, epoch, seconds=budget.lease_seconds):
                generation = self.index.build(
                    corpus_id,
                    self.lifecycle.corpus(corpus_id)["revision"],
                    space,
                    refs,
                    self.artifacts,
                    job_id=job_id,
                )
                ready = self.index.ready(generation)
            if not ready:
                return self.lifecycle.defer_index(corpus_id, job_id, epoch)
            current()
            return self.lifecycle.publish(
                corpus_id,
                generation,
                job_id=job_id,
                epoch=epoch,
                artifacts=refs,
                expected=len(refs),
            )

    def _prepare(self, request, source, recipe, adapter, budget, checkpoint):
        if request.get("prepared") is not None:
            members = self.artifacts.read_prepared(
                request["prepared"],
                source,
                recipe,
                max_members=budget.representations,
                max_bytes=budget.prepared_bytes,
            )
        else:
            preparer = self.preparers.get(recipe.preparer)
            if preparer is None:
                raise RetrievalError("DISABLED_CAPABILITY", "preparation is not enabled")
            content = adapter.read(source, max_bytes=budget.input_bytes)
            if len(content) > budget.input_bytes:
                raise RetrievalError("BUDGET_EXHAUSTED", "source exceeded input byte budget")
            members = preparer.prepare(source, content, recipe)
        checkpoint(stage="resolved")
        inputs, size = [], 0
        for item in islice(members, budget.representations + 1):
            size += len(item.value)
            if size > budget.prepared_bytes or len(inputs) == budget.representations:
                raise RetrievalError("BUDGET_EXHAUSTED", "prepared batch exceeded budget")
            if (
                item.representation.source != source
                or item.representation.recipe_id != recipe.id
                or item.representation.schema != recipe.output_schema
            ):
                raise ValueError("preparer returned incompatible provenance or schema")
            inputs.append(item)
        if not inputs:
            raise RetrievalError("EMPTY_REPRESENTATION", "preparer produced no members")
        return inputs

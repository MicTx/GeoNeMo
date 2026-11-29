# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Corpus revisions, fenced job checkpoints and atomic serving publication."""

from __future__ import annotations

import json
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict
from uuid import uuid4

from .contracts import RetrievalError, SourceRevision, identity

TERMINAL = {"completed", "cancelled", "failed"}
STAGES = ("queued", "resolved", "prepared", "embedded", "persisted", "searchable", "completed")


def _dataset_origins(sources):
    result = set()
    for source in sources:
        if source.authority == "dataset":
            key = json.loads(source.source_id)
            if not isinstance(key, list) or len(key) != 2 or not isinstance(key[0], str):
                raise ValueError("dataset source must identify its dataset and fragment")
            result.add(key[0])
    return result


class Lifecycle:
    def __init__(self, registry, *, clock=time.time):
        self.registry, self.clock = registry, clock

    def create_corpus(self, corpus_id, *, maintained=False, automatic=False, sources=None):
        """Create a corpus, optionally capturing its initial membership atomically."""
        if not corpus_id or len(corpus_id) > 128 or (automatic and not maintained):
            raise ValueError("invalid corpus policy")
        record = {
            "id": corpus_id,
            "maintained": maintained,
            "automatic": automatic,
            "revision": 0,
            "source_watermark": None,
            "manifest_id": None,
            "counts": {"sources": 0},
            "inventory": {"retained_by_space": {}, "source_authorities": {}, "complete": True},
        }
        with self.registry.transaction(corpus_id) as tx:
            if tx.get(corpus_id, "corpus", corpus_id):
                raise RetrievalError("CONFLICT", "corpus already exists")
            tx.put(corpus_id, "corpus", corpus_id, record)
            tx.put(
                corpus_id,
                "dataset",
                "visibility",
                {"datasets": sorted(_dataset_origins(sources or ()))},
            )
            if sources is not None:
                record = self._reconcile(tx, corpus_id, sources, initial=True)
        return record

    def corpus(self, corpus_id):
        with self.registry.transaction(corpus_id) as tx:
            value = tx.get(corpus_id, "corpus", corpus_id)
        if value is None:
            raise RetrievalError("NOT_FOUND", "corpus does not exist")
        return value

    def reconcile(self, corpus_id, sources, *, revoked=(), watermark=None, initial=False):
        """Apply a bounded change page, including explicit deletions.

        The caller advances the source cursor only after this transaction commits.
        A full reconciliation scan supplies tombstones for missing prior members;
        absence from a single page is never treated as deletion.
        """
        with self.registry.transaction(corpus_id) as tx:
            return self._reconcile(
                tx, corpus_id, sources, revoked=revoked, watermark=watermark, initial=initial
            )

    def _reconcile(self, tx, corpus_id, sources, *, revoked=(), watermark=None, initial=False):
        if len(sources) + len(revoked) > 1000:
            raise ValueError("reconciliation page exceeds 1000 members")
        if len({s.key for s in sources}) != len(sources):
            raise ValueError("duplicate source in reconciliation page")
        if set(revoked) & {s.key for s in sources}:
            raise ValueError("source cannot be updated and revoked in the same page")
        corpus = tx.get(corpus_id, "corpus", corpus_id)
        if corpus is None:
            raise RetrievalError("NOT_FOUND", "corpus does not exist")
        if not corpus["maintained"] and (not initial or corpus["revision"]):
            raise RetrievalError("FIXED_CORPUS", "fixed membership cannot be changed")
        changes = []
        # Retain every dataset origin, including revoked/historical members.
        # A later membership change must never make retained private artifacts public.
        visibility = tx.get(corpus_id, "dataset", "visibility")
        if visibility is None:
            # A bounded page cannot prove the scope of retained historical data.
            # Only creation or an explicit authoritative inventory installs this ledger.
            raise RetrievalError(
                "INCOMPLETE_SNAPSHOT", "corpus visibility requires an authoritative inventory"
            )
        datasets = set(visibility["datasets"])
        if not _dataset_origins(sources) <= datasets:
            raise RetrievalError("FIXED_CORPUS", "dataset origins are fixed at corpus creation")
        for source in sources:
            old = tx.get(corpus_id, "source", source.key)
            value = {
                "source": asdict(source),
                "revision_id": source.id,
                "eligible": True,
                "membership_revision": corpus["revision"] + 1,
            }
            if old and old["eligible"] and old["source"] == value["source"]:
                continue
            if old is None or not old["eligible"]:
                corpus["counts"]["sources"] += 1
                if inventory := corpus.get("inventory"):
                    counts = inventory["source_authorities"]
                    counts[source.authority] = counts.get(source.authority, 0) + 1
            tx.put(corpus_id, "source", source.key, value)
            from .serving import membership_changed

            membership_changed(tx, corpus_id, old, value)
            changes.append(source.key)
        for key in revoked:
            old = tx.get(corpus_id, "source", key)
            if old and old["eligible"]:
                previous = dict(old)
                old["eligible"] = False
                corpus["counts"]["sources"] -= 1
                if inventory := corpus.get("inventory"):
                    counts = inventory["source_authorities"]
                    authority = old["source"]["authority"]
                    counts[authority] = counts.get(authority, 1) - 1
                tx.put(corpus_id, "source", key, old)
                from .serving import membership_changed

                membership_changed(tx, corpus_id, previous, old)
                changes.append(key)
        if changes:
            corpus["revision"] += 1
            for key in changes:
                event_id = identity("change", [corpus["revision"], key])
                tx.put(
                    corpus_id,
                    "outbox",
                    event_id,
                    {
                        "source_key": key,
                        "revision": corpus["revision"],
                        "state": "pending",
                        "automatic": corpus["automatic"],
                    },
                )
        if watermark is not None:
            corpus["source_watermark"] = watermark
        tx.put(corpus_id, "corpus", corpus_id, corpus)
        tx.put(corpus_id, "dataset", "visibility", visibility | {"datasets": sorted(datasets)})
        return corpus

    def _retain(self, tx, corpus_id, artifacts):
        """Count new originals atomically; legacy inventories remain explicitly unknown."""
        corpus = tx.get(corpus_id, "corpus", corpus_id)
        inventory = corpus.setdefault(
            "inventory", {"retained_by_space": {}, "source_authorities": {}, "complete": False}
        )
        counts = inventory["retained_by_space"]
        for ref in artifacts:
            if tx.get(corpus_id, "artifact", ref.id) is None:
                counts[ref.space_id] = counts.get(ref.space_id, 0) + 1
        tx.put(corpus_id, "corpus", corpus_id, corpus)

    def eligible(self, corpus_id, sources, *, historical=False):
        with self.registry.transaction(corpus_id) as tx:
            result = set()
            for source in sources:
                row = tx.get(corpus_id, "source", source.key)
                if row and row["eligible"] and (historical or row["revision_id"] == source.id):
                    result.add(source.id)
            return result

    def submit(
        self,
        corpus_id,
        *,
        source: SourceRevision,
        recipe_id,
        space_id,
        grant_id,
        idempotency_key,
        owner_id="offline-reference",
        prepared=None,
        maintenance=False,
        maintenance_version=None,
        target="searchable",
    ):
        if not all((recipe_id, space_id, grant_id, idempotency_key)):
            raise ValueError("job requires recipe, space, execution grant and idempotency key")
        if target not in {"searchable", "originals"}:
            raise ValueError("invalid job target")
        request = {
            "source": asdict(source),
            "recipe_id": recipe_id,
            "space_id": space_id,
            "grant_id": grant_id,
            "owner_id": owner_id,
        }
        # Preserve the immutable intent of existing jobs with the default target.
        if target != "searchable":
            request["target"] = target
        if prepared is not None:
            request["prepared"] = dict(prepared)
        if maintenance:
            request["kind"] = "maintenance"
        if maintenance_version is not None:
            request["maintenance_version"] = maintenance_version
        with self.registry.transaction(corpus_id) as tx:
            member = tx.get(corpus_id, "source", source.key)
            if not member or not member["eligible"] or member["revision_id"] != source.id:
                raise RetrievalError("STALE_SOURCE", "source is not current corpus membership")
            if maintenance_version is not None:
                request["membership_revision"] = member.get("membership_revision", 0)
            key = identity("request", [corpus_id, idempotency_key])
            previous = tx.get(corpus_id, "job", key)
            if previous:
                if previous["request"] != request:
                    raise RetrievalError("CONFLICT", "idempotency key has different intent")
                return previous
            pointer = None
            prior = None
            if maintenance_version is not None:
                from .policies import policy_check

                policy_check(tx, corpus_id, {"request": request})
                pointer = identity("automatic_execution", [owner_id, source.id, space_id])
                selected = tx.get(corpus_id, "maintenance_execution", pointer)
                prior = tx.get(corpus_id, "job", selected["job_id"]) if selected else None
                if (
                    prior
                    and prior["receipts"].get("inference_started")
                    and not prior["receipts"].get("artifacts")
                ):
                    raise RetrievalError(
                        "AMBIGUOUS_PROVIDER_OUTCOME", "explicit new attempt required"
                    )
            job = {
                "id": key,
                "corpus_id": corpus_id,
                "request": request,
                "state": "queued",
                "stage": "queued",
                "epoch": 0,
                "lease_until": 0,
                "worker": None,
                "attempt_id": None,
                "receipts": {},
                "error": None,
                "last_dispatched": 0,
                "next_attempt_at": 0,
            }
            if prior and prior["receipts"].get("artifacts"):
                # Reinstating the same immutable source/space may rebuild a
                # retired projection using retained originals, without encoding.
                job["receipts"]["artifacts"] = prior["receipts"]["artifacts"]
                job["attempt_id"] = prior["attempt_id"]
                job["stage"] = "persisted"
            corpus = tx.get(corpus_id, "corpus", corpus_id)
            inventory = corpus.setdefault(
                "inventory", {"retained_by_space": {}, "source_authorities": {}, "complete": False}
            )
            configured = set(inventory.get("configured_spaces", [])) | {space_id}
            inventory["configured_spaces"] = sorted(configured)
            tx.put(corpus_id, "corpus", corpus_id, corpus)
            tx.put(corpus_id, "job", key, job)
            if pointer is not None:
                tx.put(corpus_id, "maintenance_execution", pointer, {"job_id": key})
        return job

    def job(self, corpus_id, job_id):
        with self.registry.transaction(corpus_id) as tx:
            job = tx.get(corpus_id, "job", job_id)
        if job is None:
            raise RetrievalError("NOT_FOUND", "job does not exist")
        return job

    def import_artifacts(self, corpus_id, source, space, artifacts, *, owner_id, intent, key):
        """Atomically register supplied originals and queue their ordinary index work."""
        if (
            not 1 <= len(artifacts) <= 256
            or len({ref.id for ref in artifacts}) != len(artifacts)
            or any(
                ref.representation.source != source
                or ref.representation.recipe_id != space.preparation_id
                or ref.space_id != space.id
                for ref in artifacts
            )
        ):
            raise ValueError("imported artifacts differ from their source or space")
        request = {
            "kind": "external-vectors",
            "source": asdict(source),
            "space_id": space.id,
            "recipe_id": space.preparation_id,
            "owner_id": owner_id,
            "grant_id": None,
            "intent": intent,
        }
        job_id = identity("request", [corpus_id, key])
        with self.registry.transaction(corpus_id) as tx:
            member = tx.get(corpus_id, "source", source.key)
            if not member or not member["eligible"] or member["revision_id"] != source.id:
                raise RetrievalError("STALE_SOURCE", "source changed before import registration")
            previous = tx.get(corpus_id, "job", job_id)
            if previous is not None:
                if previous["request"] != request:
                    raise RetrievalError("CONFLICT", "idempotency key has different intent")
                return previous
            receipts = [asdict(ref) for ref in artifacts]
            self._retain(tx, corpus_id, artifacts)
            for ref, receipt in zip(artifacts, receipts, strict=True):
                tx.put(corpus_id, "artifact", ref.id, receipt)
            job = {
                "id": job_id,
                "corpus_id": corpus_id,
                "request": request,
                "state": "queued",
                "stage": "persisted",
                "epoch": 0,
                "lease_until": 0,
                "worker": None,
                "attempt_id": artifacts[0].attempt_id,
                "receipts": {"artifacts": receipts, "producer": intent},
                "error": None,
                "last_dispatched": 0,
                "next_attempt_at": 0,
            }
            tx.put(corpus_id, "job", job_id, job)
        return job

    def claim(self, corpus_id, job_id, worker, *, seconds=60):
        if not worker or not 0 < seconds <= 3600:
            raise ValueError("worker and bounded lease duration required")
        with self.registry.transaction(corpus_id) as tx:
            job = tx.get(corpus_id, "job", job_id)
            if job is None:
                raise RetrievalError("NOT_FOUND", "job does not exist")
            if job["state"] not in {"queued", "running"}:
                raise RetrievalError("NOT_RUNNABLE", "job is not runnable")
            if job["state"] == "running" and job["lease_until"] > self.clock():
                raise RetrievalError("LEASE_HELD", "job is already leased")
            # An encoder invocation without a durable completion receipt is not
            # automatically repeated after a crash or expired lease.
            if job["receipts"].get("inference_started") and not job["receipts"].get("artifacts"):
                job.update(state="paused", error="AMBIGUOUS_PROVIDER_OUTCOME")
                tx.put(corpus_id, "job", job_id, job)
                return job
            from .policies import policy_check

            try:
                policy_check(tx, corpus_id, job)
            except RetrievalError as error:
                job.update(
                    state="paused",
                    error=error.code,
                    worker=None,
                    lease_until=0,
                    epoch=job["epoch"] + 1,
                    last_dispatched=self.clock(),
                )
                tx.put(corpus_id, "job", job_id, job)
                return job
            if not job["receipts"].get("artifacts"):
                # Preparation can restart after a crash. No encoder invocation
                # has begun, and the previous prepared bytes were not committed.
                job["stage"], job["attempt_id"] = "queued", str(uuid4())
            job.update(
                state="running",
                epoch=job["epoch"] + 1,
                worker=worker,
                lease_until=self.clock() + seconds,
                attempt_id=job["attempt_id"] or str(uuid4()),
                last_dispatched=self.clock(),
            )
            tx.put(corpus_id, "job", job_id, job)
        return job

    def worker_error(self, corpus_id, job_id, worker, code):
        """Record bounded public codes, never provider exception text or credentials."""
        with self.registry.transaction(corpus_id) as tx:
            job = tx.get(corpus_id, "job", job_id)
            if not job or job["state"] != "running" or job["worker"] != worker:
                return
            if job["lease_until"] <= self.clock():
                return
            receipts = job["receipts"]
            if receipts.get("inference_started") and not receipts.get("artifacts"):
                job.update(state="paused", error="AMBIGUOUS_PROVIDER_OUTCOME")
            elif code == "STALE_SOURCE":
                job.update(state="cancelled", error=code)
            elif code in {
                "DISABLED_CAPABILITY",
                "INCOMPATIBLE_SPACE",
                "INCOMPATIBLE_RECIPE",
                "POLICY_PAUSED",
                "POLICY_CHANGED",
            }:
                job.update(state="paused", error=code)
            elif code in {"BUDGET_EXHAUSTED", "INVALID_SOURCE", "SUPERSEDED_GENERATION"}:
                job.update(state="failed", error=code)
            else:
                job.update(state="queued", error=code, next_attempt_at=self.clock() + 30)
            job.update(worker=None, lease_until=0, epoch=job["epoch"] + 1)
            tx.put(corpus_id, "job", job_id, job)

    def checkpoint(self, corpus_id, job_id, epoch, *, stage=None, receipts=None, seconds=60):
        if not 0 < seconds <= 3600:
            raise ValueError("lease duration must be bounded")
        with self.registry.transaction(corpus_id) as tx:
            job = self._fenced(tx, corpus_id, job_id, epoch)
            if stage is not None:
                if stage not in STAGES or STAGES.index(stage) < STAGES.index(job["stage"]):
                    raise ValueError("stage cannot move backwards")
                job["stage"] = stage
                if stage == "completed":
                    job["state"] = "completed"
            job["receipts"].update(receipts or {})
            job["lease_until"] = self.clock() + seconds
            tx.put(corpus_id, "job", job_id, job)
        return job

    def _fenced(self, tx, corpus_id, job_id, epoch):
        job = tx.get(corpus_id, "job", job_id)
        if (
            job is None
            or job["state"] != "running"
            or job["epoch"] != epoch
            or job["lease_until"] <= self.clock()
        ):
            raise RetrievalError("LEASE_LOST", "worker no longer owns the job")
        from .policies import policy_check

        policy_check(tx, corpus_id, job)
        return job

    def persist(self, corpus_id, job_id, epoch, artifacts, *, seconds=60):
        """Expose verified originals independently of search-index publication."""
        if not 0 < seconds <= 3600:
            raise ValueError("lease duration must be bounded")
        with self.registry.transaction(corpus_id) as tx:
            job = self._fenced(tx, corpus_id, job_id, epoch)
            request = job["request"]
            source = SourceRevision(**request["source"])
            member = tx.get(corpus_id, "source", source.key)
            if not member or not member["eligible"] or member["revision_id"] != source.id:
                raise RetrievalError("STALE_SOURCE", "source changed before artifact registration")
            if (
                not 1 <= len(artifacts) <= 256
                or len({a.id for a in artifacts}) != len(artifacts)
                or any(
                    a.representation.source != source
                    or a.representation.recipe_id != request["recipe_id"]
                    or a.space_id != request["space_id"]
                    for a in artifacts
                )
            ):
                raise ValueError("artifact manifest does not match the job")
            receipts = [asdict(a) for a in artifacts]
            previous = job["receipts"].get("artifacts")
            if previous is not None and previous != receipts:
                raise ValueError("persisted artifact manifest is immutable")
            self._retain(tx, corpus_id, artifacts)
            for artifact, receipt in zip(artifacts, receipts, strict=True):
                tx.put(corpus_id, "artifact", artifact.id, receipt)
            job["receipts"]["artifacts"] = receipts
            job.update(stage="persisted", lease_until=self.clock() + seconds)
            tx.put(corpus_id, "job", job_id, job)
        return job

    def complete_originals(self, corpus_id, job_id, epoch):
        """Finish only explicitly requested originals, without publishing an index."""
        with self.registry.transaction(corpus_id) as tx:
            job = self._fenced(tx, corpus_id, job_id, epoch)
            if (
                job["request"].get("target") != "originals"
                or job["stage"] != "persisted"
                or not job["receipts"].get("artifacts")
            ):
                raise ValueError("originals completion requires an explicit persisted job")
            source = SourceRevision(**job["request"]["source"])
            member = tx.get(corpus_id, "source", source.key)
            if not member or not member["eligible"] or member["revision_id"] != source.id:
                raise RetrievalError("STALE_SOURCE", "source changed before completion")
            job.update(state="completed", worker=None, lease_until=0)
            tx.put(corpus_id, "job", job_id, job)
        return job

    def defer_index(self, corpus_id, job_id, epoch):
        """Release a persisted job while a shared backend batch is being built."""
        with self.registry.transaction(corpus_id) as tx:
            job = self._fenced(tx, corpus_id, job_id, epoch)
            if job["stage"] != "persisted" or not job["receipts"].get("artifacts"):
                raise ValueError("only durable vector work may wait for a shared index")
            job.update(state="queued", worker=None, lease_until=0, epoch=epoch + 1)
            tx.put(corpus_id, "job", job_id, job)
        return job

    @contextmanager
    def keepalive(self, corpus_id, job_id, epoch, *, seconds):
        """Renew a fenced stage lease while its bounded external call is running.

        Cancellation/revocation still fences all checkpoints and publication.
        The hosted runner separately enforces the external process deadline.
        """
        if not 0 < seconds <= 3600:
            raise ValueError("stage lease duration must be bounded")
        stopped, errors = threading.Event(), []

        def renew():
            while not stopped.wait(seconds / 3):
                try:
                    self.checkpoint(corpus_id, job_id, epoch, seconds=seconds)
                except Exception as exc:
                    errors.append(exc)
                    return

        thread = threading.Thread(target=renew, name="retrieval-lease", daemon=True)
        thread.start()
        try:
            yield
        finally:
            stopped.set()
            thread.join(timeout=10)
        if thread.is_alive() or errors:
            raise RetrievalError("LEASE_LOST", "stage lease could not be maintained")

    def action(self, corpus_id, job_id, action, *, retry_ambiguous=False):
        if action not in {"pause", "resume", "cancel"}:
            raise ValueError("unknown job action")
        with self.registry.transaction(corpus_id) as tx:
            job = tx.get(corpus_id, "job", job_id)
            if job is None:
                raise RetrievalError("NOT_FOUND", "job does not exist")
            if job["state"] in TERMINAL:
                raise RetrievalError("NOT_RUNNABLE", "job is terminal")
            if action == "resume":
                if job["state"] != "paused":
                    raise RetrievalError("CONFLICT", "only paused jobs can resume")
                ambiguous = job["receipts"].get("inference_started") and not job["receipts"].get(
                    "artifacts"
                )
                if ambiguous and not retry_ambiguous:
                    raise RetrievalError(
                        "AMBIGUOUS_PROVIDER_OUTCOME", "explicit new attempt required"
                    )
                if ambiguous:
                    job["receipts"] = {}
                    job["stage"], job["attempt_id"] = "queued", None
                job["state"], job["error"] = "queued", None
                job["next_attempt_at"] = 0
            else:
                job["state"] = "paused" if action == "pause" else "cancelled"
            job["epoch"] += 1
            job["lease_until"] = 0
            tx.put(corpus_id, "job", job_id, job)
        return job

    def publish(self, corpus_id, generation, *, job_id, epoch, artifacts, expected):
        """Publish one bounded immutable segment and its source coverage atomically."""
        with self.registry.transaction(corpus_id) as tx:
            job = self._fenced(tx, corpus_id, job_id, epoch)
            source = SourceRevision(**job["request"]["source"])
            member = tx.get(corpus_id, "source", source.key)
            if not member or not member["eligible"] or member["revision_id"] != source.id:
                raise RetrievalError("STALE_SOURCE", "source changed before serving publication")
            if (
                generation.corpus_id != corpus_id
                or generation.space_id != job["request"]["space_id"]
                or tuple(generation.artifact_ids) != tuple(a.id for a in artifacts)
                or len({a.id for a in artifacts}) != len(artifacts)
                or any(
                    a.representation.source != source
                    or a.representation.recipe_id != job["request"]["recipe_id"]
                    or a.space_id != generation.space_id
                    for a in artifacts
                )
                or expected != len(artifacts)
            ):
                raise ValueError("generation manifest does not match completed work")
            tx.put(corpus_id, "generation", generation.id, asdict(generation))
            from .serving import generation_published

            generation_published(tx, corpus_id, generation, artifacts, expected)
            self._retain(tx, corpus_id, artifacts)
            for artifact in artifacts:
                tx.put(corpus_id, "artifact", artifact.id, asdict(artifact))
            coverage_key = identity("coverage", [source.key, generation.space_id])
            tx.put(
                corpus_id,
                "coverage",
                coverage_key,
                {
                    "source": asdict(source),
                    "space_id": generation.space_id,
                    "generation_id": generation.id,
                    "expected": expected,
                    "searchable": len(artifacts),
                },
            )
            corpus = tx.get(corpus_id, "corpus", corpus_id)
            corpus["manifest_id"] = identity("manifest", [corpus["manifest_id"], generation.id])
            tx.put(corpus_id, "corpus", corpus_id, corpus)
            job.update(state="completed", stage="completed")
            job["receipts"]["generation_id"] = generation.id
            tx.put(corpus_id, "job", job_id, job)
        return job

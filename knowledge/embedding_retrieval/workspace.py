# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Authorized dataset discovery over compact registry metadata, never vector scans."""

from __future__ import annotations

import base64
import hashlib
import json
from time import time

from fastapi import HTTPException

from geonemo.core.parts import environment_parts, retrieval_model

from .contracts import RetrievalError
from .filtering import METADATA_FIELDS
from .workload import authorize_sources

DIRECTORY_BUDGET = 1000


def _content_query_schemas() -> frozenset[str]:
    """The recipe output schemas whose spaces accept content queries (from model packs)."""
    parts = environment_parts()
    return frozenset().union(
        *(retrieval_model(parts, name).CONTENT_QUERY_SCHEMAS for name in parts.retrieval_models)
    )


class RetrievalWorkspace:
    def __init__(self, service):
        self.service = service

    @property
    def registry(self):
        return self.service.lifecycle.registry

    def _can_execute(self, principal, corpus_id, *, records=None):
        if principal.deployment_id:
            return False
        try:
            self.service.authorize(principal, corpus_id, "execute", records=records)
        except HTTPException as exc:
            if exc.status_code in {403, 404}:
                return False
            raise
        return True

    def summary(self, principal, corpus_id):
        service = self.service
        service.authorize(principal, corpus_id, "read")
        if principal.deployment_id:
            authorize_sources(service, principal, corpus_id)
        can_edit = self._can_execute(principal, corpus_id)
        with self.registry.transaction(corpus_id) as tx:
            corpus = tx.get(corpus_id, "corpus", corpus_id)
            if corpus is None:
                raise RetrievalError("NOT_FOUND", "corpus does not exist")
            serving = tx.get(corpus_id, "serving", "root")
            binding = tx.get(corpus_id, "dataset", "binding")
            policy = tx.get(corpus_id, "maintenance", "policy")
            scan = tx.get(corpus_id, "maintenance", "scan") or {}
            metadata = tx.get(corpus_id, "metadata", "display") or {}
            jobs = tx.job_counts(corpus_id, service.actor(principal))

        return self._summary(
            principal, corpus_id, corpus, serving, binding, policy, scan, metadata, jobs, can_edit
        )

    def _summary(
        self, principal, corpus_id, corpus, serving, binding, policy, scan, metadata, jobs, can_edit
    ):
        service = self.service
        inventory = corpus.get("inventory", {})
        retained = inventory.get("retained_by_space", {})
        counters = serving.get("spaces", {}) if serving else {}
        identifiers = set(counters) | set(retained)
        identifiers.update(inventory.get("configured_spaces", []))
        identifiers.update(row["space_id"] for row in (policy or {}).get("bindings", []))
        if binding:
            identifiers = {binding["space_id"]}
        visible = service._visible_spaces(principal)
        spaces = []
        for identifier in sorted(identifiers & visible & service.spaces.keys()):
            space = service.spaces[identifier]
            recipe = service.recipes[space.preparation_id]
            profiles = [
                p
                for p in service.profiles.values()
                if p.spaces == (identifier,) and (not binding or p.group_by == "representation")
            ]
            profile = sorted(profiles, key=lambda p: p.id)[0] if profiles else None
            queries = ["artifact", "vector"] if profile else []
            encoding = bool(not binding and identifier in service.encoding_spaces and can_edit)
            if profile and not binding and can_edit and identifier in service.encoding_spaces:
                if service.query_encoder is not None and "query" in space.roles:
                    if set(recipe.media_types) & {"text/plain", "text/markdown"}:
                        queries.append("text")
                    if recipe.output_schema in _content_query_schemas():
                        queries.append("content")
            count = counters.get(identifier)
            searchable = (
                (binding["vectors"] if binding["state"] == "ready" else 0)
                if binding
                else (count["vectors"] if serving["state"] == "ready" else 0)
                if serving and count
                else 0
                if inventory.get("complete")
                else None
            )
            originals = (
                binding["vectors"]
                if binding
                else (retained.get(identifier, 0) if inventory.get("complete") else None)
            )
            spaces.append(
                {
                    "id": identifier,
                    "model": space.model,
                    "dimension": space.dimension,
                    "metric": space.metric,
                    "dtype": space.dtype,
                    "output": space.output,
                    "preparation_id": space.preparation_id,
                    "weights_digest": space.weights_digest,
                    "searchable_vectors": searchable,
                    "retained_vectors": originals,
                    "complete_sources": (binding["fragments"] if binding["state"] == "ready" else 0)
                    if binding
                    else count["complete_sources"]
                    if count
                    else None,
                    "query_types": queries,
                    "profile_id": profile.id if profile else None,
                    "max_results": 240 if binding else 500,
                    "encoding_enabled": encoding,
                    "score_kind": "negative_distance"
                    if space.metric == "squared_l2"
                    else "similarity",
                    "filters_supported": not bool(binding),
                    "filter_fields": []
                    if binding
                    else [
                        "authority",
                        "source_id",
                        "media_type",
                        *["metadata." + field for field in METADATA_FIELDS],
                    ],
                }
            )

        families = [k for k, v in inventory.get("source_authorities", {}).items() if v > 0]
        if binding:
            families = ["dataset"]
        elif (
            policy
            and not families
            and scan.get("phase") == "idle"
            and scan.get("completed_watermark") is not None
            and scan.get("completed_watermark") == corpus.get("source_watermark")
            and scan.get("version") == policy["version"]
        ):
            families = [policy["selection"]["authority"]]
        units = {"dataset": "Parquet fragments", "catalog": "catalog records", "gkb": "documents"}
        source_unit = units.get(families[0], "sources") if len(families) == 1 else "sources"
        known = all(s["searchable_vectors"] is not None for s in spaces)
        vector_count = sum(s["searchable_vectors"] for s in spaces) if known else None
        if not spaces:
            vector_count = 0 if inventory.get("complete") else None
        originals = (
            binding["vectors"]
            if binding
            else (sum(retained.values()) if inventory.get("complete") else None)
        )
        if binding:
            readiness = binding["state"]
            if readiness not in {"ready", "importing", "building"}:
                readiness = "updating"
            reason = "Fixed-release publication recorded in registry."
            authority = service.reader.sources.get("dataset")
            config = getattr(authority, "configs", {}).get(binding["dataset_id"])
            if (
                config is None
                or config.manifest_sha256 != binding["dataset_revision"]
                or binding["space_id"] not in visible
                or getattr(config, "index_type", binding.get("index_type", "AISAQ"))
                != binding.get("index_type", "AISAQ")
            ):
                readiness, vector_count = "unavailable", None
                reason = "Pinned dataset release is no longer configured."
                for entry in spaces:
                    entry["query_types"] = []
                    entry["searchable_vectors"] = None
            expected = binding["expected_vectors"]
        else:
            expected = None
            readiness = (
                "unknown" if vector_count is None else "empty" if not vector_count else "ready"
            )
            reason = (
                "Counts describe the registry publication; "
                "source and backend availability are checked on read."
            )
            if serving and serving["state"] != "ready":
                readiness = "updating"
            elif spaces and any(
                (s["complete_sources"] or 0) < corpus["counts"]["sources"] for s in spaces
            ):
                readiness = "partial" if vector_count else "empty"
            if scan.get("error") or scan.get("unavailable", 0):
                readiness = "partial" if vector_count else "unavailable"
                reason = "Source reconciliation is incomplete; review maintenance activity."
        owns_policy = not policy or policy["owner_id"] == service.actor(principal)
        return {
            "id": corpus_id,
            "metadata": metadata,
            "membership": "fixed_release"
            if binding
            else "maintained"
            if corpus["maintained"]
            else "fixed",
            "revision": corpus["revision"],
            "manifest_id": binding.get("manifest_id")
            if binding
            else (serving or corpus).get("manifest_id"),
            "source_watermark": corpus.get("source_watermark"),
            "source_count": corpus["counts"]["sources"],
            "source_unit": source_unit,
            "source_families": sorted(families),
            "searchable_vectors": vector_count,
            "retained_vectors": originals,
            "expected_vectors": expected,
            "spaces": spaces,
            "readiness": readiness,
            "reason": reason,
            "observed_at": time(),
            "updated_at": (binding or serving or {}).get("updated_at"),
            "last_scan_at": scan.get("completed_at"),
            "maintenance_paused": policy["paused"] if policy else None,
            "active_jobs": jobs.get("queued", 0) + jobs.get("running", 0),
            "failed_jobs": jobs.get("failed", 0),
            "activity_scope": "current_account",
            "can_edit": can_edit,
            "can_maintain": can_edit and corpus["maintained"] and owns_policy and not binding,
            "can_generate": any(s["encoding_enabled"] for s in spaces),
            "can_snapshot": readiness == "ready"
            and bool(spaces)
            and (
                bool(binding)
                or bool(policy and scan.get("phase") == "idle" and scan.get("completed_watermark"))
            ),
        }

    def metadata(self, principal, corpus_id, body):
        if not self._can_execute(principal, corpus_id):
            raise HTTPException(403, "dataset metadata editing is unavailable")
        with self.registry.transaction(corpus_id) as tx:
            if tx.get(corpus_id, "corpus", corpus_id) is None:
                raise RetrievalError("NOT_FOUND", "corpus does not exist")
            tx.put(corpus_id, "metadata", "display", body.model_dump())
        return self.summary(principal, corpus_id)

    def directory(
        self,
        principal,
        *,
        after=None,
        limit=50,
        search="",
        membership=None,
        family=None,
        model=None,
        readiness=None,
        sort="name",
        descending=False,
    ):
        """A bounded inventory of logical corpora; no source/artifact inventory is read.

        Fail explicitly above the admitted directory budget. Never return first-page
        totals as a complete inventory. Authorization precedes filtering and totals.
        """
        principal.require("services:read")
        rows = self.registry.workspace_inventory(
            self.service.actor(principal), limit=DIRECTORY_BUDGET
        )
        if len(rows) > DIRECTORY_BUDGET:
            raise RetrievalError("BUDGET_EXHAUSTED", "dataset directory exceeds 1000-corpus budget")
        summaries = []
        for corpus_id, records, jobs in rows:
            try:
                self.service.authorize(principal, corpus_id, "read", records=records)
                if principal.deployment_id:
                    authorize_sources(self.service, principal, corpus_id)
                summaries.append(
                    self._summary(
                        principal,
                        corpus_id,
                        records["corpus"],
                        records.get("serving"),
                        records.get("binding"),
                        records.get("policy"),
                        records.get("scan") or {},
                        records.get("display") or {},
                        jobs,
                        self._can_execute(principal, corpus_id, records=records),
                    )
                )
            except HTTPException as exc:
                if exc.status_code not in {403, 404}:
                    raise
        all_summaries = summaries
        needle = search.casefold()
        summaries = [
            s
            for s in summaries
            if (
                not needle
                or needle
                in " ".join(
                    [
                        s["id"],
                        s["metadata"].get("display_name", ""),
                        s["metadata"].get("description", ""),
                        *s["metadata"].get("tags", []),
                        *[p["model"] for p in s["spaces"]],
                    ]
                ).casefold()
            )
            and (not membership or s["membership"] == membership)
            and (not family or family in s["source_families"])
            and (not model or any(p["model"] == model for p in s["spaces"]))
            and (not readiness or s["readiness"] == readiness)
        ]
        key = {
            "name": lambda s: (s["metadata"].get("display_name") or s["id"]).casefold(),
            "vectors": lambda s: (
                s["searchable_vectors"] if s["searchable_vectors"] is not None else -1
            ),
            "freshness": lambda s: s["updated_at"] or s["last_scan_at"] or 0,
        }[sort]
        summaries.sort(key=lambda s: (key(s), s["id"]), reverse=descending)
        fingerprint = hashlib.sha256(
            json.dumps(
                [
                    search,
                    membership,
                    family,
                    model,
                    readiness,
                    sort,
                    descending,
                    [(s["id"], s["revision"], s["manifest_id"], key(s)) for s in summaries],
                ],
                sort_keys=True,
            ).encode()
        ).hexdigest()
        offset = 0
        if after:
            try:
                captured, offset = json.loads(base64.urlsafe_b64decode(after))
            except (ValueError, TypeError):
                raise ValueError("invalid directory cursor") from None
            if (
                captured != fingerprint
                or type(offset) is not int
                or not 0 <= offset <= len(summaries)
            ):
                raise RetrievalError(
                    "CONFLICT", "dataset directory changed; refresh the first page"
                )
        next_offset = offset + limit
        return {
            "items": summaries[offset:next_offset],
            "next_after": base64.urlsafe_b64encode(
                json.dumps([fingerprint, next_offset]).encode()
            ).decode()
            if next_offset < len(summaries)
            else None,
            "total_datasets": len(all_summaries),
            "matched_datasets": len(summaries),
            "searchable_vectors": sum(s["searchable_vectors"] or 0 for s in all_summaries),
            "unknown_vector_counts": sum(s["searchable_vectors"] is None for s in all_summaries),
            "needs_attention": sum(
                s["readiness"] in {"partial", "unavailable", "unknown"} or s["failed_jobs"] > 0
                for s in all_summaries
            ),
            "active_jobs": sum(s["active_jobs"] for s in all_summaries),
            "observed_at": time(),
            "count_semantics": "corpus_space_memberships",
            "can_create": not principal.deployment_id and "tools:execute" in principal.scopes,
        }

    def sample(self, principal, corpus_id, space_id, seed, limit):
        summary = self.summary(principal, corpus_id)
        if space_id not in {s["id"] for s in summary["spaces"]}:
            raise RetrievalError("INCOMPATIBLE_SPACE", "space is outside this corpus")
        digest = hashlib.sha256(seed.encode()).hexdigest()
        binding = self.service.dataset_binding(corpus_id)
        if binding:
            if not binding["next_fragment"]:
                page = {"items": []}
            else:
                ordinal = int(digest[:16], 16) % binding["next_fragment"]
                cursor = (
                    self.service.dataset_corpora._artifact_id(binding, ordinal * 256 - 1)
                    if ordinal
                    else None
                )
                page = self.service.artifact_page(
                    principal, corpus_id, after=cursor, limit=limit, space_id=space_id
                )
        else:
            # Artifact IDs have a stable hashed suffix. Seek by key, never ORDER BY
            # random()/hash over the vector inventory. This is explicitly biased.
            cursor = "artifact_" + digest
            page = self.service.artifact_page(
                principal, corpus_id, after=cursor, limit=limit, space_id=space_id
            )
            if len(page["items"]) < limit:
                before = {item["artifact_id"] for item in page["items"]}
                tail = self.service.artifact_page(
                    principal, corpus_id, limit=limit, space_id=space_id
                )
                page["items"].extend(
                    item for item in tail["items"] if item["artifact_id"] not in before
                )
        current = self.summary(principal, corpus_id)
        if any(current[k] != summary[k] for k in ("revision", "manifest_id")):
            raise RetrievalError("CONFLICT", "corpus changed during sampling")
        return {
            "items": page["items"][:limit],
            "seed": seed,
            "method": "deterministic_id_window",
            "membership_revision": summary["revision"],
            "manifest_id": summary["manifest_id"],
        }

    def snapshots(self, principal, corpus_id, after=None, limit=50):
        summary = self.summary(principal, corpus_id)
        binding = self.service.dataset_binding(corpus_id)
        if binding:
            items = []
            if summary["can_snapshot"]:
                for space in summary["spaces"]:
                    if space["profile_id"]:
                        profile = self.service.profiles[space["profile_id"]]
                        snapshot = self.service.dataset_corpora.snapshot(
                            corpus_id, binding, profile
                        )
                        items.append(
                            {
                                "snapshot_id": snapshot,
                                "profile_id": profile.id,
                                "manifest_id": summary["manifest_id"],
                                "current": True,
                            }
                        )
            return {"items": items, "next_after": None}
        with self.registry.transaction(corpus_id) as tx:
            rows = tx.page(corpus_id, "snapshot", after=after or "", limit=limit + 1)
        visible = self.service._visible_spaces(principal)
        items = []
        for identifier, row in rows[:limit]:
            profile = self.service.profiles.get(row["profile_id"])
            if profile is None or not set(profile.spaces) <= visible:
                continue
            current = False
            try:
                captured = self.service.reader._capture(corpus_id, profile)
                certificate, fresh = self.service.reader._watermark(captured, strict=True)
                current = fresh and row == captured | {"certificate": certificate}
            except RetrievalError:
                pass
            items.append(
                {
                    "snapshot_id": identifier,
                    "profile_id": profile.id,
                    "manifest_id": row.get("manifest_id"),
                    "current": current,
                }
            )
        return {"items": items, "next_after": rows[limit - 1][0] if len(rows) > limit else None}

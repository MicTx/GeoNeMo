# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Thin service facade. Operator composition supplies source access and execution grants."""

from __future__ import annotations

import base64
import json
from dataclasses import asdict

from .contracts import RetrievalError, SourceRevision, identity
from .imports import production
from .pipeline import artifact_ref
from .retrieval import Filter
from .timing import measure


class RetrievalService:
    @staticmethod
    def actor(principal):
        return (
            identity("actor", [principal.user_id, principal.deployment_id])
            if getattr(principal, "deployment_id", None)
            else principal.user_id
        )

    def __init__(
        self,
        lifecycle,
        reader,
        recipes,
        spaces,
        profiles,
        *,
        authorize,
        execution_grant,
        query_encoder=None,
        artifacts=None,
        allow_vector_imports=False,
        allow_prepared_inputs=False,
        encoding_spaces=None,
        execution_profiles=None,
    ):
        self.lifecycle, self.reader = lifecycle, reader
        self.recipes, self.spaces, self.profiles = recipes, spaces, profiles
        self._authorize, self.execution_grant = authorize, execution_grant
        self.authorize = self._authorize_corpus
        self.query_encoder = query_encoder
        self.artifacts = artifacts
        self.allow_vector_imports = allow_vector_imports
        self.allow_prepared_inputs = allow_prepared_inputs
        self.encoding_spaces = set(spaces) if encoding_spaces is None else set(encoding_spaces)
        self.execution_profiles = dict(execution_profiles or {})
        self.dataset_corpora = None
        from .policies import MaintenancePolicies

        self.maintenance_policies = MaintenancePolicies(self)
        from .workspace import RetrievalWorkspace

        self.workspace = RetrievalWorkspace(self)

    def _authorize_datasets(self, principal, identifiers):
        from fastapi import HTTPException

        authority = self.reader.sources.get("dataset")
        if identifiers and (authority is None or not hasattr(authority, "permitted")):
            raise HTTPException(403, "dataset visibility is unavailable")
        if any(not authority.permitted(principal, value) for value in identifiers):
            raise HTTPException(403, "dataset is outside retrieval visibility")

    def _authorize_corpus(self, principal, corpus_id, operation, *, records=None):
        from fastapi import HTTPException

        self._authorize(principal, corpus_id, operation)
        if operation == "create":
            return
        captured = records is not None
        if records is None:
            records = self.lifecycle.registry.read_many(
                corpus_id, "dataset", ["binding", "visibility"]
            )
        identifiers = set(records.get("visibility", {}).get("datasets", []))
        if binding := records.get("binding"):
            identifiers.add(binding["dataset_id"])
        elif "visibility" not in records:
            exists = (
                records.get("corpus")
                if captured
                else self.lifecycle.registry.read_many(corpus_id, "corpus", [corpus_id])
            )
            if not exists:
                raise HTTPException(404, "corpus does not exist")
            # Pre-policy corpora require an explicit host-local inventory/backfill;
            # missing provenance is never treated as permission to private vectors.
            raise HTTPException(403, "corpus visibility requires an authoritative inventory")
        self._authorize_datasets(principal, identifiers)
        selection = records.get("visibility", {}).get("source_inventory")
        if selection:
            adapter = self.reader.sources.get(selection["authority"])
            if adapter is None or not callable(getattr(adapter, "authorize_scope", None)):
                raise HTTPException(403, "source inventory authority is unavailable")
            try:
                adapter.authorize_scope(principal, selection["scope"])
            except ValueError as error:
                if getattr(error, "code", None) in {"FORBIDDEN", "NOT_FOUND"}:
                    raise HTTPException(
                        403, "corpus source is outside retrieval visibility"
                    ) from None
                raise

    def dataset_binding(self, corpus_id):
        return self.dataset_corpora.binding(corpus_id) if self.dataset_corpora else None

    def _writable(self, corpus_id):
        if self.dataset_corpora is None:
            return
        # Mutation gates must still wait for an in-progress provisioning commit.
        # Only immutable read paths bypass the corpus writer lock.
        with self.lifecycle.registry.transaction(corpus_id) as tx:
            binding = tx.get(corpus_id, "dataset", "binding")
        if binding:
            raise RetrievalError("FIXED_CORPUS", "dataset releases accept host-local import only")

    def contracts(self, principal=None):
        authority = self.reader.sources.get("dataset")
        datasets = sorted(getattr(authority, "configs", {}))
        if principal is not None:
            datasets = (
                [value for value in datasets if authority.permitted(principal, value)]
                if callable(getattr(authority, "permitted", None))
                else []
            )
        if principal is not None and principal.deployment_id:
            datasets = [
                value for value in datasets if value in (principal.grant or {}).get("datasets", [])
            ]
        spaces = self._visible_spaces(principal)
        recipes = {self.spaces[value].preparation_id for value in spaces}
        return {
            "datasets": datasets,
            "spaces": [
                {
                    "id": value.id,
                    **asdict(value),
                    "encoding_enabled": value.id in self.encoding_spaces,
                    "execution_profile_id": self.execution_profiles.get(value.id),
                }
                for value in self.spaces.values()
                if value.id in spaces
            ],
            "recipes": [
                {"id": value.id, **asdict(value)}
                for value in self.recipes.values()
                if value.id in recipes
            ],
            "profiles": [
                {"id": value.id, **asdict(value)}
                for value in self.profiles.values()
                if set(value.spaces) <= spaces
            ],
        }

    def _visible_spaces(self, principal):
        authority = self.reader.sources.get("dataset")
        if principal is None:
            return set(self.spaces)
        if not callable(getattr(authority, "permitted", None)):
            return {
                space.id
                for space in self.spaces.values()
                if not space.compatibility.startswith("producer-snapshot:")
            }
        result = set()
        for space in self.spaces.values():
            if not space.compatibility.startswith("producer-snapshot:"):
                result.add(space.id)
                continue
            revision = space.compatibility.removeprefix("producer-snapshot:")
            if any(
                config.manifest_sha256 == revision and authority.permitted(principal, identifier)
                for identifier, config in getattr(authority, "configs", {}).items()
            ):
                result.add(space.id)
        return result

    def create_corpus(self, principal, body):
        self.authorize(principal, body.id, "create")
        sources = [SourceRevision(**source.model_dump()) for source in body.sources]
        self._authorize_datasets(
            principal,
            {
                json.loads(source.source_id)[0]
                for source in sources
                if source.authority == "dataset"
            },
        )
        # Validate every supplied revision against authority before committing any
        # membership. Caller-authored provenance cannot authorize its own source.
        authorities = {}
        for source in sources:
            authorities.setdefault(source.authority, []).append(source)
        for authority, members in authorities.items():
            adapter = self.reader.sources.get(authority)
            if adapter is None:
                raise RetrievalError("DISABLED_CAPABILITY", "source authority is unavailable")
            if getattr(adapter, "requires_binding", False):
                raise RetrievalError("DISABLED_CAPABILITY", "source requires its dedicated binding")
            allowed = adapter.eligible(members, historical=False)
            if any(source.id not in allowed for source in members):
                raise RetrievalError("STALE_SOURCE", "source is inaccessible or no longer current")
        if len({source.key for source in sources}) != len(sources):
            raise ValueError("duplicate corpus source")
        self.lifecycle.create_corpus(body.id, maintained=body.maintained, sources=sources)
        return self.corpus_view(body.id)

    def corpus_view(self, corpus_id):
        with self.lifecycle.registry.transaction(corpus_id) as tx:
            value = tx.get(corpus_id, "corpus", corpus_id)
            serving = tx.get(corpus_id, "serving", "root")
        if value is None:
            raise RetrievalError("NOT_FOUND", "corpus does not exist")
        value.pop("inventory", None)
        return {**value, "manifest_id": serving["manifest_id"]} if serving else value

    def corpora(self, principal, after=None, limit=50, source_key=None):
        from fastapi import HTTPException

        from .workload import authorize_sources

        principal.require("services:read")
        if not 1 <= limit <= 100:
            raise ValueError("invalid corpus discovery page")
        permitted = []
        cursor, scanned = after or "", 0
        while len(permitted) <= limit:
            page_limit = min(limit + 1, 1000 - scanned)
            rows = self.lifecycle.registry.corpora(
                after=cursor, limit=page_limit, source_key=source_key
            )
            for row in rows:
                scanned += 1
                cursor = row["id"]
                try:
                    self.authorize(principal, row["id"], "read")
                    if principal.deployment_id:
                        authorize_sources(self, principal, row["id"])
                except HTTPException as error:
                    if error.status_code in {403, 404}:
                        continue
                    raise
                permitted.append(self.corpus_view(row["id"]))
                if len(permitted) > limit:
                    break
            if len(permitted) > limit or len(rows) < page_limit:
                break
            if scanned >= 1000:
                raise RetrievalError(
                    "BUDGET_EXHAUSTED", "corpus discovery visibility scan exceeds budget"
                )
        return {
            "items": permitted[:limit],
            # A hidden corpus identifier must never become a public pagination token.
            "next_after": permitted[limit - 1]["id"] if len(permitted) > limit else None,
        }

    def corpus_page(self, principal, corpus_id, kind, after=None, limit=50):
        self.authorize(principal, corpus_id, "read")
        self.lifecycle.corpus(corpus_id)
        if kind not in {"source", "job"} or not 1 <= limit <= 100:
            raise ValueError("invalid corpus page")
        with self.lifecycle.registry.transaction(corpus_id) as tx:
            rows = tx.page(corpus_id, kind, after=after or "", limit=limit + 1)
        if kind == "source":
            values = [row["source"] for _, row in rows[:limit] if row["eligible"]]
            allowed = self.reader._eligible(corpus_id, [SourceRevision(**row) for row in values])
            items = [
                {"source_key": source.key, "source": asdict(source)}
                for raw in values
                if (source := SourceRevision(**raw)).id in allowed
            ]
        else:
            items = [
                self.public_job(row)
                for _, row in rows[:limit]
                if row["request"]["owner_id"] == self.actor(principal)
            ]
        return {"items": items, "next_after": rows[limit - 1][0] if len(rows) > limit else None}

    def artifact_page(
        self, principal, corpus_id, source_key=None, after=None, limit=50, space_id=None
    ):
        self.authorize(principal, corpus_id, "read")
        self.lifecycle.corpus(corpus_id)
        if space_id is not None and space_id not in self._visible_spaces(principal):
            raise RetrievalError("INCOMPATIBLE_SPACE", "space is not enabled")
        if binding := self.dataset_binding(corpus_id):
            if space_id is not None and space_id != binding["space_id"]:
                return {"items": [], "next_after": None}
            return self.dataset_corpora.artifacts(
                corpus_id, binding, source_key=source_key, after=after, limit=limit
            )
        if not 1 <= limit <= 100:
            raise ValueError("invalid artifact discovery page")
        with self.lifecycle.registry.transaction(corpus_id) as tx:
            source = None
            if source_key is not None:
                row = tx.get(corpus_id, "source", source_key)
                if row is None or not row["eligible"]:
                    raise RetrievalError("NOT_FOUND", "corpus source is unavailable")
                source = SourceRevision(**row["source"])
            rows = tx.artifacts(
                corpus_id, source, after=after or "", limit=limit + 1, space_id=space_id
            )
        refs = [artifact_ref(raw) for _, raw in rows[:limit]]
        allowed = self.reader._eligible(corpus_id, [ref.representation.source for ref in refs])
        return {
            "items": [
                self.artifact_summary(ref)
                for ref in refs
                if ref.space_id in self.spaces and ref.representation.source.id in allowed
            ],
            "next_after": rows[limit - 1][0] if len(rows) > limit else None,
        }

    def artifact_summary(self, ref):
        return {
            "artifact_id": ref.id,
            "representation_id": ref.representation.id,
            "source": asdict(ref.representation.source),
            "recipe_id": ref.representation.recipe_id,
            "space_id": ref.space_id,
            "locator": json.loads(ref.representation.locator_json),
            "content_digest": ref.representation.content_digest,
            "vector_digest": ref.vector_digest,
            "dtype": self.spaces[ref.space_id].dtype,
            "dimension": self.spaces[ref.space_id].dimension,
            **production(ref),
        }

    def resolve_source(self, principal, body):
        """Resolve a public source identity without reading payloads or invoking a model."""
        from .workload import authorize_lookup, authorize_members

        principal.require("services:read")
        if principal.deployment_id:
            authorize_lookup(principal, body)
        adapter = self.reader.sources.get(body.authority)
        if body.authority == "dataset":
            self._authorize_datasets(principal, {body.collection})
        resolve = getattr(adapter, "source", None)
        if resolve is None:
            raise RetrievalError("DISABLED_CAPABILITY", "source resolution is unavailable")
        source = (
            resolve(body.collection, body.source_id)
            if body.authority in {"catalog", "dataset"}
            else resolve(body.source_id)
        )
        if principal.deployment_id:
            # GKB project authority comes from canonical metadata, never request fields.
            authorize_members(principal, [source])
        if source.id not in adapter.eligible([source], historical=False):
            raise RetrievalError("SOURCE_UNAVAILABLE", "source is unavailable")
        return {"source_key": source.key, "source": asdict(source)}

    def submit(self, principal, corpus_id, body):
        self.authorize(principal, corpus_id, "execute")
        self._writable(corpus_id)
        space = self.spaces.get(body.space_id)
        if space is None or "document" not in space.roles:
            raise RetrievalError("INCOMPATIBLE_SPACE", "space is not enabled")
        if space.id not in self.encoding_spaces:
            raise RetrievalError("DISABLED_CAPABILITY", "space accepts precomputed vectors only")
        with self.lifecycle.registry.transaction(corpus_id) as tx:
            member = tx.get(corpus_id, "source", body.source_key)
        if member is None or not member["eligible"]:
            raise RetrievalError("STALE_SOURCE", "source is not current corpus membership")
        # Resolve credentials privately; the job stores only an opaque admitted
        # grant reference. The worker must re-admit that grant at each invocation.
        grant = self.execution_grant(principal, body.execution_setup_id, space)
        job = self.lifecycle.submit(
            corpus_id,
            source=SourceRevision(**member["source"]),
            recipe_id=space.preparation_id,
            space_id=space.id,
            grant_id=grant,
            idempotency_key=body.idempotency_key,
            owner_id=self.actor(principal),
            target=body.target,
        )
        return self.public_job(job)

    @staticmethod
    def public_job(job):
        return {
            **{key: job[key] for key in ("id", "corpus_id", "state", "stage", "error")},
            "artifact_ids": [row["id"] for row in job["receipts"].get("artifacts", [])],
        }

    def submit_prepared(self, principal, corpus_id, body):
        from .prepared import submit

        self.authorize(principal, corpus_id, "execute")
        self._writable(corpus_id)
        if not self.allow_prepared_inputs or getattr(principal, "deployment_id", None):
            raise RetrievalError("DISABLED_CAPABILITY", "prepared inputs are not enabled")
        if self.artifacts is None:
            raise RetrievalError("DISABLED_CAPABILITY", "prepared storage is unavailable")
        return self.public_job(submit(self, principal, corpus_id, body))

    def import_vectors(self, principal, corpus_id, body):
        from .imports import import_vectors

        self.authorize(principal, corpus_id, "execute")
        self._writable(corpus_id)
        if not self.allow_vector_imports or getattr(principal, "deployment_id", None):
            raise RetrievalError("DISABLED_CAPABILITY", "external vector imports are not enabled")
        return self.public_job(import_vectors(self, principal, corpus_id, body))

    def job(self, principal, corpus_id, job_id, action=None):
        self.authorize(principal, corpus_id, "read" if action is None else "execute")
        job = self.lifecycle.job(corpus_id, job_id)
        if job["request"]["owner_id"] != self.actor(principal):
            raise RetrievalError("NOT_FOUND", "execution record does not exist")
        if action:
            job = self.lifecycle.action(
                corpus_id,
                job_id,
                action.action,
                retry_ambiguous=action.retry_ambiguous,
            )
        return self.public_job(job)

    def search(self, principal, body):
        self.authorize(principal, body.corpus_id, "read")
        profile = self.profiles.get(body.profile_id)
        if profile is None or not set(profile.spaces) <= self._visible_spaces(principal):
            raise RetrievalError("DISABLED_CAPABILITY", "retrieval profile is not enabled")
        if set(body.queries) != set(profile.spaces):
            raise RetrievalError("INCOMPATIBLE_SPACE", "query must identify every profile space")
        filters = [Filter(**row.model_dump()) for row in body.filters]
        from .filtering import predicate

        predicate(filters)
        binding = self.dataset_binding(body.corpus_id)
        if binding:
            self.dataset_corpora._ready(binding, profile)
            if filters or any(
                query.kind not in {"vector", "artifact"} for query in body.queries.values()
            ):
                raise RetrievalError(
                    "DISABLED_CAPABILITY",
                    "fixed dataset search does not support filters or query encoding",
                )
        # Validate all spaces and raw vectors before acquiring any execution grant.
        vectors = {}
        for space_id, query in body.queries.items():
            space = self.spaces.get(space_id)
            if space is None or "query" not in space.roles:
                raise RetrievalError("INCOMPATIBLE_SPACE", "query space is not enabled")
            if query.kind == "vector":
                vectors[space_id] = space.vector(query.values)
            elif query.kind == "artifact":
                with measure("query_vector"):
                    # Search already authorized this corpus and captured its binding.
                    artifact = (
                        self.dataset_corpora.artifact(body.corpus_id, binding, query.artifact_id)
                        if binding
                        else self.artifact(
                            principal, body.corpus_id, query.artifact_id, body.require_current
                        )
                    )
                if artifact["space_id"] != space_id:
                    raise RetrievalError(
                        "INCOMPATIBLE_SPACE", "query artifact belongs to another space"
                    )
                vectors[space_id] = space.vector(artifact["values"])
            elif self.query_encoder is None or body.execution_setup_id is None:
                raise RetrievalError("DISABLED_CAPABILITY", "query execution is not configured")
            else:
                self.query_encoder.validate(
                    space, query.media_type if query.kind == "content" else None
                )
        prepared_queries = {}
        prepared_bytes = 0
        for space_id, query in body.queries.items():
            if query.kind in {"text", "content"}:
                self.authorize(principal, body.corpus_id, "execute")
                space = self.spaces[space_id]
                grant = self.execution_grant(principal, body.execution_setup_id, space)
                content = (
                    query.text.encode("utf-8")
                    if query.kind == "text"
                    else base64.b64decode(query.content_base64, validate=True)
                )
                prepared = self.query_encoder.prepare(
                    content,
                    space,
                    grant,
                    media_type=query.media_type if query.kind == "content" else None,
                )
                prepared_bytes += sum(len(item.value) for item in prepared)
                if prepared_bytes > 32 * 1024 * 1024:
                    raise RetrievalError("BUDGET_EXHAUSTED", "prepared queries exceed byte budget")
                prepared_queries[space_id] = (prepared, grant)
        # Every query is prepared and validated before any model invocation.
        for space_id, (prepared, grant) in prepared_queries.items():
            vectors[space_id] = self.query_encoder.encode(prepared, self.spaces[space_id], grant)
        if binding:
            return self.dataset_corpora.search(
                body.corpus_id,
                binding,
                profile,
                vectors,
                limit=body.limit,
                filters=filters,
                snapshot_id=body.snapshot_id,
                require_current=body.require_current,
            )
        return self.reader.search(
            body.corpus_id,
            profile,
            vectors,
            limit=body.limit,
            filters=filters,
            snapshot_id=body.snapshot_id,
            require_current=body.require_current,
        )

    def snapshot(self, principal, corpus_id, body):
        self.authorize(principal, corpus_id, "publish")
        profile = self.profiles.get(body.profile_id)
        if profile is None or not set(profile.spaces) <= self._visible_spaces(principal):
            raise RetrievalError("DISABLED_CAPABILITY", "retrieval profile is not enabled")
        if binding := self.dataset_binding(corpus_id):
            return {"snapshot_id": self.dataset_corpora.snapshot(corpus_id, binding, profile)}
        return {"snapshot_id": self.reader.snapshot(corpus_id, profile)}

    def artifact(self, principal, corpus_id, artifact_id, require_current=False):
        self.authorize(principal, corpus_id, "read")
        if binding := self.dataset_binding(corpus_id):
            return self.dataset_corpora.artifact(corpus_id, binding, artifact_id)
        if self.artifacts is None:
            raise RetrievalError("DISABLED_CAPABILITY", "original artifact reads are unavailable")
        with self.lifecycle.registry.transaction(corpus_id) as tx:
            raw = tx.get(corpus_id, "artifact", artifact_id)
        if raw is None:
            raise RetrievalError("NOT_FOUND", "artifact does not exist")
        ref = artifact_ref(raw)
        source = ref.representation.source
        space = self.spaces.get(ref.space_id)
        if space is None:
            raise RetrievalError("INCOMPATIBLE_SPACE", "artifact space is not enabled")

        def eligible():
            allowed = self.reader._eligible(corpus_id, [source])
            if source.id not in allowed:
                raise RetrievalError("NOT_FOUND", "artifact source is unavailable")

        eligible()
        try:
            values = self.artifacts.read(ref, space)
        except (ValueError, OSError):
            raise RetrievalError(
                "ARTIFACT_UNAVAILABLE", "original artifact could not be verified"
            ) from None
        eligible()
        return {
            **self.artifact_summary(ref),
            "values": values,
        }

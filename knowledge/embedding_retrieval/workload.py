# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Map hosted tools to fixed corpora within existing project/collection grants."""

from __future__ import annotations

import json
import re

from fastapi import HTTPException

from geonemo.client.retrieval import CorpusCreate

from .contracts import SourceRevision

_ROUTES = (
    ("GET", r"/contracts", "retrieval_contracts"),
    ("GET", r"/corpora", "retrieval_list_corpora"),
    ("GET", r"/corpora/[^/]+/sources", "retrieval_list_sources"),
    ("GET", r"/corpora/[^/]+/artifacts", "retrieval_list_artifacts"),
    ("GET", r"/corpora/[^/]+/jobs", "retrieval_list_jobs"),
    ("POST", r"/sources/resolve", "retrieval_resolve_source"),
    ("POST", r"/corpora", "retrieval_create_corpus"),
    ("GET", r"/corpora/[^/]+", "retrieval_corpus"),
    ("POST", r"/corpora/[^/]+/jobs", "retrieval_submit"),
    ("GET", r"/corpora/[^/]+/jobs/[^/]+", "retrieval_job"),
    ("POST", r"/corpora/[^/]+/jobs/[^/]+/actions", "retrieval_job_action"),
    ("POST", r"/search", "retrieval_search"),
    ("GET", r"/corpora/[^/]+/artifacts/[^/]+", "retrieval_artifact"),
    ("POST", r"/corpora/[^/]+/snapshots", "retrieval_snapshot"),
)
TOOLS = frozenset(row[2] for row in _ROUTES)


def required_tool(method, path):
    return next(
        (
            tool
            for verb, suffix, tool in _ROUTES
            if method == verb and re.fullmatch("/v1/retrieval" + suffix, path)
        ),
        None,
    )


def authorize_sources(service, principal, corpus_id, *, create=None):
    """A fixed membership cannot grow beyond the grant after request admission."""
    if service is None:
        raise HTTPException(503, "shared retrieval is not configured")
    if create is None and (binding := service.dataset_binding(corpus_id)):
        if binding["dataset_id"] not in (principal.grant or {}).get("datasets", []):
            raise HTTPException(403, "dataset is outside workload authority")
        service.dataset_corpora._current(binding)
        return
    if create is not None:
        try:
            body = CorpusCreate.model_validate(create)
        except ValueError:
            raise HTTPException(422, "invalid corpus contract") from None
        if body.maintained:
            raise HTTPException(403, "workloads require fixed corpus membership")
        sources = [SourceRevision(**row.model_dump()) for row in body.sources]
    else:
        registry = service.lifecycle.registry
        with registry.transaction(corpus_id) as tx:
            corpus = tx.get(corpus_id, "corpus", corpus_id)
            if corpus is None:
                raise HTTPException(404, "corpus not found")
            if corpus["maintained"]:
                raise HTTPException(403, "workloads require fixed corpus membership")
            if not corpus["revision"]:
                raise HTTPException(403, "corpus membership has not been captured")
            sources, after = [], ""
            while True:
                page = tx.page(corpus_id, "source", after=after, limit=256)
                sources.extend(SourceRevision(**row["source"]) for _, row in page)
                if len(sources) > 1000:
                    raise HTTPException(403, "workload corpus exceeds admission budget")
                if len(page) < 256:
                    break
                after = page[-1][0]
    authorize_members(principal, sources)


def authorize_members(principal, sources):
    """Check authoritative source descriptors against the captured workload grant."""
    grant = principal.grant or {}
    for source in sources:
        try:
            if source.authority in {"catalog", "dataset"}:
                key = json.loads(source.source_id)
                allowed = (
                    isinstance(key, list)
                    and len(key) == 2
                    and isinstance(key[0], str)
                    and key[0]
                    in grant.get("collections" if source.authority == "catalog" else "datasets", [])
                )
            elif source.authority == "gkb":
                metadata = json.loads(source.metadata_json)
                allowed = metadata.get("project_id", "default") == grant.get("project_id")
            else:
                allowed = False
        except (ValueError, TypeError, AttributeError):
            allowed = False
        if not allowed:
            raise HTTPException(403, "corpus source is outside workload authority")


def authorize_lookup(principal, body):
    """Reject collection probes before accessing catalog state."""
    if body.authority == "dataset" and body.collection not in (principal.grant or {}).get(
        "datasets", []
    ):
        raise HTTPException(403, "dataset is outside workload authority")
    if body.authority == "catalog" and body.collection not in (principal.grant or {}).get(
        "collections", []
    ):
        raise HTTPException(403, "source is outside workload authority")



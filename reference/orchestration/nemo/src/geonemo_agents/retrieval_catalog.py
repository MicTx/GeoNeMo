# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Retrieval capability metadata, also used by the minimal release publisher."""

DESCRIPTIONS = {
    "retrieval_contracts": "Discover enabled retrieval spaces, recipes and profiles.",
    "retrieval_list_corpora": "List scoped fixed corpora in bounded pages.",
    "retrieval_list_sources": "List a bounded page of current authoritative corpus sources.",
    "retrieval_list_artifacts": "List artifact identities and provenance without components.",
    "retrieval_list_jobs": "List a bounded page of this deployment's corpus jobs.",
    "retrieval_resolve_source": (
        "Resolve a catalog record, canonical GKB artifact or admitted dataset member into its "
        "source descriptor and submission key. Copy both unchanged."
    ),
    "retrieval_create_corpus": (
        "Capture a fixed corpus of exact authoritative source revisions "
        "within deployment scope."
    ),
    "retrieval_corpus": (
        "Read corpus coverage; persisted vectors may still be waiting for an index batch."
    ),
    "retrieval_submit": (
        "Queue one source with the deployment's captured embedding model. "
        "Reuse request_id for retries."
    ),
    "retrieval_job": "Read this deployment's exact embedding job and processing stage.",
    "retrieval_job_action": (
        "Pause, resume or cancel this deployment's job. "
        "Retry ambiguous inference only explicitly."
    ),
    "retrieval_search": (
        "Search a scoped fixed corpus with explicit query spaces, freshness and coverage."
    ),
    "retrieval_artifact": (
        "Read a verified original vector and provenance without invoking a model."
    ),
    "retrieval_snapshot": (
        "Publish a complete snapshot only when every required "
        "eligible representation is searchable."
    ),
}
TOOLS = frozenset(DESCRIPTIONS)

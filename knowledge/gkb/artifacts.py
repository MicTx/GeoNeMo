# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Canonical artifact compatibility imports from the portable client package.

The wire model is intentionally single-sourced in ``geonemo-services-client``
so local fakes, Skills, agents, and the server render and hash identical bytes.
"""

from geonemo.client.artifacts import (
    ArtifactDraft,
    DocumentType,
    EvidenceRef,
    Kind,
    KnowledgeArtifact,
    Measure,
    Source,
    UnsafeArtifactIdentifierError,
    Visibility,
    content_hash,
    draft_from_dict,
    new_artifact_id,
    normalize_markdown,
    stable_artifact_id,
    validate_artifact_id,
)

__all__ = [
    "ArtifactDraft",
    "DocumentType",
    "EvidenceRef",
    "Kind",
    "KnowledgeArtifact",
    "Measure",
    "Source",
    "UnsafeArtifactIdentifierError",
    "Visibility",
    "content_hash",
    "draft_from_dict",
    "new_artifact_id",
    "normalize_markdown",
    "stable_artifact_id",
    "validate_artifact_id",
]

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Markdown-first Geospatial Knowledge Base core interfaces.

Optional Postgres, S3, projection, and maintenance components live in their
named modules so importing the canonical artifact model stays dependency-light.
"""

from .artifacts import (
    ArtifactDraft,
    DocumentType,
    EvidenceRef,
    Kind,
    KnowledgeArtifact,
    Measure,
    Source,
    Visibility,
    draft_from_dict,
    new_artifact_id,
    stable_artifact_id,
)
from .query import ArtifactQuery, CanonicalKnowledgeReader, KnowledgeHit, KnowledgeReader
from .repository import FilesystemKnowledgeRepository, KnowledgeRepository, LooseFile, PackRange
from .sink import ContributionResult, KnowledgeSink, RepositoryKnowledgeSink

__all__ = [
    "ArtifactDraft",
    "DocumentType",
    "EvidenceRef",
    "Kind",
    "KnowledgeArtifact",
    "Measure",
    "Source",
    "Visibility",
    "draft_from_dict",
    "new_artifact_id",
    "stable_artifact_id",
    "KnowledgeRepository",
    "FilesystemKnowledgeRepository",
    "LooseFile",
    "PackRange",
    "KnowledgeSink",
    "RepositoryKnowledgeSink",
    "ContributionResult",
    "ArtifactQuery",
    "KnowledgeHit",
    "KnowledgeReader",
    "CanonicalKnowledgeReader",
]

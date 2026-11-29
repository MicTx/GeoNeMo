# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Convenience imports for the toolkit areas' request and response models.

Optional parts keep their models in their own client modules, such as
`geonemo.reference.application.monitoring.client.telemetry`.
"""

from .artifacts import (
    ArtifactDraft,
    EvidenceRef,
    KnowledgeArtifact,
    Measure,
    Source,
)
from .catalog import (
    CatalogFacetRequest,
    CatalogFacetResponse,
    CatalogHit,
    CatalogIngestReceipt,
    CatalogIngestRequest,
    CatalogRecord,
    CatalogRecordBatchRequest,
    CatalogRecordBatchResponse,
    CatalogRecordDraft,
    CatalogSearchRequest,
    CatalogSearchResponse,
    CollectionInfo,
    CollectionList,
    FacetValue,
)
from .discovery import DiscoveryDocument, ServiceCapability, ServiceEndpoints
from .gkb import (
    ArtifactQuery,
    ArtifactQueryResponse,
    ArtifactValidation,
    ContributionReceipt,
    ExtensionValidation,
    KnowledgeHit,
)
from .status import (
    HealthCheck,
    HealthResponse,
    Incident,
    IncidentPage,
    IncidentQuery,
    ProbeState,
    ServiceHistory,
    ServiceStatus,
    StatusHistoryQuery,
    StatusObservation,
    StatusSummary,
    StatusTimelineSegment,
)

__all__ = [
    "ArtifactDraft",
    "ArtifactQuery",
    "ArtifactQueryResponse",
    "ArtifactValidation",
    "CatalogFacetRequest",
    "CatalogFacetResponse",
    "CatalogHit",
    "CatalogIngestReceipt",
    "CatalogIngestRequest",
    "CatalogRecord",
    "CatalogRecordBatchRequest",
    "CatalogRecordBatchResponse",
    "CatalogRecordDraft",
    "CatalogSearchRequest",
    "CatalogSearchResponse",
    "CollectionInfo",
    "CollectionList",
    "ContributionReceipt",
    "DiscoveryDocument",
    "EvidenceRef",
    "ExtensionValidation",
    "FacetValue",
    "HealthCheck",
    "HealthResponse",
    "Incident",
    "IncidentPage",
    "IncidentQuery",
    "KnowledgeArtifact",
    "KnowledgeHit",
    "Measure",
    "ProbeState",
    "ServiceCapability",
    "ServiceEndpoints",
    "ServiceHistory",
    "ServiceStatus",
    "Source",
    "StatusHistoryQuery",
    "StatusObservation",
    "StatusSummary",
    "StatusTimelineSegment",
]

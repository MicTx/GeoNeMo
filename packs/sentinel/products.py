# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Complete Sentinel-2 SAFE products for retrieval (registered in ``part.py``).

Retrieval's catalog source asks the registered product resolver for a record's verified
product. Without the Sentinel pack, retrieval has no SAFE products.
"""

from __future__ import annotations

from typing import Any

from geonemo.client._models import CollectionRecordRef
from geonemo.knowledge.embedding_retrieval.contracts import RetrievalError
from geonemo.packs.sentinel.client.sentinel import VesselSensor
from geonemo.packs.sentinel.resolver import CollectionResolutionError, ManifestCollectionResolver


class SafeProductResolver:
    """Resolve a catalog record to its checksum-verified Sentinel-2 SAFE product."""

    def __init__(self, runtime: Any) -> None:
        self.resolver = ManifestCollectionResolver(runtime)

    def resolve(self, collection: str, record_id: str) -> Any:
        try:
            return self.resolver.resolve(
                VesselSensor.SENTINEL_2,
                CollectionRecordRef(collection=collection, record_id=record_id),
            )
        except CollectionResolutionError:
            raise RetrievalError(
                "UNVERIFIED_SOURCE", "SAFE members could not be verified"
            ) from None

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Clay pack's part: its embedding adapter and its shared-retrieval model.

Core loads this module from the parts list (``geonemo_services.parts``).
"""

from __future__ import annotations


def _embedding_adapter():
    from .adapter import ClayEmbeddingAdapter

    return ClayEmbeddingAdapter()


def attach_gpu_identity(runtime) -> None:
    """The GPU that admits locally hosted Clay embeddings, when the server owns GPUs."""
    service = getattr(runtime, "embedding_service", None)
    if service is not None and getattr(runtime, "gpu_control", None) is not None:
        service.gpu_uuids = getattr(service, "gpu_uuids", {}) | {
            "clay-triton": runtime.settings.clay_gpu_uuid
        }


def _settings():
    from .settings import ClaySettings

    return ClaySettings


def _retrieval_settings():
    from .retrieval_settings import ClayRetrievalSettings

    return ClayRetrievalSettings


def register(registry) -> None:
    registry.add_settings(_settings)
    registry.on_runtime("tools", attach_gpu_identity)
    registry.add_embedding_adapter("clay-triton", _embedding_adapter)
    registry.add_retrieval_model(
        "clay", "geonemo.packs.clay.retrieval", settings=_retrieval_settings
    )

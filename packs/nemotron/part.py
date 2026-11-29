# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Nemotron pack's part: its embedding adapter and its shared-retrieval model.

Core loads this module from the parts list (``geonemo_services.parts``).
"""

from __future__ import annotations


def _embedding_adapter():
    from .adapter import NemotronVLAdapter

    return NemotronVLAdapter()


def _retrieval_settings():
    from .retrieval_settings import NemotronRetrievalSettings

    return NemotronRetrievalSettings


def register(registry) -> None:
    registry.add_embedding_adapter("nemotron-vl", _embedding_adapter)
    registry.add_retrieval_model(
        "nemotron", "geonemo.packs.nemotron.retrieval", settings=_retrieval_settings
    )

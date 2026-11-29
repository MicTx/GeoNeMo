# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Versioned internal event and wake contracts, and the origin of a publication.

The event models are the contracts' (``geonemo.client.source_events``); core
re-exports them. The publication origin stays here: core's GKB event source reads it.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar

from geonemo.client.source_events import Origin, SourceEvent, now

publication_origin: ContextVar[Origin | None] = ContextVar(
    "services_publication_origin", default=None
)


@contextmanager
def publishing(origin: Origin):
    token = publication_origin.set(origin)
    try:
        yield
    finally:
        publication_origin.reset(token)


__all__ = ["Origin", "SourceEvent", "now", "publication_origin", "publishing"]

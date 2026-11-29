# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Request-scoped identity for provider operations invoked by shared services.

The unused ``admitted_binding`` and ``resolve_embedder``, which read the agent store from
core, are gone (#95); embeddings find workload bindings through core/workload_bindings.py.
"""

from contextvars import ContextVar
from typing import Any

current_principal: ContextVar[Any | None] = ContextVar("embedding_principal", default=None)

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dependency-free embedding/retrieval contracts and fixed pipeline.

The exact backend and memory registry are bounded offline reference adapters.
Shared service deployments must supply durable storage and admitted workers.
"""

from .contracts import EmbeddingSpace, PreparedInput, Recipe, Representation, SourceRevision

__all__ = ["EmbeddingSpace", "PreparedInput", "Recipe", "Representation", "SourceRevision"]

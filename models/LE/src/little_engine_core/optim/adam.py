# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Role-aware AdamW built from parameter metadata.

:class:`AdamW` is ``torch.optim.AdamW`` constructed from a model instead of a
parameter list: per-parameter LR and weight decay follow the metadata (role
defaults and declarations), and routing directives are ignored. Its state
dict has exactly ``torch.optim.AdamW``'s format, so checkpoints interoperate
with plain AdamW runs.

    optimizer = AdamW(model, lr=3e-4, weight_decay=0.1)
    print(optimizer.format_overview())

For other PyTorch optimizers, use :func:`params.param_groups`:

    optimizer = SomeOptimizer(param_groups(model, lr=..., weight_decay=...))
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import torch.nn as nn
from torch.optim import AdamW as TorchAdamW

from ..params import (
    MetadataFormat,
    MetadataTables,
    build_param_groups,
    collect_or_copy_metadata,
    format_metadata,
    overview,
    resolve_hyperparameters,
)


class AdamW(TorchAdamW):
    """``torch.optim.AdamW`` with role-aware per-parameter LR and weight decay.

    Takes a model rather than parameters. ``metadata`` defaults to
    ``collect_metadata(model)``; given tables are copied on entry, and
    accessors return copies. Remaining keyword arguments (``betas``, ``eps``,
    ``fused``, ...) pass through to torch's AdamW, and defaults match it.
    """

    def __init__(
        self,
        model: nn.Module,
        lr: float = 1e-3,
        *,
        weight_decay: float = 1e-2,
        metadata: MetadataTables | None = None,
        **kwargs: Any,
    ) -> None:
        tables = collect_or_copy_metadata(model, metadata)
        hyperparameters = resolve_hyperparameters(
            tables, base_lr=lr, base_wd=weight_decay
        )
        super().__init__(
            build_param_groups(model, hyperparameters),
            lr=lr,
            weight_decay=weight_decay,
            **kwargs,
        )
        self._metadata = tables
        self._hyperparameters = hyperparameters
        self._overview = overview(tables, hyperparameters, TorchAdamW)

    @property
    def metadata(self) -> MetadataTables:
        """Copies of the metadata tables this optimizer was built from."""
        return self._metadata.copy()

    @property
    def hyperparameters(self) -> pd.DataFrame:
        """A copy of the per-parameter LR and weight decay table."""
        return self._hyperparameters.copy()

    def overview(self) -> pd.DataFrame:
        """A copy of the per-parameter summary (see :func:`params.overview`)."""
        return self._overview.copy()

    def format_overview(
        self,
        format: MetadataFormat = 'table',
        **kwargs: Any,
    ) -> str:
        return format_metadata(self._overview, format, **kwargs)


__all__ = ['AdamW']

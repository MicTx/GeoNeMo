# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Clay's keys in the shared-retrieval configuration file (decision P133).

Retrieval composes these fields into its ``DeploymentConfig`` when the Clay part is
loaded, so the keys, their values and their checks are the same as before.
"""

from __future__ import annotations

from typing import Annotated, Any

from pydantic import BaseModel, Field


class ClayRetrievalSettings(BaseModel):
    clay_profile_id: str | None = None
    clay_grid_sets: list[Annotated[list[dict], Field(max_length=8)]] = Field(
        default_factory=lambda: [[]], min_length=1, max_length=7
    )

    def retrieval_arguments(self) -> dict[str, Any]:
        """The Clay model's arguments to ``composition.create_model_host``."""
        return {"clay_profile_id": self.clay_profile_id, "clay_grid_sets": self.clay_grid_sets}

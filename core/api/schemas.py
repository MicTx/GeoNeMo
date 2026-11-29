# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Server-side validation for bounded public v1 requests."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from geonemo.client._models import bounded_gkb_json


class ApiModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GkbValidateRequest(ApiModel):
    markdown: str = Field(min_length=1, max_length=1_000_000)


class GkbCommitRequest(ApiModel):
    markdown: str | None = Field(default=None, min_length=1, max_length=1_000_000)
    draft: dict[str, Any] | None = Field(default=None, max_length=128)

    @model_validator(mode="after")
    def exactly_one_representation(self) -> GkbCommitRequest:
        if (self.markdown is None) == (self.draft is None):
            raise ValueError("supply exactly one of markdown or draft")
        if self.draft is not None:
            bounded_gkb_json(self.draft, field_name="GKB draft")
        return self


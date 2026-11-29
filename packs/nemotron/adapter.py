# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Nemotron VL embedding request adapter (OpenAI-compatible, query and passage)."""

from __future__ import annotations

from fastapi import HTTPException


class NemotronVLAdapter:
    def body(self, profile, values, *, is_query, images):
        if is_query and images:
            raise HTTPException(422, "Nemotron VL accepts images as passages, not text queries")
        return {
            "model": profile.model_id,
            "input": values,
            "encoding_format": "float",
            "input_type": "query" if is_query else "passage",
            "modality": "image" if images else "text",
            "truncate": "END",
        }

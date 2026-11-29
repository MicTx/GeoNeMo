# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A bounded text preparer sharing the admitted Nemotron encoder and artifact path."""

from __future__ import annotations

import json
from dataclasses import replace

from geonemo.knowledge.embedding_retrieval.contracts import Recipe, RetrievalError, canonical

from .retrieval import NEMOTRON_SCHEMA, NemotronInputs

TEXT_CHUNKS_PACKAGE = "nemotron-vl-query-passage-end-v1+text-chunks-v1"


def text_chunk_recipe(max_chars):
    """Character windows and whole-text queries are separate, explicit policies."""
    if type(max_chars) is not int or not 64 <= max_chars <= 16384:
        raise ValueError("text chunks require 64..16384 Unicode code points")
    return Recipe(
        "nemotron-text-chunks",
        TEXT_CHUNKS_PACKAGE,
        "text/utf8-v1",
        NEMOTRON_SCHEMA,
        parameters_json=canonical(
            {
                "max_chars": max_chars,
                "overlap": 0,
                "encoding": "utf-8",
                "markdown": "unchanged",
                "query": "whole-text",
            }
        ),
        media_types=("text/plain", "text/markdown"),
    )


class NemotronTextChunks:
    """Preserve consecutive UTF-8 slices, with character and byte provenance.

    This intentionally does not parse Markdown or seek semantic boundaries. Every
    limit is checked before yielding; an oversized document is never truncated.
    Query preparation keeps one whole input, as required by QueryEncoder.
    """

    def __init__(self, *, max_members=256, max_bytes=16 * 1024 * 1024):
        if (
            type(max_members) is not int
            or not 1 <= max_members <= 256
            or type(max_bytes) is not int
            or not 1 <= max_bytes <= 64 * 1024 * 1024
        ):
            raise ValueError("text preparation requires bounded member and byte budgets")
        self.max_members, self.max_bytes = max_members, max_bytes

    def prepare(self, source, content, recipe):
        max_chars = json.loads(recipe.parameters_json).get("max_chars")
        if recipe != text_chunk_recipe(max_chars) or source.media_type not in recipe.media_types:
            raise RetrievalError("INCOMPATIBLE_RECIPE", "text chunk preparation contract differs")
        if not content or len(content) > self.max_bytes:
            raise RetrievalError("BUDGET_EXHAUSTED", "text exceeds preparation byte budget")
        text = content.decode("utf-8")
        query = source.authority == "query"
        if query:
            if len(content) > 65536:
                raise RetrievalError("BUDGET_EXHAUSTED", "text query exceeds model budget")
            width = len(text)
        else:
            width = max_chars
            if (len(text) + width - 1) // width > self.max_members:
                raise RetrievalError("BUDGET_EXHAUSTED", "text exceeds preparation member budget")
        byte_start = 0
        validator = NemotronInputs()
        for start in range(0, len(text), width):
            end = min(start + width, len(text))
            value = text[start:end].encode("utf-8")
            (item,) = validator.prepare(source, value, recipe)
            byte_end = byte_start + len(value)
            locator = canonical(
                {
                    "modality": "text",
                    "start": start,
                    "end": end,
                    "offset_unit": "unicode-code-point",
                    "byte_start": byte_start,
                    "byte_end": byte_end,
                    "byte_encoding": "utf-8",
                }
            )
            yield replace(item, representation=replace(item.representation, locator_json=locator))
            byte_start = byte_end

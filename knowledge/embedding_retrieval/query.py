# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Role-aware transient query preparation and encoding; no corpus or artifact writes."""

from __future__ import annotations

import hashlib
from itertools import islice

from .contracts import RetrievalError, SourceRevision


class QueryEncoder:
    def __init__(self, recipes, preparers, encoders, *, admit):
        self.recipes, self.preparers, self.encoders = recipes, preparers, encoders
        self.admit = admit

    def validate(self, space, media_type=None):
        recipe = self.recipes.get(space.preparation_id)
        supported = {media_type} if media_type is not None else {"text/plain", "text/markdown"}
        if (
            recipe is None
            or not supported.intersection(recipe.media_types)
            or "query" not in space.roles
        ):
            raise RetrievalError(
                "INCOMPATIBLE_SPACE", "space does not admit the requested query preparation"
            )
        preparer = self.preparers.get(recipe.preparer)
        encoder = self.encoders.get(space.id)
        if preparer is None or encoder is None:
            raise RetrievalError("DISABLED_CAPABILITY", "query extensions are unavailable")
        return recipe, preparer, encoder

    def validate_text(self, space):
        return self.validate(space)

    def prepare(self, content, space, grant_id, *, media_type=None):
        recipe, preparer, _ = self.validate(space, media_type)
        maximum = 65536 if media_type is None else 8 * 1024 * 1024
        if not isinstance(content, bytes) or not content or len(content) > maximum:
            raise RetrievalError("BUDGET_EXHAUSTED", "query content exceeds byte budget")
        digest = hashlib.sha256(content).hexdigest()
        input_type = media_type or next(t for t in recipe.media_types if t.startswith("text/"))
        source = SourceRevision("query", digest, digest, input_type)
        with self.admit(grant_id, space, "prepare"):
            prepared = list(islice(preparer.prepare(source, content, recipe), 2))
            if len(prepared) != 1:
                raise RetrievalError(
                    "INCOMPATIBLE_QUERY", "query recipe must emit one representation"
                )
            item = prepared[0]
            if (
                item.representation.source != source
                or item.representation.recipe_id != recipe.id
                or item.representation.schema != recipe.output_schema
            ):
                raise ValueError("query preparer returned incompatible provenance")
            maximum_prepared = 65536 if media_type is None else 16 * 1024 * 1024
            if len(item.value) > maximum_prepared:
                raise RetrievalError("BUDGET_EXHAUSTED", "prepared query exceeds byte budget")
        return prepared

    def encode(self, prepared, space, grant_id):
        encoder = self.encoders.get(space.id)
        if encoder is None:
            raise RetrievalError("DISABLED_CAPABILITY", "query encoder is unavailable")
        if (
            "query" not in space.roles
            or len(prepared) != 1
            or prepared[0].representation.recipe_id != space.preparation_id
        ):
            raise RetrievalError("INCOMPATIBLE_QUERY", "query preparation differs from space")
        with self.admit(grant_id, space, "encode"):
            vectors = encoder.encode(prepared, space, role="query")
            if len(vectors) != 1:
                raise ValueError("query encoder returned an invalid vector count")
            return space.vector(vectors[0])

    def text(self, content, space, grant_id):
        prepared = self.prepare(content.encode("utf-8"), space, grant_id)
        return self.encode(prepared, space, grant_id)

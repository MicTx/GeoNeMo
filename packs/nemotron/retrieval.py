# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Nemotron VL in shared retrieval: its input codec and encoder.

The Nemotron part registers this module as the "nemotron" retrieval model; retrieval's
composition calls ``contribute`` when a deployment enables a Nemotron profile.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json

from geonemo.knowledge.embedding_retrieval.contracts import (
    PreparedInput,
    Recipe,
    Representation,
    RetrievalError,
    canonical,
)

NEMOTRON_SCHEMA = "nemotron-vl-input-v1"


class NemotronInputs:
    """Preserve validated image bytes or UTF-8 text; no implicit raster rendering."""

    def prepare(self, source, content, recipe):
        if recipe.output_schema != NEMOTRON_SCHEMA or source.media_type not in recipe.media_types:
            raise RetrievalError("INCOMPATIBLE_RECIPE", "Nemotron input contract differs")
        locator = {"modality": "text"}
        if source.media_type in {"text/plain", "text/markdown"}:
            value = content.decode("utf-8").encode("utf-8")
            if not value or len(value) > 65536:
                raise RetrievalError("BUDGET_EXHAUSTED", "text input exceeds model budget")
        else:
            from PIL import Image

            formats = {"image/png": "PNG", "image/jpeg": "JPEG", "image/webp": "WEBP"}
            if source.media_type not in formats or not 0 < len(content) <= 8 * 1024 * 1024:
                raise RetrievalError("INCOMPATIBLE_RECIPE", "unsupported image format or size")
            if source.authority == "query":
                raise RetrievalError(
                    "INCOMPATIBLE_QUERY", "Nemotron VL image inputs require document role"
                )
            with Image.open(io.BytesIO(content)) as image:
                if (
                    image.format != formats[source.media_type]
                    or image.width * image.height > 16777216
                ):
                    raise RetrievalError(
                        "INCOMPATIBLE_RECIPE", "image encoding or pixel budget differs"
                    )
                if getattr(image, "n_frames", 1) != 1:
                    raise RetrievalError("INCOMPATIBLE_RECIPE", "animated images are not supported")
                locator = {"modality": "image", "width": image.width, "height": image.height}
                image.verify()
            value = ("data:" + source.media_type + ";base64,").encode() + base64.b64encode(content)
        yield PreparedInput(
            Representation(
                source,
                recipe.id,
                canonical(locator),
                hashlib.sha256(value).hexdigest(),
                recipe.output_schema,
            ),
            value,
        )


class NemotronEncoder:
    def __init__(self, bindings):
        self.bindings = bindings

    def execution_descriptor(self):
        return {"adapter": "nemotron-vl", "protocol": "openai-embeddings"}

    def encode(self, inputs, space, *, role):
        if role not in space.roles or not inputs:
            raise RetrievalError("INCOMPATIBLE_SPACE", "encoder role or batch differs")
        bound = self.bindings.bound(space)
        if bound.profile.adapter != "nemotron-vl":
            raise RetrievalError("INCOMPATIBLE_SPACE", "execution binding is not Nemotron VL")
        if any(item.representation.schema != NEMOTRON_SCHEMA for item in inputs):
            raise RetrievalError("INCOMPATIBLE_RECIPE", "prepared model schema differs")
        modalities = {json.loads(item.representation.locator_json)["modality"] for item in inputs}
        if len(modalities) != 1 or modalities - {"text", "image"}:
            raise RetrievalError(
                "INCOMPATIBLE_RECIPE", "model batch requires one declared modality"
            )
        images = modalities == {"image"}
        if images and role != "document":
            raise RetrievalError("INCOMPATIBLE_QUERY", "Nemotron VL images require document role")
        vectors = []
        for start in range(0, len(inputs), bound.profile.max_batch_size):
            bound = self.bindings.bound(space)
            batch = [
                item.value.decode("utf-8")
                for item in inputs[start : start + bound.profile.max_batch_size]
            ]
            encoded = (
                bound.embed_images(batch)
                if images
                else bound.embed_text(batch, is_query=role == "query")
            )
            vectors.extend(space.vector(vector) for vector in encoded)
        return vectors


# Content queries (search by an encoded source) are not offered for Nemotron spaces.
CONTENT_QUERY_SCHEMAS = frozenset()


def check_arguments(**arguments):
    """Retrieval's composition checks Nemotron's arguments before any model contributes."""
    from .retrieval_settings import check_arguments as check

    check(**arguments)


def contribute(runtime, products, *, profile_id, text_chunk_chars=None, raster_recipe=None, budget):
    """Nemotron's recipes with their preparer and encoder (for retrieval's composition)."""
    from .text import NemotronTextChunks, text_chunk_recipe

    contributions = []
    profile = runtime.embedding_service.profile(profile_id)
    if (
        profile.adapter,
        profile.model_identity,
        profile.model_revision,
        profile.preprocessing_revision,
        profile.dimension,
    ) != (
        "nemotron-vl",
        "nvidia/llama-nemotron-embed-vl-1b-v2",
        "v2",
        "nemotron-vl-query-passage-end-v1",
        2048,
    ):
        raise ValueError("Nemotron profile differs from the supported scientific contract")
    recipe = Recipe(
        "nemotron-inputs",
        profile.preprocessing_revision,
        NEMOTRON_SCHEMA,
        NEMOTRON_SCHEMA,
        media_types=("text/plain", "text/markdown", "image/png", "image/jpeg", "image/webp"),
    )
    contributions.append((profile, recipe, NemotronInputs(), NemotronEncoder, "pooled"))
    if text_chunk_chars is not None:
        contributions.append(
            (
                profile,
                text_chunk_recipe(text_chunk_chars),
                NemotronTextChunks(
                    max_members=budget.representations, max_bytes=budget.prepared_bytes
                ),
                NemotronEncoder,
                "pooled",
            )
        )
    if raster_recipe is not None:
        try:
            import cugeo.raster
        except ImportError:
            raise ValueError(
                "configured raster images require the qualified cuGeo package"
            ) from None

        from .raster_images import CuGeoNemotronImages

        contributions.append(
            (
                profile,
                raster_recipe,
                CuGeoNemotronImages(
                    cugeo.raster,
                    expected_digest=raster_recipe.package_digest,
                    max_bytes=budget.prepared_bytes,
                ),
                NemotronEncoder,
                "pooled",
            )
        )
    return contributions


def raster_image_recipe(package, bands, windows, ranges):
    """The cuGeo raster image recipe that a deployment's ``nemotron_raster`` configures."""
    from .raster_images import raster_image_recipe as build

    return build(package, bands, windows, ranges)

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Clay in shared retrieval: its SAFE recipe, tensor codec and encoder.

The Clay part registers ``contribute`` as the "clay" retrieval model; retrieval's
composition calls it when a deployment enables a Clay profile.
"""

from __future__ import annotations

import hashlib
import json

from geonemo.knowledge.embedding_retrieval.catalog import SAFE_MEDIA_TYPE
from geonemo.knowledge.embedding_retrieval.contracts import (
    PreparedInput,
    Recipe,
    Representation,
    RetrievalError,
    canonical,
)

CLAY_SCHEMA = "clay-s2-tensor-v1"
# Clay spaces accept content queries: search by an encoded SAFE source.
CONTENT_QUERY_SCHEMAS = frozenset({CLAY_SCHEMA})


def pack_clay(chip):
    """Fixed-size little-endian FP32 payload; no pickle, ZIP expansion or JSON tensors."""
    import numpy as np

    from .profile import validate_batch

    validate_batch(chip.pixels[None], chip.time[None], chip.latlon[None])
    return b"".join(
        np.asarray(value, dtype="<f4").tobytes() for value in (chip.pixels, chip.time, chip.latlon)
    )


def unpack_clay(item):
    import numpy as np

    from .preparation import PreparedChip
    from .profile import SPACE_ID

    count = 10 * 256 * 256
    if item.representation.schema != CLAY_SCHEMA or len(item.value) != (count + 8) * 4:
        raise RetrievalError("INCOMPATIBLE_RECIPE", "Clay tensor payload differs")
    values = np.frombuffer(item.value, dtype="<f4")
    return PreparedChip(
        values[:count].reshape(10, 256, 256),
        values[count : count + 4],
        values[count + 4 :],
        json.loads(item.representation.locator_json) | {"space_id": SPACE_ID},
    )


class ClaySafeInputs:
    """Resolve a verified SAFE manifest through Services, then prepare declared grids."""

    def __init__(self, resolve, *, parts=None):
        # parts: the runtime's part registry, which provides the sentinel2 input type.
        self.resolve, self.parts = resolve, parts

    def prepare(self, source, content, recipe):
        from affine import Affine

        from .preparation import ChipGrid, center_grid, prepare_chip
        from .profile import SPACE_ID

        if recipe.output_schema != CLAY_SCHEMA or recipe.package_digest != SPACE_ID:
            raise RetrievalError("INCOMPATIBLE_RECIPE", "Clay scientific preparation differs")
        manifest = self.resolve(source, content)
        parameters = json.loads(recipe.parameters_json)
        if set(parameters) - {"grids"}:
            raise RetrievalError("INCOMPATIBLE_RECIPE", "unknown Clay preparation parameter")
        grids = parameters.get("grids", [])
        if not isinstance(grids, list) or len(grids) > 8:
            raise RetrievalError("BUDGET_EXHAUSTED", "Clay request permits at most eight grids")
        grids = [ChipGrid(row["crs"], Affine(*row["transform"])) for row in grids] or [
            center_grid(manifest, parts=self.parts)
        ]
        for grid in grids:
            try:
                chip = prepare_chip(manifest, grid, parts=self.parts)
            except ValueError:
                raise RetrievalError(
                    "INVALID_SOURCE", "source does not satisfy the Clay preparation contract"
                ) from None
            value = pack_clay(chip)
            yield PreparedInput(
                Representation(
                    source,
                    recipe.id,
                    canonical(chip.provenance),
                    hashlib.sha256(value).hexdigest(),
                    CLAY_SCHEMA,
                ),
                value,
                canonical({"preparation": SPACE_ID, "implementation": "services-safe-v1"}),
            )


class ClayEncoder:
    def __init__(self, bindings):
        self.bindings = bindings

    def execution_descriptor(self):
        return {"adapter": "clay-triton", "protocol": "triton-v2"}

    def encode(self, inputs, space, *, role):
        if role not in space.roles or not inputs:
            raise RetrievalError("INCOMPATIBLE_SPACE", "encoder role or batch differs")
        bound = self.bindings.bound(space)
        if bound.profile.adapter != "clay-triton":
            raise RetrievalError("INCOMPATIBLE_SPACE", "execution binding is not Clay")
        vectors = []
        for start in range(0, len(inputs), bound.profile.max_batch_size):
            bound = self.bindings.bound(space)
            batch = inputs[start : start + bound.profile.max_batch_size]
            vectors.extend(
                space.vector(v) for v in bound.embed_chips([unpack_clay(item) for item in batch])
            )
        return vectors


def contribute(runtime, products, *, profile_id, grid_sets=((),), budget):
    """Clay's recipes, one per grid set, with their preparer and encoder (for composition)."""
    contributions = []
    from affine import Affine

    from .preparation import ChipGrid
    from .profile import CHECKPOINT_SHA256, SPACE_ID

    profile = runtime.embedding_service.profile(profile_id)
    if (
        profile.adapter,
        profile.model_identity,
        profile.model_revision,
        profile.preprocessing_revision,
        profile.dimension,
    ) != (
        "clay-triton",
        "clay-v1.5",
        CHECKPOINT_SHA256,
        SPACE_ID,
        1024,
    ):
        raise ValueError("Clay profile differs from the supported scientific contract")
    if not 1 <= len(grid_sets) <= 7:
        raise ValueError("enable between one and seven Clay preparation contracts")
    for clay_grids in grid_sets:
        if len(clay_grids) > 8:
            raise ValueError("Clay permits at most eight grids")
        count = max(1, len(clay_grids))
        if (
            count > budget.representations
            or count * (10 * 256 * 256 + 8) * 4 > budget.prepared_bytes
        ):
            raise ValueError("Clay grids exceed the configured preparation budget")
        for grid in clay_grids:
            if set(grid) != {"crs", "transform"} or len(grid["transform"]) != 6:
                raise ValueError("Clay grid requires CRS and six affine coefficients")
            ChipGrid(grid["crs"], Affine(*grid["transform"]))
        recipe = Recipe(
            "clay-safe",
            SPACE_ID,
            SAFE_MEDIA_TYPE,
            CLAY_SCHEMA,
            parameters_json=canonical({"grids": list(clay_grids)}),
        )
        contributions.append(
            (
                profile,
                recipe,
                ClaySafeInputs(products.resolve_safe, parts=getattr(runtime, "parts", None)),
                ClayEncoder,
                "raw-cls",
            )
        )
    return contributions

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Clay's fixed tensor codec for shared retrieval (moved from the toolkit's model tests)."""

import hashlib

import pytest

from geonemo.knowledge.embedding_retrieval.contracts import (
    PreparedInput,
    Representation,
    RetrievalError,
    SourceRevision,
)
from geonemo.packs.clay.retrieval import CLAY_SCHEMA, pack_clay, unpack_clay


def test_clay_fixed_tensor_codec_preserves_values_and_rejects_wrong_size():
    import numpy as np

    from geonemo.packs.clay.preparation import PreparedChip

    chip = PreparedChip(
        np.ones((10, 256, 256), dtype="float32"),
        np.asarray([0, 1, 0, 1], dtype="float32"),
        np.asarray([0, 1, 0, 1], dtype="float32"),
        {},
    )
    payload = pack_clay(chip)
    source = SourceRevision("fixture", "chip", "revision", "application/octet-stream")
    item = PreparedInput(
        Representation(source, "recipe", "{}", hashlib.sha256(payload).hexdigest(), CLAY_SCHEMA),
        payload,
    )
    decoded = unpack_clay(item)
    assert np.array_equal(decoded.pixels, chip.pixels)
    assert np.array_equal(decoded.time, chip.time)
    with pytest.raises(RetrievalError, match="payload"):
        unpack_clay(
            PreparedInput(
                Representation(
                    source, "recipe", "{}", hashlib.sha256(b"bad").hexdigest(), CLAY_SCHEMA
                ),
                b"bad",
            )
        )

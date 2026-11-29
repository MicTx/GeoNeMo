# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest

from geonemo.core.record_ids import (
    decode_record_path_id,
    encode_record_path_id,
    record_path_candidates,
)


def test_record_path_id_round_trips_absolute_unicode_path():
    record_id = "/storage/example/scene Δ.tif"
    token = encode_record_path_id(record_id)

    assert token.startswith("b64.")
    assert "/" not in token
    assert decode_record_path_id(token) == record_id


def test_record_path_id_accepts_legacy_segment_and_rejects_malformed_tokens():
    assert decode_record_path_id("scene-1") == "scene-1"
    assert record_path_candidates("b64.YQ") == ("b64.YQ", "a")
    with pytest.raises(ValueError):
        decode_record_path_id("b64.not+urlsafe")
    with pytest.raises(ValueError):
        decode_record_path_id("b64.")

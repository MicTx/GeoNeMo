# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from geonemo.knowledge.collection_layers.fields import MISSING, schema_at, value_at

SCHEMA = {
    "type": "object",
    "properties": {
        "samples": {
            "type": "array",
            "prefixItems": [{"type": "integer"}],
            "items": {"type": "string"},
        }
    },
}


@pytest.mark.parametrize("index", ["²", "١", "٣", "𝟘", "+1", "-1", " 1"])
def test_non_ascii_or_signed_indexes_are_missing_not_errors(index):
    assert value_at({"samples": [1, 2, 3]}, f"/samples/{index}") is MISSING
    assert schema_at(SCHEMA, f"/samples/{index}") is None


def test_ascii_indexes_still_resolve_values_and_schemas():
    assert value_at({"samples": [1, 2, 3]}, "/samples/1") == 2
    assert value_at({"samples": [1, 2, 3]}, "/samples/3") is MISSING
    assert schema_at(SCHEMA, "/samples/0") == {"type": "integer"}
    assert schema_at(SCHEMA, "/samples/7") == {"type": "string"}

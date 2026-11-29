# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A role cannot substitute untested source or dependencies over its shared base."""

import copy

import pytest

from ci.verify_role_image import verify_identity


@pytest.mark.parametrize("field", ["sources", "dependencies"])
def test_role_overlay_rejects_changed_runtime_identity(field):
    identity = {"sources": {"bridge.py": "a" * 64}, "dependencies": {"httpx": "0.28.1"}}
    verify_identity(identity, copy.deepcopy(identity))
    changed = copy.deepcopy(identity)
    changed[field][next(iter(changed[field]))] = "changed"
    with pytest.raises(ValueError, match="verified bridge or runtime"):
        verify_identity(identity, changed)

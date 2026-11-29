# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Knowledge's spatial catalogs behind core's catalog cache."""

from __future__ import annotations

import pytest

from geonemo.core.config import Settings
from geonemo.core.runtime import CATALOG_CACHE_SIZE, ServiceRuntime
from geonemo.knowledge.runtime import SpatialCatalogs


def test_the_runtime_refuses_private_names_and_opens_collections_past_the_cache_size() -> None:
    settings = Settings(
        _env_file=None, catalog_database_url="postgresql://runtime@127.0.0.1:1/catalog"
    )
    runtime = ServiceRuntime(settings=settings, config=None, catalogs=SpatialCatalogs(settings))

    with pytest.raises(ValueError, match="internal embedding collections"):
        runtime.catalog_for_collection("geonemo_emb_" + "a" * 64)
    # Opening a catalog connects to nothing, so this runs offline.
    for index in range(CATALOG_CACHE_SIZE + 1):
        name = f"collection-{index}"
        assert runtime.catalog_for_collection(name).collection == name
    assert len(runtime.catalog_collections()) == CATALOG_CACHE_SIZE

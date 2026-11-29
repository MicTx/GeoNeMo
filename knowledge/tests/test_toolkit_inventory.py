# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The inventory the agent service checks a launch against (decision P156)."""

from types import SimpleNamespace

from geonemo.core.config import Settings
from geonemo.core.parts import PartRegistry
from geonemo.knowledge import part
from geonemo.knowledge.inventory import ToolkitInventory


def _runtime(**values):
    return SimpleNamespace(
        settings=Settings(_env_file=None),
        catalog_collections=set,
        spatial_catalog=SimpleNamespace(collection_counts=lambda **kw: {"north": 3}),
        **values,
    )


def test_registered_datasets_are_retrievals_or_none_without_a_dataset_authority():
    assert ToolkitInventory(_runtime()).registered_datasets() is None
    no_authority = SimpleNamespace(reader=SimpleNamespace(sources={}))
    assert ToolkitInventory(_runtime(retrieval_service=no_authority)).registered_datasets() is None
    service = SimpleNamespace(
        reader=SimpleNamespace(sources={"dataset": SimpleNamespace(configs={"conus": object()})})
    )
    assert ToolkitInventory(_runtime(retrieval_service=service)).registered_datasets() == {"conus"}


def test_ready_collections_are_the_catalog_listing_s_ready_ones():
    from geonemo.knowledge.api.catalog import list_collections

    runtime = _runtime()
    listed = list_collections(runtime).items
    ready = {item.name for item in listed if item.status == "ready"}
    assert "north" in ready
    assert ToolkitInventory(runtime).ready_collections() == ready


def test_knowledge_owns_and_attaches_the_inventory_slot():
    registry = PartRegistry()
    part.register(registry)
    assert "toolkit_inventory" in registry.runtime_slots
    assert "attach_inventory" in [hook.__name__ for hook in registry.runtime_hooks["layers"]]

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Collection authority required by hosted imagery tools.

These are the toolkit's imagery tools. A use case adds its own imagery tools in its tool
requirements (``tool_requirements.py``); callers pass the configured set.
"""

from collections.abc import Iterable

COLLECTION_TOOLS = frozenset(
    {
        "catalog_search",
        "catalog_summary",
        "catalog_extent",
        "catalog_overlap",
        "catalog_record",
        "collection_layers_list",
        "collection_layer_read",
        "ontology_get",
        "ontology_search",
        "media_inspect",
        "catalog_scan",
    }
)


def requires_collections(
    tools: Iterable[str], collection_tools: Iterable[str] = COLLECTION_TOOLS
) -> bool:
    return bool(frozenset(collection_tools).intersection(tools))

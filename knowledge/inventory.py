# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The toolkit inventory that the agent service checks a launch against (P156).

The agent service accepts only the ready collections and registered datasets the toolkit
has. It reads them through ``runtime.toolkit_inventory``, which knowledge attaches, and
does not import knowledge (rule R1). Each read answers as the toolkit API does:

- ``ready_collections`` is what ``GET /v1/catalog/collections`` lists as ready for the
  request's caller;
- ``registered_datasets`` is the dataset IDs that retrieval registers (the ``datasets`` of
  ``GET /v1/retrieval/contracts`` before the caller's grant filters them), or None when
  retrieval has no dataset authority.

Another process could attach an implementation that calls the toolkit API instead.
"""

from __future__ import annotations

from typing import Any


class ToolkitInventory:
    def __init__(self, runtime: Any) -> None:
        self._runtime = runtime

    def ready_collections(self) -> frozenset[str]:
        from .api.catalog import list_collections

        # Every page of the listing: a launch may name any ready collection.
        ready: set[str] = set()
        after = ""
        while True:
            page = list_collections(self._runtime, after=after, limit=None)
            ready.update(item.name for item in page.items if item.status == "ready")
            # Each continuation sorts after the last, so the listing ends.
            if page.next_after is None or page.next_after <= after:
                return frozenset(ready)
            after = page.next_after

    def registered_datasets(self) -> frozenset[str] | None:
        service = getattr(self._runtime, "retrieval_service", None)
        authority = service.reader.sources.get("dataset") if service else None
        return None if authority is None else frozenset(authority.configs)

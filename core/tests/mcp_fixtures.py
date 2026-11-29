# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MCP server test helpers without any optional part.

The synthetic skill catalog, the catalog area and the client holder that the toolkit's,
the parts' and deploy's MCP tests share. The maritime pack's vessel tool tests add their
own vessel area to the client holder.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from geonemo.client.catalog import (
    CatalogHit,
    CatalogRecord,
    CatalogSearchPageResponse,
    CollectionInfo,
)
from geonemo.mcp.catalog import EXPECTED_SKILLS, SkillCatalog


class _CatalogArea:
    def __init__(self) -> None:
        self.calls: list[tuple[str, object]] = []
        self.records = {
            ("allowed", "record-1"): CatalogRecord(
                id="record-1",
                collection="allowed",
                source_uri="catalog://allowed/record-1",
                metadata={"platform": "sentinel-2", "product_type": "S2MSI2A"},
                geometry={"type": "Point", "coordinates": [10.0, 20.0]},
                acquired_at=datetime(2026, 9, 10, tzinfo=UTC),
            )
        }

    def list_collections(self):
        self.calls.append(("list", None))
        return [
            CollectionInfo(name="allowed", record_count=1),
            CollectionInfo(name="denied", record_count=2),
        ]

    def search_page(self, request):
        self.calls.append(("search", request))
        return CatalogSearchPageResponse(
            items=(
                CatalogHit(
                    id="record-1",
                    collection=request.collection,
                    rank=1,
                    metadata={"platform": "sentinel-2"},
                    geometry={"type": "Point", "coordinates": [10.0, 20.0]},
                ),
            ),
            next_cursor="next-page",
            total=2,
        )

    def get_record(self, collection, record_id):
        self.calls.append(("get", (collection, record_id)))
        return self.records.get((collection, record_id))


class _Client:
    def __init__(self, area=None, catalog_area: _CatalogArea | None = None) -> None:
        self.vessel_detection = area
        self.catalog = catalog_area or _CatalogArea()

    def close(self) -> None:
        pass


@pytest.fixture
def catalog(tmp_path: Path) -> SkillCatalog:
    """Create contract-shaped test data without duplicating authored skill definitions."""
    root = tmp_path / "skills"
    for skill in EXPECTED_SKILLS:
        skill_root = root / skill
        (skill_root / "references").mkdir(parents=True)
        title = "Sentinel-2 vessel detection" if "sentinel-2" in skill else skill
        (skill_root / "SKILL.md").write_text(
            f"---\nname: {skill}\n---\n# {title}\n", encoding="utf-8"
        )
        (skill_root / "references" / "tool-contracts.md").write_text(
            "sentinel_2_vessel_detection_start\n", encoding="utf-8"
        )
    imagery_script = root / "geonemo-imagery-discovery" / "scripts"
    imagery_script.mkdir()
    (imagery_script / "analyze_bbox_overlap.py").write_text(
        "def main():\n    return 0\n", encoding="utf-8"
    )
    return SkillCatalog.load(root)

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import hashlib
import os
from pathlib import Path
from typing import Any

import pytest
import yaml

from ci.validate_agent_catalog import agent_definitions
from geonemo_agents.bridge import BridgeScope, GeoNemoBridge
from geonemo_agents.config import APPROVED_SKILLS_COMMIT
from geonemo_agents.services import MediaAsset
from geonemo_agents.skills import ScriptRunner, SkillCatalog

ROOT = Path(__file__).parents[1]
AGENTS = {
    payload["name"]: {
        "tools": tuple(payload["mcp"]["servers"]["geonemo"]["allowed_tools"]),
        "skills": tuple(Path(path).name for path in payload["skills"]["paths"]),
    }
    for payload in (
        yaml.safe_load(path.read_text(encoding="utf-8"))
        for path in (directory / "agent.yaml" for directory in agent_definitions())
    )
}


class _Services:
    def __init__(self, media: MediaAsset, modality: str = "eo") -> None:
        self.media = media
        self.modality = modality
        self.published: list[dict[str, Any]] = []

    async def catalog_record(self, project_id: str, **kwargs: Any) -> dict[str, Any]:
        return {
            "id": kwargs["record_id"],
            "collection": kwargs["collection"],
            "acquired_at": "2026-08-20T00:00:00Z",
            "metadata": {
                "product": "procedural",
                "sensor": "procedural-sensor",
                "modality": self.modality,
            },
        }

    async def media_raster(self, project_id: str, **kwargs: Any) -> MediaAsset:
        return self.media

    async def gkb_publish(self, project_id: str, artifact: dict[str, Any]) -> dict[str, Any]:
        self.published.append(artifact)
        return {"artifact_id": artifact["artifact_id"], "status": "committed"}


class _Detector:
    vision_revision = "procedural-detector/1"
    detector_revision = "procedural-detector/1"
    vision_model_alias = "procedural-detector"

    async def detect_ships(
        self, images: tuple[MediaAsset, ...], **kwargs: Any
    ) -> dict[str, Any]:
        assert len(images) == 1
        return {
            "protocol_revision": kwargs["context"]["protocol_revision"],
            "detections": [{"box": [0.2, 0.2, 0.4, 0.35], "confidence": 0.95}],
            "limitations": ["Procedural detector fixture."],
        }


def _procedural_raster(modality: str) -> bytes:
    import numpy as np
    from rasterio.io import MemoryFile
    from rasterio.transform import from_origin

    height = width = 64
    rows, columns = np.indices((height, width))
    base = ((rows * 3 + columns * 2) % 200 + 20).astype(np.uint8)
    values = (
        np.stack((base, np.roll(base, 3, axis=0), np.roll(base, 5, axis=1)))
        if modality == "eo"
        else base[np.newaxis, :, :]
    )
    with MemoryFile() as memory:
        with memory.open(
            driver="GTiff",
            dtype="uint8",
            count=values.shape[0],
            width=width,
            height=height,
            crs="EPSG:4326",
            transform=from_origin(4.0, 52.0, 0.001, 0.001),
            nodata=0,
        ) as dataset:
            dataset.write(values)
        return memory.read()


def test_real_report_render_and_gkb_only_collaboration() -> None:
    raw_root = os.environ.get("GEONEMO_TEST_BUNDLES_ROOT")
    if not raw_root:
        if os.environ.get("GEONEMO_REQUIRE_TEST_INPUTS"):
            pytest.fail("required materialized bundles are missing")
        pytest.skip("set GEONEMO_TEST_BUNDLES_ROOT to materialized agent bundles")
    bundles = Path(raw_root).resolve()
    media = MediaAsset(
        "unused",
        "unused",
        b"unused",
        "image/tiff",
        hashlib.sha256(b"unused").hexdigest(),
        "unused.tif",
        "manifest",
        "unused",
        "2.0",
        "affine_crs",
        {},
    )

    async def exercise(role: str, draft: dict[str, Any]) -> tuple[dict[str, Any], _Services]:
        bundle = bundles / f"{role}-spec"
        services = _Services(media)
        definition = AGENTS[role]
        bridge = GeoNemoBridge(
            scope=BridgeScope(
                project_id="fixture-project",
                collections=(),
                allowed_tools=definition["tools"],
                skills=definition["skills"],
                run_id=f"{role}-run",
                skills_commit=APPROVED_SKILLS_COMMIT,
                agent_name=role,
                agent_revision="0.1.0",
            ),
            catalog=SkillCatalog(
                bundle / "workspace" / "skills",
                APPROVED_SKILLS_COMMIT,
                definition["skills"],
            ),
            scripts=ScriptRunner(
                timeout_seconds=60,
                memory_bytes=1_073_741_824,
                stdin_bytes=67_108_864,
                stdout_bytes=67_108_864,
                stderr_bytes=1_048_576,
                staged_file_bytes=268_435_456,
                staged_total_bytes=536_870_912,
                artifact_bytes=268_435_456,
                artifact_count=64,
            ),
            services=services,
            provider=None,
            max_media_bytes=8 * 1024 * 1024,
        )
        rendered: dict[str, Any] = {}
        if role == "report-generator":
            rendered = await bridge.render_report(
                {
                    "schema_version": "geonemo-report-fixture/v1",
                    "status": "complete",
                    "derived_from": draft["derived_from"],
                    "limitations": ["Procedural fixture."],
                },
                title="Procedural vessel report",
            )
        await bridge.gkb_publish(draft)
        return rendered, services

    common = {
        "title": "Procedural result",
        "summary": "Derived only from ordinary GKB artifacts.",
        "confidence": 0.8,
        "finding": "EO and SAR evidence agree within the fixture.",
        "valid_time": {"from": "2026-08-20T00:00:00Z", "to": None},
        "derived_from": ["gkb_eo_observation", "gkb_sar_observation"],
        "extensions": {"fixture.example/v1": {"preserved": True}},
    }
    _, fusion_services = asyncio.run(
        exercise("vessel-fusion-analyst", {**common, "kind": "inference"})
    )
    rendered, report_services = asyncio.run(
        exercise(
            "report-generator",
            {**common, "kind": "inference", "document_type": "summary"},
        )
    )

    assert fusion_services.published[0]["derived_from"] == common["derived_from"]
    assert fusion_services.published[0]["extensions"]["fixture.example/v1"]["preserved"]
    assert {artifact["name"] for artifact in rendered["artifacts"]} == {
        "report.html",
        "report.md",
    }
    assert report_services.published[0]["document_type"] == "summary"

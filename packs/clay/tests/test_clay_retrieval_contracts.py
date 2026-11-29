# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run production canary orchestration with real API/SDK and bounded fake computation."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

from geonemo.knowledge.embedding_retrieval.registry import MemoryRegistry
from geonemo.knowledge.spatial_catalog.types import SearchHit

SPEC = importlib.util.spec_from_file_location(
    "retrieval_contracts",
    Path(__file__).resolve().parents[1] / "scripts/smoke-retrieval-contracts.py",
)
contracts = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(contracts)


def test_canary_api_sdk_and_real_worker_without_index_build_admission(tmp_path, monkeypatch):
    rows = {
        row.source_id: SearchHit(
            row.source_id,
            0,
            row.payload
            | {
                "source_checksum": row.source_checksum,
                "acquired_start": row.acquired_start,
                "acquired_end": row.acquired_end,
            },
        )
        for row in contracts.records()
    }
    catalog = SimpleNamespace(
        get_records=lambda keys: [rows[key] for key in keys], source_watermark=lambda: "fixture"
    )
    fixture = contracts.fixture(MemoryRegistry(), catalog, tmp_path)
    monkeypatch.setattr(
        contracts.canary,
        "time",
        SimpleNamespace(monotonic=iter(range(100)).__next__, sleep=lambda _: None),
    )
    try:
        assert contracts.check(fixture)["status"] == "passed"
    finally:
        fixture.client.close()

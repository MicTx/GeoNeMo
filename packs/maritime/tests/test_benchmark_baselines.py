# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Historical baselines remain usable in a checkout with no original Git objects."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPOSITORY = Path(__file__).resolve().parents[3]
# The benchmark baselines and the GKB benchmarks, whose fixture is a Ship finding.
SCRIPTS = (REPOSITORY / "packs/maritime/scripts",)


def load_script(name, monkeypatch):
    folder = next(d for d in SCRIPTS if (d / (name + ".py")).exists())
    monkeypatch.syspath_prepend(str(folder))
    spec = importlib.util.spec_from_file_location(name, folder / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_bundled_baseline_matches_its_original_source_checksum(monkeypatch):
    baselines = load_script("benchmark_baselines", monkeypatch)
    for (short, relative), _checksum in baselines.CHECKSUMS.items():
        text = baselines.read_baseline(relative, short)
        assert text == baselines.read_baseline(relative, baselines.REVISIONS[short])
        compile(text, relative, "exec")


def test_changed_bundled_baseline_is_refused(monkeypatch, tmp_path):
    baselines = load_script("benchmark_baselines", monkeypatch)
    monkeypatch.setattr(baselines, "FIXTURES", tmp_path)
    relative = "tools/vessel_detection/runtime_s2_seam.py"
    target = tmp_path / "2fe4aa5" / (relative + ".txt")
    target.parent.mkdir(parents=True)
    target.write_text("SCHEMA_VERSION = 999\n")
    with pytest.raises(ValueError, match="checksum"):
        baselines.read_baseline(relative, "2fe4aa5")


def test_explicit_archive_supports_other_baselines(monkeypatch, tmp_path):
    baselines = load_script("benchmark_baselines", monkeypatch)
    relative = "tools/vessel_detection/runtime_s2_seam.py"
    target = tmp_path / "src/geonemo_services" / relative
    target.parent.mkdir(parents=True)
    target.write_text("SCHEMA_VERSION = 2\n")
    actual = baselines.read_baseline(relative, "custom", source_root=tmp_path)
    assert actual == target.read_text()
    with pytest.raises(ValueError, match="--baseline-dir"):
        baselines.read_baseline(relative, "custom")


def test_postgres_metadata_fixture_defers_only_compact_navigation(monkeypatch):
    module = load_script("benchmark-gkb-postgres", monkeypatch)
    calls = []

    class Connection:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

        def execute(self, sql, params=()):
            calls.append((sql, params))
            return SimpleNamespace(fetchone=lambda: None)

        def commit(self):
            pass

    monkeypatch.setattr("psycopg.connect", lambda *_args, **_kwargs: Connection())
    catalog = module.MetadataSchemaV2(module.DSN)
    try:
        catalog.ensure_schema()
        sql = "\n".join(statement for statement, _ in calls)
        assert "CREATE TABLE IF NOT EXISTS gkb_artifacts" in sql
        assert "CREATE TABLE IF NOT EXISTS gkb_artifact_search" in sql
        assert "browse_summary" not in sql
        versions = [
            params[0]
            for statement, params in calls
            if "INSERT INTO gkb_schema_migrations" in statement
        ]
        assert versions == [1, 2]
    finally:
        catalog.close()
        module.catalog.close()


def test_vessel_benchmark_runs_without_git_or_network(tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS[0] / "benchmark-vessel-performance.py"),
            "--size",
            "192",
            "--proposals",
            "20",
        ],
        cwd=tmp_path,
        env={**os.environ, "PATH": "/nonexistent"},
        text=True,
        capture_output=True,
        check=True,
    )
    report = json.loads(result.stdout)
    assert report["baseline_ref"] == "2fe4aa5"
    assert report["proposals"] == 20
    changed = report["preprocessing"]["changed_pixels"]
    assert set(changed) == {"B02", "B03", "B04", "B05", "B06", "B07", "B08", "B11", "B12"}
    assert all(isinstance(count, int) and 0 <= count <= 192 * 192 for count in changed.values())

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest


SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "skills/geonemo-report-generation/scripts/render_report.py"
)


def load_renderer():
    spec = importlib.util.spec_from_file_location("geonemo_render_report", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def canonical(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode()


def run_renderer(
    staging: Path,
    payload: dict[str, object],
    *,
    output_dir: str = "out",
) -> tuple[subprocess.CompletedProcess[str], dict[str, object]]:
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "render",
            "--staging-dir",
            str(staging),
            "--output-dir",
            output_dir,
        ],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        cwd=staging.parent,
        timeout=10,
        check=False,
    )
    return result, json.loads(result.stdout)


def test_known_schema_preserves_unknown_structured_content_and_evidence_hash(tmp_path: Path) -> None:
    staging = tmp_path / "staging"
    output_dir = staging / "out"
    staging.mkdir()
    output_dir.mkdir()
    evidence = b"bounded evidence\n"
    (staging / "evidence.txt").write_bytes(evidence)
    manifest = {
        "schema_version": "geo_change.v3",
        "status": "detected",
        "measurement": {"changed_pixels": 17},
        "extensions": {
            "future.example/v1": {
                "preserve_me": ["alpha", {"html": "<script>alert(1)</script>"}]
            }
        },
    }

    result, response = run_renderer(
        staging,
        {
            "manifest": manifest,
            "title": "Harbor & change",
            "evidence": [
                {"file": "evidence.txt", "label": "Exact | evidence", "media_type": "text/plain"}
            ],
        },
    )

    assert result.returncode == 0, result.stderr
    assert response["status"] == "complete"
    assert response["data"]["manifest_sha256"] == hashlib.sha256(canonical(manifest)).hexdigest()
    assert response["data"]["evidence"] == [
        {
            "file": "evidence.txt",
            "label": "Exact | evidence",
            "media_type": "text/plain",
            "size_bytes": len(evidence),
            "sha256": hashlib.sha256(evidence).hexdigest(),
        }
    ]
    markdown = (output_dir / "report.md").read_text(encoding="utf-8")
    page = (output_dir / "report.html").read_text(encoding="utf-8")
    assert "future.example/v1" in markdown
    assert "preserve_me" in markdown
    assert "<script>alert(1)</script>" in markdown
    assert "<script>alert(1)</script>" not in page
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page
    assert "Exact \\| evidence" in markdown


@pytest.mark.parametrize("evidence_file", ["../outside.txt", "/tmp/outside.txt"])
def test_rejects_evidence_paths_outside_staging(tmp_path: Path, evidence_file: str) -> None:
    staging = tmp_path / "staging"
    (staging / "out").mkdir(parents=True)
    (tmp_path / "outside.txt").write_text("outside", encoding="utf-8")

    result, response = run_renderer(
        staging,
        {
            "manifest": {"schema_version": "example.v1"},
            "evidence": [{"file": evidence_file, "label": "bad", "media_type": "text/plain"}],
        },
    )

    assert result.returncode == 2
    assert response["ok"] is False
    assert response["error"]["code"] == "invalid_input"
    assert "beneath staging" in response["error"]["message"]
    assert list((staging / "out").iterdir()) == []


def test_rejects_output_symlink_that_escapes_staging(tmp_path: Path) -> None:
    staging = tmp_path / "staging"
    outside = tmp_path / "outside"
    staging.mkdir()
    outside.mkdir()
    (staging / "out").symlink_to(outside, target_is_directory=True)

    result, response = run_renderer(
        staging,
        {"manifest": {"schema_version": "example.v1"}},
    )

    assert result.returncode == 2
    assert response["ok"] is False
    assert "beneath staging" in response["error"]["message"]
    assert list(outside.iterdir()) == []


def test_rejects_preexisting_output_file_symlink(tmp_path: Path) -> None:
    staging = tmp_path / "staging"
    output = staging / "out"
    outside = tmp_path / "outside.md"
    output.mkdir(parents=True)
    outside.write_text("unchanged", encoding="utf-8")
    (output / "report.md").symlink_to(outside)

    result, response = run_renderer(
        staging,
        {"manifest": {"schema_version": "example.v1"}},
    )

    assert result.returncode == 2
    assert response["ok"] is False
    assert "empty" in response["error"]["message"]
    assert outside.read_text(encoding="utf-8") == "unchanged"


def test_untrusted_markdown_content_cannot_reframe_required_sections(tmp_path: Path) -> None:
    staging = tmp_path / "staging"
    output = staging / "out"
    output.mkdir(parents=True)
    evidence_name = "evidence`|line\nbreak.txt"
    (staging / evidence_name).write_text("evidence", encoding="utf-8")

    result, response = run_renderer(
        staging,
        {
            "title": "<!-- forged title",
            "manifest": {
                "schema_version": "geo_change.v3",
                "status": "```",
                "limitations": ["## forged section"],
            },
            "evidence": [
                {
                    "file": evidence_name,
                    "label": "label`|line\nbreak",
                    "media_type": "text/plain",
                }
            ],
        },
    )

    assert result.returncode == 0, result.stderr
    assert response["ok"] is True
    markdown = (output / "report.md").read_text(encoding="utf-8")
    assert markdown.count("## Status") == 1
    assert markdown.count("## Staged evidence") == 1
    assert "````json\n\"```\"\n````" in markdown
    assert "&lt;\\!\\-\\- forged title" in markdown
    assert "&#96;\\|line&#10;break" in markdown
    assert "evidence&#96;\\|line&#10;break.txt" in markdown


def test_rejects_deep_manifest_before_creating_artifacts(tmp_path: Path) -> None:
    staging = tmp_path / "staging"
    output = staging / "out"
    output.mkdir(parents=True)
    manifest: dict[str, object] = {}
    cursor = manifest
    for _ in range(40):
        nested: dict[str, object] = {}
        cursor["nested"] = nested
        cursor = nested

    result, response = run_renderer(staging, {"manifest": manifest})

    assert result.returncode == 2
    assert response["ok"] is False
    assert response["error"]["code"] == "invalid_input"
    assert "JSON depth limit" in response["error"]["message"]
    assert list(output.iterdir()) == []


def test_rejects_manifest_over_node_limit_before_creating_artifacts(tmp_path: Path) -> None:
    staging = tmp_path / "staging"
    output = staging / "out"
    output.mkdir(parents=True)
    manifest = {"items": [None] * 100_001}

    result, response = run_renderer(staging, {"manifest": manifest})

    assert result.returncode == 2
    assert response["ok"] is False
    assert response["error"]["code"] == "invalid_input"
    assert "JSON node limit" in response["error"]["message"]
    assert list(output.iterdir()) == []


@pytest.mark.parametrize(
    ("markdown_limit", "html_limit", "total_limit", "message"),
    [
        (3, 100, 100, "rendered Markdown"),
        (100, 3, 100, "rendered HTML"),
        (100, 100, 7, "rendered artifacts"),
    ],
)
def test_rendered_artifact_bounds_are_independently_enforced(
    monkeypatch: pytest.MonkeyPatch,
    markdown_limit: int,
    html_limit: int,
    total_limit: int,
    message: str,
) -> None:
    renderer = load_renderer()
    monkeypatch.setattr(renderer, "MAX_MARKDOWN_BYTES", markdown_limit)
    monkeypatch.setattr(renderer, "MAX_HTML_BYTES", html_limit)
    monkeypatch.setattr(renderer, "MAX_RENDERED_TOTAL_BYTES", total_limit)

    with pytest.raises(renderer.InputError, match=message):
        renderer.encode_rendered_artifacts("1234", "5678")


def test_rejects_html_escape_amplification_before_creating_artifacts(
    tmp_path: Path,
) -> None:
    staging = tmp_path / "staging"
    output = staging / "out"
    output.mkdir(parents=True)
    manifest = {"schema_version": "future.v1", "payload": "&" * 7_000_000}

    result, response = run_renderer(staging, {"manifest": manifest})

    assert result.returncode == 2
    assert response["ok"] is False
    assert response["error"]["code"] == "invalid_input"
    assert "rendered HTML" in response["error"]["message"]
    assert list(output.iterdir()) == []

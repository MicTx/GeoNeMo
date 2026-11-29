# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from pathlib import Path

import pytest
from conftest import TEST_COMMIT

from geonemo_agents.skills import EXPECTED_SKILLS, ScriptRunner, SkillCatalog, SkillError


def test_skill_catalog_is_progressive_and_digest_bound(skills_root: Path) -> None:
    catalog = SkillCatalog(skills_root, TEST_COMMIT)

    assert len(catalog.descriptors) == len(EXPECTED_SKILLS)
    active = catalog.activate("geonemo-change-analysis")

    assert active.descriptor.name == "geonemo-change-analysis"
    assert active.references["references/provider-guidance.md"] == (
        "Versioned provider guidance for geonemo-change-analysis.\n"
    )
    protocol = active.provider_protocol("comparison")
    assert protocol.revision == "geonemo-change-vision/v1"
    assert protocol.system_prompt == "Comparison system prompt."
    assert protocol.response_schema["properties"]["protocol_revision"] == {
        "const": "geonemo-change-vision/v1"
    }
    assert len(active.digest) == 64


def test_selected_skill_subset_keeps_unselected_reviewed_skills_inaccessible(
    skills_root: Path,
) -> None:
    catalog = SkillCatalog(skills_root, TEST_COMMIT, ("geonemo-gkb-publish",))
    assert [item.name for item in catalog.descriptors] == ["geonemo-gkb-publish"]
    assert catalog.activate("geonemo-gkb-publish").descriptor.name == "geonemo-gkb-publish"
    with pytest.raises(SkillError, match="not installed"):
        catalog.activate("geonemo-ship-knowledge")


def test_selected_skill_subset_still_rejects_unknown_installed_skill(skills_root: Path) -> None:
    extra = skills_root / "unreviewed"
    extra.mkdir()
    (extra / "SKILL.md").write_text("---\nname: unreviewed\ndescription: unknown\n---\n")
    with pytest.raises(SkillError, match="unreviewed"):
        _ = SkillCatalog(skills_root, TEST_COMMIT, ("geonemo-gkb-publish",)).descriptors


def test_skill_catalog_rejects_revision_mismatch(skills_root: Path) -> None:
    with pytest.raises(SkillError, match="revision"):
        _ = SkillCatalog(skills_root, "b" * 40).descriptors


def test_provider_protocol_requires_skill_owned_schema(skills_root: Path) -> None:
    reference = (
        skills_root / "geonemo-change-analysis" / "references" / "vision-comparison-provider.md"
    )
    text = reference.read_text(encoding="utf-8")
    reference.write_text(text.split("## Response JSON Schema", 1)[0], encoding="utf-8")
    skill = SkillCatalog(skills_root, TEST_COMMIT).activate("geonemo-change-analysis")

    with pytest.raises(SkillError, match="response schema"):
        skill.provider_protocol("comparison")


def test_script_runner_uses_owned_staging_and_collects_artifacts(
    skills_root: Path, tmp_path: Path
) -> None:
    script_dir = skills_root / "geonemo-report-generation" / "scripts"
    script_dir.mkdir()
    script = script_dir / "render_report.py"
    script.write_text(
        """from __future__ import annotations
import argparse, json, os, pathlib, sys
parser = argparse.ArgumentParser()
sub = parser.add_subparsers(dest='command', required=True)
render = sub.add_parser('render')
render.add_argument('--staging-dir', required=True)
render.add_argument('--output-dir', required=True)
args = parser.parse_args()
assert all(os.environ[name] == '1' for name in (
    'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
    'NUMEXPR_NUM_THREADS', 'GDAL_NUM_THREADS'))
request = json.load(sys.stdin)
assert '_runtime' not in request
root = pathlib.Path(args.staging_dir).resolve()
output = (root / args.output_dir).resolve()
assert output.parent == root
(output / 'report.md').write_text(request['title'], encoding='utf-8')
json.dump({
    'ok': True,
    'status': 'complete',
    'data': {'title': request['title']},
    'warnings': [],
    'truncated': False,
    'provenance': {'implementation': 'test'},
}, sys.stdout)
""",
        encoding="utf-8",
    )
    skill = SkillCatalog(skills_root, TEST_COMMIT).activate("geonemo-report-generation")
    runner = ScriptRunner(
        timeout_seconds=5,
        memory_bytes=512 * 1024 * 1024,
        stdin_bytes=1024 * 1024,
        stdout_bytes=1024 * 1024,
        stderr_bytes=64 * 1024,
        staged_file_bytes=8 * 1024 * 1024,
        staged_total_bytes=16 * 1024 * 1024,
        artifact_bytes=8 * 1024 * 1024,
        artifact_count=64,
        work_root=tmp_path,
    )

    result = runner.run(
        skill,
        "render_report",
        {"title": "Bounded report"},
        subcommand="render",
    )

    assert result.data == {"title": "Bounded report"}
    assert result.artifacts[0].name == "report.md"
    assert result.artifacts[0].content == b"Bounded report"


def test_script_runner_preserves_inert_path_text_and_rejects_unlisted_scripts(
    skills_root: Path, tmp_path: Path
) -> None:
    skill = SkillCatalog(skills_root, TEST_COMMIT).activate("geonemo-report-generation")
    runner = ScriptRunner(
        timeout_seconds=5,
        memory_bytes=512 * 1024 * 1024,
        stdin_bytes=1024 * 1024,
        stdout_bytes=1024 * 1024,
        stderr_bytes=64 * 1024,
        staged_file_bytes=8 * 1024 * 1024,
        staged_total_bytes=16 * 1024 * 1024,
        artifact_bytes=8 * 1024 * 1024,
        artifact_count=64,
        work_root=tmp_path,
    )

    script_dir = skills_root / "geonemo-report-generation" / "scripts"
    script_dir.mkdir()
    (script_dir / "render_report.py").write_text(
        """import argparse, json, sys
parser = argparse.ArgumentParser()
parser.add_argument('command')
parser.add_argument('--staging-dir')
parser.add_argument('--output-dir')
parser.parse_args()
payload = json.load(sys.stdin)
json.dump({'ok': True, 'status': 'complete', 'data': payload, 'warnings': [],
           'truncated': False, 'provenance': {}}, sys.stdout)
""",
        encoding="utf-8",
    )
    result = runner.run(
        skill,
        "render_report",
        {"manifest": {"source_path": "/evidence/string-is-not-opened"}},
        subcommand="render",
    )
    assert result.data["manifest"]["source_path"] == "/evidence/string-is-not-opened"
    with pytest.raises(SkillError, match="not allowed"):
        runner.run(skill, "arbitrary.py", json.loads("{}"))


def test_script_runner_separates_staged_stdout_and_artifact_bounds(
    skills_root: Path, tmp_path: Path
) -> None:
    script_dir = skills_root / "geonemo-report-generation" / "scripts"
    script_dir.mkdir()
    (script_dir / "render_report.py").write_text(
        """from __future__ import annotations
import argparse, json, pathlib, sys
parser = argparse.ArgumentParser()
sub = parser.add_subparsers(dest='command', required=True)
render = sub.add_parser('render')
render.add_argument('--staging-dir', required=True)
render.add_argument('--output-dir', required=True)
args = parser.parse_args()
root = pathlib.Path(args.staging_dir)
assert (root / 'input' / 'large.bin').stat().st_size == 5 * 1024 * 1024
output = root / args.output_dir
for index in range(64):
    (output / f'artifact-{index:02d}.txt').write_text(str(index), encoding='utf-8')
json.dump({'ok': True, 'status': 'complete', 'data': {}, 'warnings': [],
           'truncated': False, 'provenance': {'implementation': 'test'}}, sys.stdout)
""",
        encoding="utf-8",
    )
    skill = SkillCatalog(skills_root, TEST_COMMIT).activate("geonemo-report-generation")
    runner = ScriptRunner(
        timeout_seconds=5,
        memory_bytes=512 * 1024 * 1024,
        stdin_bytes=1024,
        stdout_bytes=4096,
        stderr_bytes=4096,
        staged_file_bytes=8 * 1024 * 1024,
        staged_total_bytes=8 * 1024 * 1024,
        artifact_bytes=1024 * 1024,
        artifact_count=64,
        work_root=tmp_path,
    )

    result = runner.run(
        skill,
        "render_report",
        {},
        subcommand="render",
        staged_files={"large.bin": b"x" * (5 * 1024 * 1024)},
    )

    assert len(result.artifacts) == 64


@pytest.mark.parametrize(
    "operation",
    [
        "from pathlib import Path; Path('/etc/passwd').read_bytes()",
        "import socket; socket.socket()",
        "import subprocess; subprocess.run(['/bin/true'], check=True)",
    ],
)
def test_script_runner_blocks_filesystem_network_and_child_process_escape(
    skills_root: Path, tmp_path: Path, operation: str
) -> None:
    script_dir = skills_root / "geonemo-report-generation" / "scripts"
    script_dir.mkdir()
    (script_dir / "render_report.py").write_text(
        "import argparse\n"
        "parser = argparse.ArgumentParser()\n"
        "parser.add_argument('command')\n"
        "parser.add_argument('--staging-dir')\n"
        "parser.add_argument('--output-dir')\n"
        "parser.parse_args()\n"
        f"{operation}\n",
        encoding="utf-8",
    )
    skill = SkillCatalog(skills_root, TEST_COMMIT).activate("geonemo-report-generation")
    runner = ScriptRunner(
        timeout_seconds=5,
        memory_bytes=512 * 1024 * 1024,
        stdin_bytes=1024,
        stdout_bytes=4096,
        stderr_bytes=64 * 1024,
        staged_file_bytes=8 * 1024 * 1024,
        staged_total_bytes=8 * 1024 * 1024,
        artifact_bytes=8 * 1024 * 1024,
        artifact_count=64,
        work_root=tmp_path,
    )

    with pytest.raises(SkillError, match="skill script failed"):
        runner.run(skill, "render_report", {}, subcommand="render")


def test_pep723_script_uses_the_prebuilt_platform_environment(
    skills_root: Path, tmp_path: Path
) -> None:
    script_dir = skills_root / "geonemo-report-generation" / "scripts"
    script_dir.mkdir()
    (script_dir / "render_report.py").write_text(
        """#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
import argparse, json, sys
parser = argparse.ArgumentParser()
parser.add_argument('command')
parser.add_argument('--staging-dir')
parser.add_argument('--output-dir')
parser.parse_args()
json.dump({'ok': True, 'status': 'complete', 'data': {'locked': True}, 'warnings': [],
           'truncated': False, 'provenance': {'implementation': 'test'}}, sys.stdout)
""",
        encoding="utf-8",
    )
    skill = SkillCatalog(skills_root, TEST_COMMIT).activate("geonemo-report-generation")
    runner = ScriptRunner(
        timeout_seconds=5,
        memory_bytes=512 * 1024 * 1024,
        stdin_bytes=1024,
        stdout_bytes=4096,
        stderr_bytes=4096,
        staged_file_bytes=8 * 1024 * 1024,
        staged_total_bytes=8 * 1024 * 1024,
        artifact_bytes=8 * 1024 * 1024,
        artifact_count=64,
        work_root=tmp_path,
    )

    result = runner.run(skill, "render_report", {}, subcommand="render")

    assert result.data == {"locked": True}

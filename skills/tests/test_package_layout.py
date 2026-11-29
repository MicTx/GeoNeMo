# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ast
import json
from pathlib import Path
import re

import yaml


ROOT = Path(__file__).parents[1]
SKILLS_ROOT = ROOT / "skills"
# The toolkit's skills. Optional parts call these checks with their own skills and
# expectations, so every check takes the skills directory as an argument.
EXPECTED_SCRIPTS = {
    "geonemo-api-credentials": set(),
    "geonemo-mcp-credentials": set(),
    "geonemo-imagery-discovery": {
        "analyze_bbox_overlap.py",
        "select_region_footprints.py",
        "verify_raster_overlap.py",
    },
    "geonemo-change-analysis": {"analyze_change.py"},
    "geonemo-gkb-research": set(),
    "geonemo-gkb-publish": {"assess_measurements.py"},
    "geonemo-report-generation": {"render_report.py"},
}
EXPECTED_LOCKS = {
    "geonemo-api-credentials": set(),
    "geonemo-mcp-credentials": set(),
    "geonemo-change-analysis": {"analyze_change.py.lock"},
    "geonemo-gkb-publish": set(),
    "geonemo-gkb-research": set(),
    "geonemo-imagery-discovery": {
        "verify_raster_overlap.py.lock", "select_region_footprints.py.lock"
    },
    "geonemo-report-generation": set(),
}
WEB_ASSET_SUFFIXES = {".gif", ".jpeg", ".jpg", ".png", ".svg", ".webp"}
MAX_DOCUMENT_BYTES = 1024 * 1024
MAX_ASSET_BYTES = 10 * 1024 * 1024
MAX_ASSET_PACKAGE_BYTES = 25 * 1024 * 1024


def discovered_skills(root: Path = SKILLS_ROOT) -> dict[str, Path]:
    return {
        skill_file.parent.name: skill_file.parent
        for skill_file in root.glob("geonemo-*/SKILL.md")
    }


def test_repository_contains_exactly_the_reviewed_skills(
    root: Path = SKILLS_ROOT, expected_scripts: dict[str, set[str]] = EXPECTED_SCRIPTS
) -> None:
    assert set(discovered_skills(root)) == set(expected_scripts)


def test_skill_packages_have_instruction_first_layout(root: Path = SKILLS_ROOT) -> None:
    for name, skill in discovered_skills(root).items():
        allowed_top_level = {
            "SKILL.md",
            "skill-card.md",
            "references",
            "scripts",
            "evals",
            "docs",
            "assets",
            # Each skill carries the Skills license and notice (ci/marking/README.md).
            "LICENSE",
            "NOTICE",
        }
        assert {path.name for path in skill.iterdir()} <= allowed_top_level
        assert not any(path.is_symlink() for path in skill.rglob("*"))
        assert (skill / "skill-card.md").is_file(), f"{name}: missing skill-card.md"
        assert (skill / "evals/scenarios.json").is_file(), f"{name}: missing deterministic scenarios"
        eval_inventory = {
            path.relative_to(skill / "evals").as_posix()
            for path in (skill / "evals").rglob("*")
            if path.is_file()
        }
        assert eval_inventory == {"scenarios.json"}, f"{name}: unreviewed evaluation asset"
        assert any((skill / "references").glob("**/*.md")), f"{name}: missing references"
        assert all(path.suffix == ".md" for path in (skill / "references").rglob("*") if path.is_file())
        for documentation_root in (skill / "references", skill / "docs"):
            if not documentation_root.exists():
                continue
            assert documentation_root.is_dir(), f"{name}: documentation root must be a directory"
            for path in documentation_root.rglob("*"):
                if path.is_file():
                    assert path.suffix == ".md", f"{name}: documentation must be Markdown"
                    assert path.stat().st_size <= MAX_DOCUMENT_BYTES, f"{name}: documentation file is unbounded"
        assets_root = skill / "assets"
        if assets_root.exists():
            assert assets_root.is_dir(), f"{name}: assets root must be a directory"
            asset_files = [path for path in assets_root.rglob("*") if path.is_file()]
            assert all(path.suffix.lower() in WEB_ASSET_SUFFIXES for path in asset_files), (
                f"{name}: assets must use a reviewed web-image format"
            )
            assert all(path.stat().st_size <= MAX_ASSET_BYTES for path in asset_files), (
                f"{name}: an asset exceeds 10 MiB"
            )
            assert sum(path.stat().st_size for path in asset_files) <= MAX_ASSET_PACKAGE_BYTES, (
                f"{name}: asset package exceeds 25 MiB"
            )
        assert not (skill / "tests").exists(), f"{name}: tests belong in repository-level script_tests"

        raw = (skill / "SKILL.md").read_text(encoding="utf-8")
        assert raw.startswith("---\n")
        frontmatter = yaml.safe_load(raw.split("---", 2)[1])
        assert frontmatter["name"] == name
        assert isinstance(frontmatter.get("description"), str)
        assert frontmatter["description"].strip()
        metadata = frontmatter.get("metadata")
        assert isinstance(metadata, dict)
        # The author is the organization, never a personal contact.
        author = metadata.get("author")
        assert isinstance(author, str) and author.strip(), f"{name}: metadata.author is required"
        assert not re.search(r"[<>@]", author), f"{name}: author must not be a personal contact"


def test_skill_test_documents_are_bounded_and_reference_only_packaged_scripts(
    root: Path = SKILLS_ROOT, expected_scripts: dict[str, set[str]] = EXPECTED_SCRIPTS
) -> None:
    repository_ids: set[str] = set()
    for name, skill in discovered_skills(root).items():
        path = skill / "evals/scenarios.json"
        assert path.stat().st_size <= 256 * 1024
        document = json.loads(path.read_text(encoding="utf-8"))
        assert set(document) == {"schema_version", "skill_name", "cases"}
        assert document["schema_version"] == "skill-test/v1"
        assert document["skill_name"] == name
        assert {case["category"] for case in document["cases"]} == {
            "success", "failure", "non_activation"
        }
        for case in document["cases"]:
            assert case["id"] not in repository_ids
            repository_ids.add(case["id"])
            assert case["reference_trace"]
            assert case["mutants"]
            for trace in [case["reference_trace"], *(item["trace"] for item in case["mutants"])]:
                for call in trace["calls"]:
                    if call["tool"] == "run_skill_script":
                        assert call["arguments"]["script"] in expected_scripts[name]


def test_only_reviewed_one_shot_scripts_are_present(
    root: Path = SKILLS_ROOT,
    expected_scripts: dict[str, set[str]] = EXPECTED_SCRIPTS,
    expected_locks: dict[str, set[str]] = EXPECTED_LOCKS,
) -> None:
    for name, expected in expected_scripts.items():
        skill = discovered_skills(root)[name]
        scripts_root = skill / "scripts"
        generated_bytecode = (
            [
                path
                for path in scripts_root.rglob("*")
                if "__pycache__" in path.parts or path.suffix in {".pyc", ".pyo"}
            ]
            if scripts_root.is_dir()
            else []
        )
        assert not generated_bytecode, f"{name}: generated bytecode must not be packaged"
        actual = (
            {
                path.relative_to(scripts_root).as_posix()
                for path in scripts_root.rglob("*")
                if (path.is_file() or path.is_symlink())
            }
            if scripts_root.is_dir()
            else set()
        )
        assert actual == expected | expected_locks[name]
        if scripts_root.exists():
            assert not any(path.is_symlink() for path in scripts_root.rglob("*"))


def test_pep723_scripts_have_adjacent_locks_and_no_orphan_locks(root: Path = SKILLS_ROOT) -> None:
    for skill in discovered_skills(root).values():
        scripts_root = skill / "scripts"
        if not scripts_root.exists():
            continue
        for script in scripts_root.glob("*.py"):
            has_metadata = "# /// script" in script.read_text(encoding="utf-8")
            lock = script.with_suffix(script.suffix + ".lock")
            assert lock.exists() == has_metadata, (
                f"{script.relative_to(root.parent)}: PEP 723 metadata and adjacent lock must be paired"
            )
        assert {
            path.name.removesuffix(".lock") for path in scripts_root.glob("*.py.lock")
        } <= {path.name for path in scripts_root.glob("*.py")}


def test_scripts_do_not_import_other_skills_or_repository_runtime(root: Path = SKILLS_ROOT) -> None:
    for skill in discovered_skills(root).values():
        for source in skill.glob("scripts/**/*.py"):
            tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
            imports = []
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imports.extend(alias.name for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imports.append(node.module)
            assert not any(
                name == "agent_harness"
                or name.startswith("agent_harness.")
                or name == "geonemo_agents"
                or name.startswith("geonemo_agents.")
                or name == "geonemo_services_client"
                or name.startswith("geonemo_services_client.")
                for name in imports
            ), f"{source.relative_to(root.parent)} imports a host runtime"
            assert "sys.path.append" not in source.read_text(encoding="utf-8")

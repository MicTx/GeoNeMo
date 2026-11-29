# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from pathlib import Path
import re

import yaml


ROOT = Path(__file__).parents[1]
SKILLS_ROOT = ROOT / "skills"
# The toolkit's skills with an example page. Optional parts call these checks with theirs.
SKILLS = {
    "geonemo-api-credentials",
    "geonemo-mcp-credentials",
    "geonemo-change-analysis",
    "geonemo-gkb-publish",
    "geonemo-gkb-research",
    "geonemo-imagery-discovery",
    "geonemo-report-generation",
}
REQUIRED_SECTIONS = {
    "## What this demonstrates",
    "## Example input",
    "## Workflow",
    "## Example output",
    "## Human-readable result",
    "## Limitations",
    "## Reproduce",
}
JSON_FENCE = re.compile(r"```json\s*\n(.*?)\n```", re.DOTALL)


def example_page(skill_name: str, root: Path = SKILLS_ROOT) -> Path:
    return root / skill_name / "references" / "examples.md"


def test_every_skill_has_one_published_example_page(
    root: Path = SKILLS_ROOT, skills: set[str] = SKILLS
) -> None:
    pages = {
        path.parents[1].name
        for path in root.glob("geonemo-*/references/examples.md")
    }
    assert pages == skills


def test_example_pages_are_linked_and_structurally_complete(
    root: Path = SKILLS_ROOT, skills: set[str] = SKILLS
) -> None:
    for skill_name in sorted(skills):
        page = example_page(skill_name, root)
        source = page.read_text(encoding="utf-8")
        assert source.startswith("---\n"), f"{skill_name}: examples require title frontmatter"
        frontmatter = yaml.safe_load(source.split("---", 2)[1])
        assert set(frontmatter) == {"title"}, f"{skill_name}: examples frontmatter is not minimal"
        assert isinstance(frontmatter["title"], str) and frontmatter["title"].strip()
        missing = REQUIRED_SECTIONS - set(source.splitlines())
        assert not missing, f"{skill_name}: missing example sections: {sorted(missing)}"
        skill_source = (page.parents[1] / "SKILL.md").read_text(encoding="utf-8")
        assert "references/examples.md" in skill_source, f"{skill_name}: SKILL.md does not link examples"


def test_all_documented_json_inputs_and_outputs_are_machine_parseable(
    root: Path = SKILLS_ROOT, skills: set[str] = SKILLS
) -> None:
    for skill_name in sorted(skills):
        source = example_page(skill_name, root).read_text(encoding="utf-8")
        blocks = JSON_FENCE.findall(source)
        assert len(blocks) >= 2, f"{skill_name}: expected input and output JSON"
        for index, block in enumerate(blocks):
            try:
                json.loads(block)
            except json.JSONDecodeError as exc:
                raise AssertionError(
                    f"{skill_name}: JSON fence {index + 1} is not executable documentation"
                ) from exc


def test_gkb_research_example_preserves_typed_exact_read_and_lineage() -> None:
    source = example_page("geonemo-gkb-research").read_text(encoding="utf-8")
    blocks = [json.loads(block) for block in JSON_FENCE.findall(source)]
    fixture, result = blocks[1], blocks[2]
    exact = {item["artifact_id"]: item for item in fixture["exact_reads"]}
    current_id = result["current_artifact_id"]
    current = exact[current_id]
    measure = current["measures"]["peak_depth"]
    assert result["current_finding"]["value"] == measure["value"]
    assert result["current_finding"]["unit"] == measure["unit"]
    assert result["current_finding"]["method"] == measure["method"]
    assert result["current_finding"]["finding"] == current["finding"]
    assert result["current_finding"]["content_hash"] == current["content_hash"]
    assert result["lineage"][current_id]["supersedes"] == current["supersedes"]
    assert result["discovery"]["scope"] == fixture["discovery"]["scope"]
    assert result["discovery"]["ranking_basis"] == fixture["discovery"]["ranking_basis"]

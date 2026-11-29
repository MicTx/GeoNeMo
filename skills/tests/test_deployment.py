# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).parents[1]


def pipeline() -> dict[str, object]:
    return yaml.safe_load((ROOT / ".gitlab-ci.yml").read_text(encoding="utf-8"))


def test_standalone_catalog_runtime_and_deployment_are_retired() -> None:
    jobs = pipeline()
    retired = {
        "catalog_identity",
        "mcp_test",
        "image_build",
        "image_publish",
    }
    assert retired.isdisjoint(jobs)
    # The standalone deployment and smoke jobs were named after their host.
    assert not any(name.startswith(("deploy_", "smoke_")) for name in jobs)
    assert not any(
        path.is_file()
        and not {".pytest_cache", ".venv", "__pycache__"}.intersection(path.parts)
        for path in (ROOT / "mcp").rglob("*")
    )

    searchable = [ROOT / ".gitlab-ci.yml", ROOT / "README.md", ROOT / "docs"]
    sources = []
    for path in searchable:
        if path.is_file():
            sources.append(path.read_text(encoding="utf-8"))
        else:
            sources.extend(
                item.read_text(encoding="utf-8")
                for item in path.rglob("*.md")
                if item.is_file()
            )
    joined = "\n".join(sources)
    assert "mcp/deploy-" not in joined
    assert "catalog_identity" not in joined


def test_deterministic_contracts_are_the_only_blocking_skill_behavior_gate() -> None:
    jobs = pipeline()
    assert jobs["stages"] == ["validate", "build", "deploy"]
    for retired in ("skill_evaluator_contracts", "evaluator_lock", "evaluator_image_build", "skill_evaluator_release"):
        assert retired not in jobs
    gate = jobs["skill_contracts"]
    assert gate["stage"] == "validate"
    assert gate["needs"] == [{"job": "skills_install", "artifacts": True}]
    assert "allow_failure" not in gate
    source = "\n".join(gate["script"])
    assert "tests/skill_contracts.py" in source
    assert "artifacts/installed-skills/.agents/skills" in source
    assert "tests/run_standalone_script_smokes.py" in source
    forbidden = ("SKILL_EVAL", "OPENAI", ".nvidia.com", "docker ", "cuda", "retry")
    assert not any(token.casefold() in str(gate).casefold() for token in forbidden)


def test_live_agent_signal_is_manual_or_scheduled_and_non_blocking() -> None:
    jobs = pipeline()
    job = jobs["skill_agent_signal"]
    script = "\n".join(job["script"])
    assert "tests/run_skill_agent_signal.py" in script
    assert "artifacts/installed-skills/.agents/skills" in script
    assert job["timeout"] == "45m"
    assert job["rules"] == [
        {"if": '$CI_PIPELINE_SOURCE == "schedule"', "allow_failure": True},
        {"if": "$CI_COMMIT_BRANCH == $CI_DEFAULT_BRANCH", "when": "manual", "allow_failure": True},
        {"when": "never"},
    ]


def test_catalog_artifact_is_data_only_and_the_site_is_built_by_the_root_pipeline() -> None:
    jobs = pipeline()
    catalog = jobs["catalog_artifact_image"]
    script = "\n".join(catalog["script"])
    assert "catalog/Dockerfile" in script
    assert "$CI_COMMIT_SHA" in script
    assert "docker push" in script
    assert "catalog-image-digest.txt" in script

    dockerfile = (ROOT / "catalog" / "Dockerfile").read_text(encoding="utf-8")
    dockerignore = (ROOT / "catalog" / "Dockerfile.dockerignore").read_text(
        encoding="utf-8"
    )
    assert "FROM scratch" in dockerfile
    assert "COPY skills/ /catalog/" in dockerfile
    assert "skills/*/evals/" in dockerignore

    # The documentation site is built and published by the root pipeline (ci/docs.yml).
    assert "docs_build" not in jobs
    assert "pages" not in jobs


def test_harbor_runtime_and_model_judges_are_absent() -> None:
    assert not any(path.is_file() for path in (ROOT / "ci/skillevaluator").rglob("*"))
    assert not (ROOT / "ci/launch-skillevaluator-release.sh").exists()
    assert not (ROOT / "ci/run-skillevaluator-release.sh").exists()
    tracked_sources = [
        ROOT / ".gitlab-ci.yml",
        ROOT / "tests/skill_contracts.py",
        ROOT / "tests/run_skill_agent_signal.py",
    ]
    text = "\n".join(
        path.read_text(encoding="utf-8")
        for root in tracked_sources
        for path in ([root] if root.is_file() else root.rglob("*.py"))
    )
    assert "pass@k" not in text
    assert "ragas" not in text.casefold()
    assert "skillevaluator" not in text.casefold()


def test_catalog_artifact_excludes_generated_bytecode() -> None:
    ignored = (ROOT / "catalog/Dockerfile.dockerignore").read_text()
    assert "skills/**/__pycache__/" in ignored
    assert "skills/**/*.pyc" in ignored
    assert "skills/**/*.pyo" in ignored


def test_catalog_and_site_hold_the_toolkit_skills_plus_listed_parts(tmp_path: Path) -> None:
    jobs = pipeline()
    command = "sh catalog/assemble.sh artifacts/catalog-context"
    catalog_script = "\n".join(jobs["catalog_artifact_image"]["script"])
    assert command in catalog_script
    assert '-t "$catalog" artifacts/catalog-context' in catalog_script
    # The documentation site's build job counts the same set (ci/docs.yml).
    site = yaml.safe_load((ROOT.parent / "ci/docs.yml").read_text(encoding="utf-8"))
    assert "sh skills/catalog/assemble.sh artifacts/catalog-context" in site["docs_build"]["script"]
    subprocess.run(["sh", str(ROOT / "catalog/assemble.sh"), str(tmp_path / "catalog")], check=True)
    assembled = {path.parent.name for path in (tmp_path / "catalog/skills").glob("*/SKILL.md")}
    expected = {path.parent.name for path in (ROOT / "skills").glob("*/SKILL.md")}
    listed = yaml.safe_load((ROOT.parent / "deploy/production/parts.yaml").read_text())
    for part in listed["parts"]:
        if part.get("skills"):
            folder = ROOT.parent / part["skills"]
            expected |= {path.parent.name for path in folder.glob("*/SKILL.md")}
    assert len(expected) > len(list((ROOT / "skills").glob("*/SKILL.md")))
    assert assembled == expected
    assert (tmp_path / "catalog/.dockerignore").read_text() == (
        ROOT / "catalog/Dockerfile.dockerignore"
    ).read_text()


@pytest.mark.parametrize(
    ("selected", "parts"),
    [
        ((), ("maritime", "agent-service")),
        (("maritime",), ("maritime",)),
        (("agent-service",), ("agent-service",)),
    ],
)
def test_catalog_reads_each_part_entry_in_any_key_order(
    tmp_path: Path, selected: tuple[str, ...], parts: tuple[str, ...]
) -> None:
    folders = {
        "maritime": "packs/maritime/skills",
        "agent-service": "reference/orchestration/templates/skills",
    }
    listed = tmp_path / "parts.yaml"
    listed.write_text(
        "schema: geonemo.parts/v1\n"
        "parts:\n"
        "  - module: geonemo.packs.maritime.vessel_detection.part\n"
        "    skills: packs/maritime/skills  # the pack's skills\n"
        "    name: maritime\n"
        "  - {module: geonemo.reference.orchestration.agent_service.part, "
        "skills: reference/orchestration/templates/skills, name: agent-service}\n"
        "  - module: geonemo.packs.sentinel.part\n"
        "    name: sentinel\n"
        "providers:\n"
        "  agent_orchestration: nemo\n"
    )
    output = tmp_path / "catalog"
    subprocess.run(
        ["sh", str(ROOT / "catalog/assemble.sh"), str(output), *selected],
        check=True,
        env={**os.environ, "GEONEMO_SKILLS_PARTS_LIST": str(listed)},
    )
    assembled = {path.parent.name for path in (output / "skills").glob("*/SKILL.md")}
    expected = {path.parent.name for path in (ROOT / "skills").glob("*/SKILL.md")}
    for part in parts:
        expected |= {
            path.parent.name for path in (ROOT.parent / folders[part]).glob("*/SKILL.md")
        }
    assert assembled == expected

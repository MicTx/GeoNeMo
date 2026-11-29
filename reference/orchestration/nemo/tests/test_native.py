# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest
import yaml

from ci.validate_agent_catalog import agent_definitions
from geonemo_agents.native import (
    MAX_EXPORT_BYTES,
    NativeAgentError,
    export_native_agent,
    load_native_agent,
    new_native_agent,
)

ROOT = Path(__file__).parents[1]
TEMPLATES = {directory.name: directory for directory in agent_definitions()}


def _exportable_tree(tmp_path: Path, template: str = "eo-vessel-observer-spec") -> Path:
    root = tmp_path / template
    root.mkdir()
    source = TEMPLATES[template] / "agent.yaml"
    (root / "agent.yaml").write_bytes(source.read_bytes())
    definition = load_native_agent(root)
    library = root / "workspace" / "skills"
    library.mkdir(parents=True)
    (library / "SKILL.md").write_text("---\nname: compatibility-root\n---\n", encoding="utf-8")
    for skill in definition.skills:
        directory = library / skill
        directory.mkdir()
        (directory / "SKILL.md").write_text(
            f"---\nname: {skill}\ndescription: test\n---\n", encoding="utf-8"
        )
    return root


def test_checked_in_agents_declare_authoritative_native_metadata() -> None:
    definitions = [
        load_native_agent(path.parent)
        for path in (directory / "agent.yaml" for directory in agent_definitions())
    ]

    assert len(definitions) >= 4
    assert all(definition.skills for definition in definitions)
    assert all(definition.allowed_tools for definition in definitions)


def test_export_is_byte_reproducible_and_contains_only_native_tree(tmp_path: Path) -> None:
    root = _exportable_tree(tmp_path)
    (root / "pyproject.toml").write_text("must not be transported\n", encoding="utf-8")
    (root / "src").mkdir()
    (root / "src" / "sitecustomize.py").write_text("# reviewed runtime hook\n")
    (root / "src" / "__init__.py").write_text("# packaged runtime module\n")
    (root / "geonemo-scope.json").write_text("private scope")
    first = export_native_agent(root, tmp_path / "first.tar.gz")
    second = export_native_agent(root, tmp_path / "second.tar.gz")

    assert first.read_bytes() == second.read_bytes()
    with tarfile.open(first, "r:gz") as archive:
        members = archive.getmembers()
        names = {member.name.rstrip("/") for member in members}
        assert "agent.yaml" in names
        assert "workspace/skills/geonemo-sentinel-2-vessel-detection/SKILL.md" in names
        assert "src/sitecustomize.py" in names
        assert "src/__init__.py" in names
        assert "geonemo-scope.json" not in names
        assert "pyproject.toml" not in names
        assert all(
            member.uid == 0 and member.gid == 0 and member.mtime == 0 for member in members
        )
        assert all(not member.issym() and not member.islnk() for member in members)


def test_export_rejects_symlink_binary_and_oversized_content(tmp_path: Path) -> None:
    root = _exportable_tree(tmp_path)
    skill = root / "workspace" / "skills" / "geonemo-sentinel-2-vessel-detection"
    (skill / "linked.md").symlink_to(skill / "SKILL.md")
    with pytest.raises(NativeAgentError, match="symlink"):
        export_native_agent(root, tmp_path / "symlink.tar.gz")
    (skill / "linked.md").unlink()

    (skill / "nested.zip").write_text("not really an archive", encoding="utf-8")
    with pytest.raises(NativeAgentError, match="nested archive"):
        export_native_agent(root, tmp_path / "nested.tar.gz")
    (skill / "nested.zip").unlink()

    (skill / "binary.dat").write_bytes(b"\xff")
    with pytest.raises(NativeAgentError, match="UTF-8"):
        export_native_agent(root, tmp_path / "binary.tar.gz")
    (skill / "binary.dat").write_text("x" * MAX_EXPORT_BYTES, encoding="utf-8")
    with pytest.raises(NativeAgentError, match="uncompressed bytes"):
        export_native_agent(root, tmp_path / "large.tar.gz")


def test_packaged_skills_must_exactly_match_native_metadata(tmp_path: Path) -> None:
    root = _exportable_tree(tmp_path, "report-generator-spec")
    extra = root / "workspace" / "skills" / "surprise-skill"
    extra.mkdir()
    (extra / "SKILL.md").write_text("surprise\n", encoding="utf-8")

    with pytest.raises(NativeAgentError, match="unassigned: surprise-skill"):
        load_native_agent(root, require_packaged_skills=True)


def test_new_native_agent_uses_native_schema_and_arbitrary_name(tmp_path: Path) -> None:
    root = new_native_agent(tmp_path / "weather-prototype-spec")
    payload = yaml.safe_load((root / "agent.yaml").read_text(encoding="utf-8"))

    assert payload["config_format"] == "nemo-agents-spec-v1"
    assert payload["name"] == "weather-prototype"
    assert payload["mcp"]["servers"]["geonemo"]["args"] == [
        "--scope-file",
        "/tmp/nemo/geonemo-scope.json",
    ]
    assert payload["telemetry"]["provider"] == "relay"
    endpoint = payload["telemetry"]["opentelemetry"]["endpoints"][0]
    assert endpoint == {
        "type": "openinference",
        "transport": "grpc",
        "service_name": "weather-prototype",
        "service_namespace": "geonemo",
    }
    definition = load_native_agent(root)
    assert definition.name == "weather-prototype"


def test_source_export_materializes_only_assigned_pinned_skills(tmp_path: Path) -> None:
    (tmp_path / "skills.commit").write_text(f"{'a' * 40}\n", encoding="utf-8")
    root = new_native_agent(tmp_path / "agents" / "research-prototype-spec")
    checkout = tmp_path / "skills-checkout"
    skill = checkout / "skills" / "geonemo-gkb-research"
    skill.mkdir(parents=True)
    (checkout / "REVISION").write_text(f"{'a' * 40}\n", encoding="utf-8")
    (skill / "SKILL.md").write_text(
        "---\nname: geonemo-gkb-research\ndescription: test\n---\n", encoding="utf-8"
    )

    output = export_native_agent(root, tmp_path / "source.tar.gz", skills_root=checkout)

    with tarfile.open(output, "r:gz") as archive:
        names = {member.name for member in archive.getmembers()}
    assert "workspace/REVISION" in names
    assert "workspace/skills/geonemo-gkb-research/SKILL.md" in names


def test_external_source_export_pins_the_supplied_checkout(tmp_path: Path) -> None:
    root = new_native_agent(tmp_path / "external" / "research-prototype-spec")
    checkout = tmp_path / "skills-checkout"
    skill = checkout / "skills" / "geonemo-gkb-research"
    skill.mkdir(parents=True)
    revision = "b" * 40
    (checkout / "REVISION").write_text(f"{revision}\n", encoding="utf-8")
    (skill / "SKILL.md").write_text(
        "---\nname: geonemo-gkb-research\ndescription: test\n---\n", encoding="utf-8"
    )

    output = export_native_agent(root, tmp_path / "external.tar.gz", skills_root=checkout)

    with tarfile.open(output, "r:gz") as archive:
        assert archive.extractfile("workspace/REVISION").read() == f"{revision}\n".encode()


@pytest.mark.parametrize("template", sorted(TEMPLATES))
def test_locked_package_projection_never_changes_canonical_definition(
    tmp_path: Path, template: str
) -> None:
    release = _exportable_tree(tmp_path, template)
    shutil.copytree(ROOT / "src", release / "src", ignore=shutil.ignore_patterns("__pycache__"))
    canonical = (release / "agent.yaml").read_bytes()
    output = tmp_path / "package-context"

    subprocess.run(
        [
            sys.executable,
            str(ROOT / "ci" / "render_package_context.py"),
            "--release-root",
            str(release),
            "--output-root",
            str(output),
        ],
        check=True,
        env={"PYTHONPATH": str(ROOT / "src")},
    )

    assert (release / "agent.yaml").read_bytes() == canonical
    projected = yaml.safe_load((output / "agent.yaml").read_text(encoding="utf-8"))
    assert "allowed_tools" not in projected["mcp"]["servers"]["geonemo"]
    assert projected["models"]["default"]["base_url"] == "http://127.0.0.1:9/v1"
    assert (
        projected["telemetry"]["opentelemetry"]["endpoints"][0]["endpoint"]
        == "http://127.0.0.1:9"
    )

    archive_path = export_native_agent(release, tmp_path / "portable.tar.gz")
    with tarfile.open(archive_path, "r:gz") as archive:
        assert archive.extractfile("agent.yaml").read() == canonical
        assert (
            archive.extractfile("src/geonemo_agents/trace_context.py").read()
            == (ROOT / "src/geonemo_agents/trace_context.py").read_bytes()
        )
    with pytest.raises(NativeAgentError, match="provider endpoints"):
        export_native_agent(output, tmp_path / "projection.tar.gz")

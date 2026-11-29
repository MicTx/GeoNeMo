# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The MCP tool families live in their parts and bring their skills (#99, decision P121)."""

from pathlib import Path

import pytest

from geonemo.mcp import catalog, families


def skills_root(tmp_path: Path, names) -> Path:
    for name in names:
        (tmp_path / name).mkdir()
        (tmp_path / name / "SKILL.md").write_text(f"# {name}\n")
    return tmp_path


def test_the_families_are_the_parts_modules_and_bring_their_skills():
    loaded = families.load_families()
    if catalog.PARTIAL_FAMILIES:
        # A light geonemo-mcp install without the parts (P121): the catalog test below
        # covers it; this test needs every default family.
        pytest.skip("not every default tool family is installed")
    assert [module.__name__ for module in loaded] == list(families.DEFAULT_FAMILIES)
    assert not catalog.PARTIAL_FAMILIES
    assert families.tool_names(loaded, "SKILLS") == {
        "geonemo-sentinel-1-vessel-detection",
        "geonemo-sentinel-2-vessel-detection",
        "geonemo-ship-knowledge",
    }
    assert families.tool_names(loaded, "EXECUTION_SKILLS") == {"geonemo-agent-execution"}
    assert catalog.EXPECTED_SKILLS == catalog.TOOLKIT_SKILLS | families.tool_names(loaded, "SKILLS")
    # The MCP package itself holds no family.
    source = Path(families.__file__).parent
    assert not (source / "vessel_tools.py").exists() and not (source / "agent_tools.py").exists()


def test_a_missing_family_is_skipped():
    families.load_families.cache_clear()
    try:
        assert families.load_families(("geonemo.packs.absent.mcp.tools",)) == ()
    finally:
        families.load_families.cache_clear()


def test_with_every_family_an_unexpected_skill_is_refused(tmp_path):
    if catalog.PARTIAL_FAMILIES:
        pytest.skip("not every default tool family is installed (design section 2.7)")
    root = skills_root(tmp_path, [*catalog.EXPECTED_SKILLS, "unreviewed"])
    with pytest.raises(RuntimeError, match="invalid skill catalog artifact"):
        catalog.SkillCatalog.load(root)


def test_without_a_family_its_parts_skills_are_left_out(tmp_path, monkeypatch):
    # geonemo-mcp installed without the parts: only the toolkit's skills are expected, and
    # the bundled catalog's part skills are not served.
    toolkit = catalog.TOOLKIT_SKILLS
    complete = toolkit | {"geonemo-api-credentials", "geonemo-mcp-credentials"}
    monkeypatch.setattr(catalog, "PARTIAL_FAMILIES", True)
    monkeypatch.setattr(catalog, "EXPECTED_SKILLS", toolkit)
    monkeypatch.setattr(catalog, "EXECUTION_CATALOG_SKILLS", complete - toolkit)
    monkeypatch.setattr(catalog, "SUPPORTED_SKILL_CATALOGS", (toolkit, complete))
    root = skills_root(tmp_path, [*complete, "geonemo-ship-knowledge", "geonemo-agent-execution"])
    loaded = catalog.SkillCatalog.load(root)
    assert set(loaded.skills) == complete
    with pytest.raises(FileNotFoundError):
        loaded.read("geonemo-ship-knowledge")
    # The toolkit's own skills are still required.
    (root / "geonemo-gkb-publish" / "SKILL.md").unlink()
    with pytest.raises(RuntimeError, match="missing"):
        catalog.SkillCatalog.load(root)

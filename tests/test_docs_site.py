# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The documentation site's collector (docs/_ext/geonemo_parts.py) and configuration.

These run without Sphinx: the collector's functions are plain Python, and docs/conf.py is
only executed for its settings. The strict site build itself is the docs_build CI job.
"""

import importlib.util
import runpy
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("geonemo_parts", ROOT / "docs/_ext/geonemo_parts.py")
PARTS = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
sys.modules[SPEC.name] = PARTS
SPEC.loader.exec_module(PARTS)
SKILLS = ROOT / "skills/skills"


def make_skill(root: Path, name: str = "geonemo-example") -> Path:
    skill = root / name
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text(f"---\nname: {name}\ndescription: Does it.\n---\n# Example\n")
    return skill


class SkillDocumentTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.tmp = Path(temp.name)

    def test_all_repository_skill_markdown_is_discovered(self):
        discovered = PARTS.discover_skill_documents(SKILLS)
        expected_skills = {
            path.name
            for path in SKILLS.glob("geonemo-*")
            if path.is_dir() and (path / "SKILL.md").is_file()
        }
        self.assertTrue(expected_skills)
        self.assertEqual(set(discovered), expected_skills)
        for name, documents in discovered.items():
            sources = {document.source.relative_to(SKILLS).as_posix() for document in documents}
            self.assertIn(f"{name}/SKILL.md", sources)
            self.assertIn(f"{name}/skill-card.md", sources)
            expected = {
                path.relative_to(SKILLS).as_posix()
                for path in (SKILLS / name).glob("references/**/*.md")
            }
            self.assertLessEqual(expected, sources)

    def test_new_reference_requires_no_navigation_registration(self):
        skill = make_skill(self.tmp)
        reference = skill / "references/new-guidance.md"
        reference.parent.mkdir()
        reference.write_text("# New guidance\n")
        documents = PARTS.discover_skill_documents(self.tmp)[skill.name]
        self.assertTrue(any(document.source == reference for document in documents))

    def test_optional_docs_use_frontmatter_titles_without_registration(self):
        skill = make_skill(self.tmp)
        guide = skill / "docs/operator-guide.md"
        guide.parent.mkdir()
        guide.write_text("---\ntitle: Operational readiness\n---\n# Guide\n")
        documents = PARTS.discover_skill_documents(self.tmp)[skill.name]
        document = next(item for item in documents if item.source == guide)
        self.assertEqual(
            document.destination, Path("skills/geonemo-example/docs/operator-guide.md")
        )
        self.assertEqual(document.title, "Operational readiness")

    def test_titles_fall_back_to_the_file_name(self):
        skill = make_skill(self.tmp)
        (skill / "references").mkdir()
        (skill / "references/tool-contracts.md").write_text("# x\n")
        titles = {
            document.destination.name: document.title
            for document in PARTS.discover_skill_documents(self.tmp)[skill.name]
        }
        self.assertEqual(titles["SKILL.md"], "Example")
        self.assertEqual(titles["tool-contracts.md"], "x")

    def test_title_rule(self):
        self.assertEqual(PARTS.title_words("gkb-api_url"), "GKB API URL")
        self.assertEqual(PARTS.title_words("discovery-and-recovery"), "Discovery And Recovery")
        self.assertEqual(PARTS.title_words("sentinel-1-sar"), "Sentinel-1 SAR")
        self.assertEqual(PARTS.skill_display_name("geonemo-gkb-research"), "GKB Research")
        self.assertEqual(
            PARTS.skill_display_name("geonemo-sentinel-2-vessel-detection"),
            "Sentinel-2 Vessel Detection",
        )
        skill = make_skill(self.tmp)
        (skill / "skill-card.md").write_text("# GeoNeMo Example skill card\n")
        (skill / "references").mkdir()
        (skill / "references/gkb-api.md").write_text("no heading here\n")
        (skill / "references/titled.md").write_text("```\n# not a title\n```\n# Real title\n")
        titles = {
            document.destination.name: document.title
            for document in PARTS.discover_skill_documents(self.tmp)[skill.name]
        }
        self.assertEqual(titles["skill-card.md"], "Skill card")
        self.assertEqual(titles["gkb-api.md"], "GKB API")
        self.assertEqual(titles["titled.md"], "Real title")
        for title in titles.values():
            self.assertNotIn("References /", title)

    def test_executable_and_test_markdown_is_not_published(self):
        skill = make_skill(self.tmp)
        for directory in ("scripts", "tests", "evals"):
            path = skill / directory / "fixture.md"
            path.parent.mkdir()
            path.write_text("not public\n")
        documents = PARTS.discover_skill_documents(self.tmp)[skill.name]
        self.assertEqual({document.source.name for document in documents}, {"SKILL.md"})

    def test_symlink_escape_is_rejected(self):
        skill = make_skill(self.tmp)
        outside = self.tmp / "outside.md"
        outside.write_text("secret\n")
        reference = skill / "references/escape.md"
        reference.parent.mkdir()
        try:
            reference.symlink_to(outside)
        except OSError:
            self.skipTest("symlinks unavailable")
        with self.assertRaisesRegex(ValueError, "symlink"):
            PARTS.discover_skill_documents(self.tmp)

    def test_case_colliding_routes_are_rejected(self):
        skill = make_skill(self.tmp)
        references = skill / "references"
        references.mkdir()
        (references / "Policy.md").write_text("one\n")
        (references / "policy.md").write_text("two\n")
        if len({path.name for path in references.iterdir()}) < 2:
            self.skipTest("case-insensitive file system")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            PARTS.discover_skill_documents(self.tmp)

    def test_assets_are_limited_to_web_images_under_assets(self):
        skill = make_skill(self.tmp)
        (skill / "assets").mkdir()
        (skill / "assets/figure.png").write_bytes(b"png")
        (skill / "other.png").write_bytes(b"not collected")
        assets = PARTS.discover_skill_assets(self.tmp)
        self.assertEqual(
            assets,
            [(skill / "assets/figure.png", Path("skills/geonemo-example/assets/figure.png"))],
        )
        (skill / "assets/run.sh").write_text("echo\n")
        with self.assertRaisesRegex(ValueError, "unsupported"):
            PARTS.discover_skill_assets(self.tmp)

    def test_an_oversized_asset_is_rejected(self):
        skill = make_skill(self.tmp)
        (skill / "assets").mkdir()
        (skill / "assets/big.png").write_bytes(b"x")
        original = PARTS.MAX_ASSET_BYTES
        PARTS.MAX_ASSET_BYTES = 0
        self.addCleanup(setattr, PARTS, "MAX_ASSET_BYTES", original)
        with self.assertRaisesRegex(ValueError, "10 MiB"):
            PARTS.discover_skill_assets(self.tmp)

    def test_site_documents_the_toolkit_and_listed_part_skills(self):
        roots = PARTS.skill_roots()
        self.assertEqual(roots[0], SKILLS)
        documented = set(PARTS.discover_all_skill_documents(roots))
        for root in roots:
            self.assertLessEqual({path.parent.name for path in root.glob("*/SKILL.md")}, documented)
        listed = yaml.safe_load((ROOT / "deploy/production/parts.yaml").read_text())["parts"]
        for part in listed:
            if part.get("skills") and (ROOT / part["skills"]).is_dir():
                self.assertIn(ROOT / part["skills"], roots)

    def test_a_skill_in_two_skills_folders_is_rejected(self):
        make_skill(self.tmp / "toolkit")
        make_skill(self.tmp / "part")
        with self.assertRaisesRegex(ValueError, "more than one skills folder"):
            PARTS.discover_all_skill_documents([self.tmp / "toolkit", self.tmp / "part"])

    def test_the_catalog_lists_every_skill_and_each_skill_page_lists_its_documents(self):
        skills = PARTS.discover_all_skill_documents()
        pages = PARTS.skills_pages(skills)
        catalog = pages[Path("index.md")]
        for name, documents in skills.items():
            self.assertIn(f"[{name}]({name}/index.md)", catalog)
            index = pages[Path(name) / "index.md"]
            for document in documents:
                target = document.destination.relative_to(Path("skills", name)).with_suffix("")
                self.assertIn(f"<{target.as_posix()}>", index)

    def test_a_skill_with_its_own_index_page_is_rejected(self):
        skill = make_skill(self.tmp)
        (skill / "index.md").write_text("# Mine\n")
        with self.assertRaisesRegex(ValueError, "index.md"):
            PARTS.skills_pages(PARTS.discover_skill_documents(self.tmp))


class TitleTests(unittest.TestCase):
    def test_a_page_without_a_level_one_heading_gets_one(self):
        text = "---\ndescription: d\n---\n<!-- c -->\n\n## Part\n"
        result = PARTS.with_title(text, "The title")
        self.assertEqual(result, "---\ndescription: d\n---\n# The title\n\n<!-- c -->\n\n## Part\n")

    def test_a_page_with_a_level_one_heading_is_unchanged(self):
        text = "---\ntitle: T\n---\n\n# Heading\n\n## Sub\n"
        self.assertEqual(PARTS.with_title(text, "T"), text)

    def test_headings_in_code_fences_do_not_count(self):
        text = "```\n# comment\n```\n\n## Heading\n"
        self.assertTrue(PARTS.with_title(text, "T").startswith("# T\n"))

    def test_the_first_heading_decides(self):
        self.assertEqual(PARTS.with_title("## A\n\n# B\n", "T"), "# T\n\n## A\n\n# B\n")


class PartTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "repo"
        self.root.mkdir()

    def write(self, relative: str, text: str = "# Page\n") -> None:
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def test_parts_are_found_by_folder_and_publish_only_with_a_docs_index(self):
        self.write("packs/alpha/docs/index.md")
        self.write("packs/beta/docs/other.md")
        self.write("reference/application/gamma/docs/index.md")
        self.write("reference/orchestration/delta/README.md")
        self.write("reference/orchestration/compose/compose.yml", "x\n")
        parts = PARTS.discover_parts(self.root)
        self.assertEqual({part.name for part in parts if part.published}, {"alpha", "gamma"})
        self.assertIn("beta", {part.name for part in parts})

    def test_two_parts_that_publish_under_one_name_are_rejected(self):
        self.write("packs/same/docs/index.md")
        self.write("reference/orchestration/same/docs/index.md")
        with self.assertRaisesRegex(ValueError, "same"):
            PARTS.discover_parts(self.root)

    def test_a_published_part_copies_pages_and_images_but_not_history(self):
        self.write("packs/alpha/docs/index.md")
        self.write("packs/alpha/docs/guide/use.md")
        self.write("packs/alpha/docs/figure.svg", "<svg/>")
        self.write("packs/alpha/docs/changes/1-note.md")
        self.write("packs/alpha/docs/internal/runbook.md")
        self.write("packs/alpha/docs/notes.txt", "not published")
        (part,) = [p for p in PARTS.discover_parts(self.root) if p.published]
        destinations = {
            destination.as_posix() for _, destination in PARTS.discover_part_pages(part)
        }
        self.assertEqual(destinations, {"alpha/index.md", "alpha/guide/use.md", "alpha/figure.svg"})

    def test_collect_writes_pages_removes_stale_files_and_is_stable(self):
        self.write("packs/alpha/docs/index.md")
        toolkit = self.root / "skills/skills"
        make_skill(toolkit)
        out = self.root / "docs/_parts"
        (out / "gone").mkdir(parents=True)
        (out / "gone/old.md").write_text("stale\n")
        written = PARTS.collect(out, self.root, roots=[toolkit])
        self.assertFalse((out / "gone").exists())
        self.assertIn(Path("alpha/index.md"), written)
        self.assertIn(Path("skills/index.md"), written)
        self.assertIn(Path("skills/geonemo-example/SKILL.md"), written)
        self.assertIn("alpha/index", (out / "index.md").read_text())
        before = (out / "alpha/index.md").stat().st_mtime_ns
        self.assertEqual(PARTS.collect(out, self.root, roots=[toolkit]), written)
        self.assertEqual((out / "alpha/index.md").stat().st_mtime_ns, before)

    def test_without_published_parts_the_parts_page_still_has_no_toctree_entries(self):
        self.write("packs/beta/README.md")
        page = PARTS.parts_page(PARTS.discover_parts(self.root))
        self.assertIn("No optional part publishes pages yet.", page)
        self.assertNotIn("{toctree}", page)


class SiteConfigurationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.conf = runpy.run_path(str(ROOT / "docs/conf.py"))

    def test_only_the_allowlist_is_published(self):
        patterns = set(self.conf["include_patterns"])
        self.assertEqual(
            patterns,
            {
                "index.md",
                "get-started/**",
                "architecture/**",
                "use/**",
                "deploy/**",
                "extend/**",
                "resources/**",
                "contribute/**",
                "reference/**",
                "roadmap.md",
                "glossary.md",
                "_parts/**",
                "_generated/**",
                "diagrams/*.svg",
            },
        )
        for unpublished in ("changes", "design", "internal", "licensing"):
            self.assertFalse(any(p.startswith(unpublished) for p in patterns), unpublished)

    def test_the_collector_extension_is_loaded_and_the_theme_is_nvidia(self):
        self.assertIn("geonemo_parts", self.conf["extensions"])
        self.assertEqual(self.conf["html_theme"], "nvidia_sphinx_theme")
        self.assertEqual(self.conf["project"], "GeoNeMo Toolkit")
        self.assertTrue((ROOT / "docs/_ext/geonemo_parts.py").is_file())

    def test_generated_folders_are_ignored(self):
        ignored = (ROOT / ".gitignore").read_text().splitlines()
        for folder in ("docs/_build/", "docs/_parts/", "docs/_generated/"):
            self.assertIn(folder, ignored)

    def test_the_docs_environment_is_separate_and_pinned(self):
        import tomllib

        project = tomllib.loads((ROOT / "docs/pyproject.toml").read_text())
        self.assertEqual(project["project"]["name"], "geonemo-docs")
        self.assertIs(project["tool"]["uv"]["package"], False)
        pins = {d.split("==")[0] for d in project["project"]["dependencies"] if "==" in d}
        self.assertLessEqual({"sphinx", "myst-parser", "nvidia-sphinx-theme"}, pins)
        workspace = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["uv"]["workspace"]
        self.assertIn("docs", workspace["exclude"])
        self.assertTrue((ROOT / "docs/uv.lock").is_file())

    def test_every_section_has_an_index_and_the_landing_page_lists_them(self):
        landing = (ROOT / "docs/index.md").read_text()
        for section in (
            "get-started",
            "architecture",
            "use",
            "deploy",
            "extend",
            "contribute",
            "reference",
        ):
            self.assertTrue((ROOT / f"docs/{section}/index.md").is_file(), section)
            self.assertIn(f"{section}/index", landing)
        self.assertTrue((ROOT / "docs/contribute/writing-docs.md").is_file())


class DarkDiagramsTest(unittest.TestCase):
    """Every published diagram has a dark variant, and the site swaps them by theme."""

    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location(
            "geonemo_published", ROOT / "docs/diagrams/published.py"
        )
        cls.published = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = cls.published
        spec.loader.exec_module(cls.published)

    def test_every_published_diagram_has_a_dark_variant(self):
        light = {p.name for p in (ROOT / "docs/diagrams").glob("*.svg")}
        light = {n for n in light if not n.endswith("-dark.svg")}
        self.assertTrue(light)
        for name in light:
            self.assertTrue((ROOT / "docs/diagrams" / name.replace(".svg", "-dark.svg")).is_file())

    def test_text_and_shapes_take_their_own_dark_colours(self):
        svg = (
            "<svg><style>.a { fill: #1a1a1a; } .f { stroke: #4d4d4d; }</style>"
            '<rect fill="#ffffff" stroke="#1a1a1a"/><text fill="#1a1a1a">x</text>'
            '<text fill="#000000">on green</text></svg>'
        )
        out = self.published.dark(svg, "test.svg")
        self.assertIn(".a { fill: #e6e6e6; }", out)
        self.assertIn(".f { stroke: #b3b3b3; }", out)
        self.assertIn('<rect fill="#1a1a1a" stroke="#d9d9d9"/>', out)
        self.assertIn('<text fill="#e6e6e6">x</text>', out)
        self.assertIn('<text fill="#000000">on green</text>', out)

    def test_a_colour_without_a_dark_value_fails(self):
        with self.assertRaises(SystemExit):
            self.published.dark('<svg><rect fill="#123456"/></svg>', "test.svg")

    def test_the_site_loads_the_swap(self):
        conf = runpy.run_path(str(ROOT / "docs/conf.py"))
        self.assertIn("geonemo_diagrams", conf["extensions"])
        self.assertTrue((ROOT / "docs/_ext/geonemo_diagrams.py").is_file())


if __name__ == "__main__":
    unittest.main()

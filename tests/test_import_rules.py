# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The restructure's dependency rules (design rule R1) hold for the current code."""

import shutil
import tempfile
import textwrap
import tomllib
import unittest
from pathlib import Path

from ci import import_rules

ROOT = Path(__file__).resolve().parents[1]


def write(root: Path, rel: str, text: str = "") -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(text), encoding="utf-8")


def pack(root: Path, name: str, *requires: str) -> None:
    """A pack folder whose package depends on the packs it requires (section 6.6)."""
    dependencies = ", ".join(f'"geonemo-pack-{other}>=0.2"' for other in requires)
    write(
        root,
        f"packs/{name}/pyproject.toml",
        f'[project]\nname = "geonemo-pack-{name}"\n'
        f'dependencies = ["geonemo-server>=0.2", {dependencies}]\n',
    )


TIERS = """
allowlist_max = 1

[[scan]]
base = "src"
package = "pkg"

[[rule]]
path = "src/pkg/__init__.py"
tier = "core"

[[rule]]
path = "src/pkg/core/"
tier = "core"

[[rule]]
path = "src/pkg/knowledge/"
tier = "knowledge"
"""

# The server's layout: folders that are packages, with scripts/ and tests/ beside them.
SERVER = """
allowlist_max = 0

[[scan]]
dir = "core"
package = "geonemo/core"

[[scan]]
dir = "packs/sentinel"
package = "geonemo/packs/sentinel"

[[scan]]
dir = "packs/maritime"
package = "geonemo/packs/maritime"

[[scan]]
dir = "reference/orchestration/agent-service"
package = "geonemo/reference/orchestration/agent_service"

[router_extension]
modules = ["core/parts.py"]

[old_names]
names = ["geonemo_services"]
exempt = ["core/tests/test_old_names.py"]

[[rule]]
path = "core/"
tier = "core"

[[rule]]
path = "packs/sentinel/"
tier = "pack:sentinel"

[[rule]]
path = "packs/maritime/"
tier = "pack:maritime"

[[rule]]
path = "reference/orchestration/"
tier = "reforch"
"""


def server(root: Path) -> None:
    write(root, "ci/boundaries/tiers.toml", SERVER)
    write(root, "ci/boundaries/allowlist.txt")
    write(
        root,
        "pyproject.toml",
        '[tool.pytest.ini_options]\npythonpath = ["core/tests", "packs/maritime/tests"]\n',
    )
    for folder in ("core", "packs/sentinel", "packs/maritime"):
        write(root, f"{folder}/__init__.py")
    write(root, "reference/orchestration/agent-service/__init__.py")
    write(root, "core/parts.py")
    write(root, "core/health.py")
    pack(root, "sentinel")
    pack(root, "maritime", "sentinel")
    write(root, "packs/maritime/tests/maritime_fixtures.py", "VESSEL = 1\n")


class ImportRuleTests(unittest.TestCase):
    def test_current_code_has_no_new_or_stale_rule_breaking_imports(self):
        result = import_rules.check()
        self.assertTrue(result.ok, "\n" + import_rules.report(result))

    def test_rules_follow_the_design(self):
        config = import_rules.Config(
            roots=[],
            rules={},
            packs={"sentinel": [], "maritime": ["sentinel"]},
            allowlist_max=0,
            router_extension=frozenset({"core/parts.py"}),
        )
        forbidden = [
            ("core", "knowledge"),
            ("core", "tools"),
            ("knowledge", "tools"),
            ("tools", "knowledge"),
            ("contracts", "core"),
            ("contracts", "skills"),
            ("core", "skills"),
            ("knowledge", "skills"),
            ("skills", "core"),
            ("core", "pack:sentinel"),
            ("knowledge", "refapp"),
            ("skills", "reforch"),
            ("split", "pack:maritime"),
            ("pack:sentinel", "pack:maritime"),
            ("pack:maritime", "refapp"),
            ("refapp", "reforch"),
            ("reforch", "refapp"),
            ("reforch", "knowledge"),
            ("reforch", "tools"),
            ("refapp", "skills"),
            ("reforch", "pack:maritime"),
            ("refapp", "pack:sentinel"),
        ]
        allowed = [
            ("knowledge", "core"),
            ("tools", "core"),
            ("core", "contracts"),
            ("knowledge", "contracts"),
            ("pack:maritime", "pack:sentinel"),
            ("pack:maritime", "knowledge"),
            ("reforch", "contracts"),
            ("refapp", "contracts"),
            ("reforch", "reforch"),
            ("split", "knowledge"),
        ]
        for src, dst in forbidden:
            self.assertTrue(import_rules.forbidden(config, src, dst), f"{src} -> {dst}")
        for src, dst in allowed:
            self.assertFalse(import_rules.forbidden(config, src, dst), f"{src} -> {dst}")
        # A reference part reaches core only through the router extension.
        for src in ("refapp", "reforch"):
            for dst in ("core", "split"):
                self.assertFalse(import_rules.forbidden(config, src, dst, "core/parts.py"))
                self.assertTrue(import_rules.forbidden(config, src, dst, "core/runtime.py"))

    def test_scripts_and_tests_follow_their_folders_rules_for_optional_parts(self):
        config = import_rules.Config(
            roots=[], rules={}, packs={"sentinel": [], "maritime": ["sentinel"]}, allowlist_max=0
        )
        forbidden = [
            ("core", "pack:sentinel"),
            ("knowledge", "reforch"),
            ("split", "refapp"),
            ("pack:sentinel", "pack:maritime"),
            ("pack:maritime", "reforch"),
            ("refapp", "reforch"),
        ]
        # They exercise the composed server, so any required folder is fine.
        allowed = [
            ("core", "knowledge"),
            ("knowledge", "tools"),
            ("pack:maritime", "pack:sentinel"),
            ("reforch", "knowledge"),
            ("reforch", "pack:maritime"),
        ]
        for src, dst in forbidden:
            self.assertTrue(import_rules.support_forbidden(config, src, dst), f"{src} -> {dst}")
        for src, dst in allowed:
            self.assertFalse(import_rules.support_forbidden(config, src, dst), f"{src} -> {dst}")

    def test_the_reference_parts_core_imports_are_the_router_extension_or_allowlisted(self):
        config = import_rules.load()
        for module in config.router_extension:
            self.assertEqual(import_rules.label(config, module), "core", module)
            self.assertTrue((ROOT / module).is_file(), module)
        allowed = import_rules.read_allowlist()
        found, _ = import_rules.violations(config, ROOT, support=True)
        for path, module, src, _ in found:
            if src in import_rules.REFERENCE:
                self.assertIn((path, module), allowed)
        # Every allowlisted import names its follow-up issue.
        for path, module, note in import_rules._read_entries(ROOT):
            self.assertRegex(note, r"#\d+$", f"{path} {module}")

    def test_pack_requirements_are_the_packs_package_dependencies(self):
        packs = import_rules.pack_requirements()
        for name, requires in packs.items():
            project = tomllib.loads((ROOT / "packs" / name / "pyproject.toml").read_text())
            dependencies = project["project"]["dependencies"]
            self.assertEqual(
                sorted(
                    d.split(">")[0].split("=")[0][len("geonemo-pack-") :]
                    for d in dependencies
                    if d.startswith("geonemo-pack-")
                ),
                requires,
            )
        if "maritime" in packs:
            self.assertEqual(packs["maritime"], ["sentinel"])
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            pack(root, "sentinel")
            pack(root, "maritime", "sentinel")
            self.assertEqual(
                import_rules.pack_requirements(root), {"maritime": ["sentinel"], "sentinel": []}
            )
            write(root, "packs/rogue/pyproject.toml", '[project]\nname = "rogue"\n')
            with self.assertRaises(ValueError):
                import_rules.pack_requirements(root)

    def test_detects_new_imports_unlabeled_modules_and_stale_entries(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            write(root, "ci/boundaries/tiers.toml", TIERS)
            write(root, "ci/boundaries/allowlist.txt", "src/pkg/core/gone.py pkg.knowledge\n")
            write(root, "src/pkg/__init__.py")
            write(root, "src/pkg/core/__init__.py")
            write(
                root,
                "src/pkg/core/app.py",
                """
                def build():
                    from pkg.knowledge.store import Store
                    return Store()
                """,
            )
            write(root, "src/pkg/knowledge/__init__.py")
            write(root, "src/pkg/knowledge/store.py", "from ..core import app\n\nStore = object\n")
            write(root, "src/pkg/stray.py")
            write(root, "src/pkg/core/tests/test_app.py", "from pkg.knowledge import store\n")

            result = import_rules.check(root)

            self.assertEqual(result.unlabeled, ["src/pkg/stray.py"])
            self.assertEqual(result.new, [("src/pkg/core/app.py", "pkg.knowledge.store")])
            self.assertEqual(result.stale, [("src/pkg/core/gone.py", "pkg.knowledge")])
            self.assertFalse(result.ok)
            self.assertIn("pkg.knowledge.store", import_rules.report(result))

    def test_scripts_and_tests_may_not_reach_parts_they_may_not_use(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            server(root)
            write(root, "packs/maritime/detector.py")
            write(
                root,
                "packs/sentinel/scripts/check.py",
                "from geonemo.packs.maritime import detector\n",
            )
            write(root, "packs/maritime/scripts/run.py", "from geonemo.packs.sentinel import x\n")
            write(root, "packs/sentinel/x.py")
            write(
                root,
                "core/tests/test_core.py",
                """
                import importlib.util

                from geonemo.core import health
                from maritime_fixtures import VESSEL

                SPEC = importlib.util.spec_from_file_location("d", "packs/maritime/detector.py")
                """,
            )
            write(root, "core/scripts/tool.py", "from geonemo.packs.maritime import detector\n")

            result = import_rules.check(root)

            self.assertEqual(
                result.new,
                [
                    ("core/scripts/tool.py", "geonemo.packs.maritime.detector"),
                    ("core/tests/test_core.py", "maritime_fixtures"),
                    ("core/tests/test_core.py", "packs/maritime/detector.py"),
                    ("packs/sentinel/scripts/check.py", "geonemo.packs.maritime.detector"),
                ],
            )

    def test_a_missing_optional_part_is_skipped(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            server(root)
            write(
                root,
                "ci/boundaries/allowlist.txt",
                "reference/orchestration/agent-service/x.py geonemo.core.runtime  # fixture note\n",
            )
            write(
                root,
                "ci/boundaries/tiers.toml",
                SERVER.replace("allowlist_max = 0", "allowlist_max = 1"),
            )
            write(root, "core/runtime.py")
            write(
                root,
                "reference/orchestration/agent-service/x.py",
                "from geonemo.core import runtime\n",
            )
            self.assertTrue(import_rules.check(root).ok)
            for folder in ("packs", "reference"):
                for path in sorted((root / folder).rglob("*"), reverse=True):
                    path.unlink() if path.is_file() else path.rmdir()
                (root / folder).rmdir()

            result = import_rules.check(root)

            # The entry of the deleted part is not stale; its packs' tiers are not unknown.
            self.assertTrue(result.ok, import_rules.report(result))
            self.assertEqual(import_rules.load(root).packs, {})

    def test_the_check_passes_without_the_optional_parts(self):
        # Section 2.7; ci/check_standalone.sh also runs the toolkit's suites in such a copy.
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            files = [ROOT / "pyproject.toml", *sorted((ROOT / "ci/boundaries").iterdir())]
            for f in files + import_rules._source_files(ROOT):
                rel = f.relative_to(ROOT)
                if rel.parts[0] not in {"packs", "reference"}:
                    (root / rel).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(f, root / rel)

            result = import_rules.check(root)

            self.assertTrue(result.ok, "\n" + import_rules.report(result))
            self.assertEqual(import_rules.load(root).packs, {})

    def test_old_package_names_are_reported_outside_the_exemptions(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            server(root)
            write(root, "core/tests/test_old_names.py", "import geonemo_services.config\n")
            write(root, "deploy/tool.py", "from geonemo_services.config import Settings\n")
            write(root, "deploy/program.py", 'PROGRAM = "from geonemo_services import config"\n')

            result = import_rules.check(root)

            self.assertEqual(result.old_names, [("deploy/tool.py", "geonemo_services.config")])
            self.assertFalse(result.ok)
            self.assertIn("geonemo_services.config", import_rules.report(result))

    def test_allowlist_may_not_grow_past_its_maximum(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            write(root, "ci/boundaries/tiers.toml", TIERS)
            write(root, "src/pkg/__init__.py")
            write(root, "src/pkg/core/__init__.py")
            write(root, "src/pkg/core/a.py", "from pkg.knowledge import b\n")
            write(root, "src/pkg/core/c.py", "from pkg.knowledge import d\n")
            write(root, "src/pkg/knowledge/__init__.py")
            write(root, "src/pkg/knowledge/b.py")
            write(root, "src/pkg/knowledge/d.py")
            config = import_rules.load(root)
            found, _ = import_rules.violations(config, root)
            import_rules.write_allowlist(found, root)

            result = import_rules.check(root)

            self.assertEqual((result.new, result.stale), ([], []))
            self.assertEqual(len(result.allowlist), 2)
            self.assertFalse(result.ok)
            self.assertIn("may only shrink", import_rules.report(result))

    def test_rewriting_the_allowlist_never_adds_an_entry_and_keeps_issues(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            write(root, "ci/boundaries/tiers.toml", TIERS)
            write(
                root,
                "ci/boundaries/allowlist.txt",
                "src/pkg/core/a.py pkg.knowledge.b  # #7\nsrc/pkg/core/e.py pkg.knowledge.b\n",
            )
            write(root, "src/pkg/__init__.py")
            write(root, "src/pkg/core/__init__.py")
            write(root, "src/pkg/core/a.py", "from pkg.knowledge import b\n")
            write(root, "src/pkg/core/c.py", "from pkg.knowledge import d\n")
            write(root, "src/pkg/core/e.py")
            write(root, "src/pkg/knowledge/__init__.py")
            write(root, "src/pkg/knowledge/b.py")
            write(root, "src/pkg/knowledge/d.py")
            before = (root / "ci/boundaries/allowlist.txt").read_text()

            new = import_rules.rewrite_allowlist(root)

            self.assertEqual(new, [("src/pkg/core/c.py", "pkg.knowledge.d")])
            self.assertEqual((root / "ci/boundaries/allowlist.txt").read_text(), before)

            write(root, "src/pkg/core/c.py")
            self.assertEqual(import_rules.rewrite_allowlist(root), [])
            self.assertEqual(
                import_rules.read_allowlist(root), [("src/pkg/core/a.py", "pkg.knowledge.b")]
            )
            self.assertIn(
                "pkg.knowledge.b  # #7\n", (root / "ci/boundaries/allowlist.txt").read_text()
            )

    def test_unknown_tier_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            write(root, "ci/boundaries/tiers.toml", TIERS.replace('"knowledge"', '"knowlege"'))
            with self.assertRaises(ValueError):
                import_rules.load(root)
            server(root)
            write(
                root,
                "ci/boundaries/tiers.toml",
                SERVER.replace('tier = "pack:maritime"', 'tier = "pack:maritim"'),
            )
            write(root, "packs/maritim/__init__.py")
            with self.assertRaises(ValueError):
                import_rules.load(root)


if __name__ == "__main__":
    unittest.main()

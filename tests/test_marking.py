# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Source marking: the header script, and the license files packages and skills carry."""

import fnmatch
import shutil
import subprocess
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "ci/marking/add_headers.py"
CONFIG = ROOT / "ci/marking/headers.yaml"
COPYRIGHT = (
    "SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES."
    " All rights reserved."
)
LICENSE = "SPDX-License-Identifier: Apache-2.0"
# Folders whose license files are not GeoNeMo's own.
THIRD_PARTY = ("vendor", "fixtures", "third-party")


# Untracked folders a checkout may hold, skipped when Git is unavailable.
UNTRACKED = {".git", ".venv", "node_modules", ".cache", "artifacts", ".build", "dist"}
HAS_GIT = shutil.which("git") is not None


def tracked(*patterns: str) -> list[Path]:
    """Tracked files matching the patterns; every file when this is not a Git checkout.

    The standalone toolkit check runs these tests on a copy of the tree without Git.
    """
    try:
        listed = subprocess.run(
            ["git", "ls-files", "-z", "--", *patterns],
            cwd=ROOT,
            check=True,
            capture_output=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return sorted(
            path.relative_to(ROOT)
            for path in ROOT.rglob("*")
            if path.is_file()
            and not UNTRACKED.intersection(path.relative_to(ROOT).parts)
            and any(fnmatch.fnmatch(path.relative_to(ROOT).as_posix(), p) for p in patterns)
        )
    return [Path(name.decode()) for name in listed.split(b"\0") if name]


def own(path: Path) -> bool:
    return not set(THIRD_PARTY).intersection(path.parts)


class LicenseFilesTests(unittest.TestCase):
    def test_every_license_and_notice_copy_matches_the_root(self):
        for name in ("LICENSE", "NOTICE"):
            expected = (ROOT / name).read_bytes()
            for path in tracked(f"*{name}"):
                if path.name == name and own(path) and path != Path(name):
                    with self.subTest(path=str(path)):
                        self.assertEqual((ROOT / path).read_bytes(), expected)

    def test_every_package_declares_apache_and_ships_both_files(self):
        for path in tracked("pyproject.toml", "*/pyproject.toml"):
            project = tomllib.loads((ROOT / path).read_text())
            # A pyproject without a build system is a tool environment, not a package.
            if "build-system" not in project or not own(path.parent):
                continue
            with self.subTest(path=str(path)):
                metadata = project["project"]
                self.assertEqual(metadata.get("license"), "Apache-2.0")
                for name in ("LICENSE", "NOTICE"):
                    self.assertIn(name, metadata.get("license-files", []))
                    self.assertTrue((ROOT / path.parent / name).is_file())

    def test_every_skill_carries_both_files(self):
        for skill in tracked("*/SKILL.md"):
            if own(skill):
                for name in ("LICENSE", "NOTICE"):
                    with self.subTest(skill=str(skill.parent), name=name):
                        self.assertTrue((ROOT / skill.parent / name).is_file())


@unittest.skipUnless(HAS_GIT, "needs git to build a scratch repository")
class HeaderScriptTests(unittest.TestCase):
    """The script against a scratch repository, with the repository's configuration."""

    def setUp(self):
        self.directory = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.directory)
        subprocess.run(["git", "init", "-q"], cwd=self.directory, check=True)

    def run_script(self, *arguments: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, str(SCRIPT), "-c", str(CONFIG), *arguments],
            cwd=self.directory,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )

    def mark(self, files: dict[str, str]) -> dict[str, str]:
        for name, content in files.items():
            path = self.directory / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
        subprocess.run(["git", "add", "--", *files], cwd=self.directory, check=True)
        self.assertEqual(self.run_script("--dry-run").returncode, 1)
        applied = self.run_script()
        self.assertEqual(applied.returncode, 0, applied.stdout)
        check = self.run_script("--dry-run")
        self.assertEqual(check.returncode, 0, check.stdout)
        return {name: (self.directory / name).read_text() for name in files}

    def test_each_file_type_gets_its_comment_style(self):
        marked = self.mark(
            {
                "a.py": '"""Doc."""\n',
                "b.ts": "export {};\n",
                "c.css": "a {}\n",
                "d.md": "# Title\n",
            }
        )
        self.assertEqual(marked["a.py"], f'# {COPYRIGHT}\n# {LICENSE}\n\n"""Doc."""\n')
        self.assertEqual(marked["b.ts"], f"// {COPYRIGHT}\n// {LICENSE}\n\nexport {{}};\n")
        self.assertEqual(marked["c.css"], f"/*\n * {COPYRIGHT}\n * {LICENSE}\n */\n\na {{}}\n")
        self.assertEqual(marked["d.md"], f"<!--\n{COPYRIGHT}\n{LICENSE}\n-->\n\n# Title\n")

    def test_lines_that_must_stay_first_stay_first(self):
        marked = self.mark(
            {
                "run.sh": "#!/bin/sh\necho\n",
                "x.Dockerfile": "# syntax=docker/dockerfile:1\nFROM scratch\n",
                "SKILL.md": "---\nname: x\n---\n\n# X\n",
            }
        )
        self.assertEqual(marked["run.sh"], f"#!/bin/sh\n# {COPYRIGHT}\n# {LICENSE}\n\necho\n")
        self.assertEqual(
            marked["x.Dockerfile"],
            f"# syntax=docker/dockerfile:1\n# {COPYRIGHT}\n# {LICENSE}\n\nFROM scratch\n",
        )
        self.assertEqual(
            marked["SKILL.md"], f"---\nname: x\n---\n\n<!--\n{COPYRIGHT}\n{LICENSE}\n-->\n\n# X\n"
        )

    def test_an_empty_file_ends_with_the_header(self):
        marked = self.mark({"__init__.py": ""})
        self.assertEqual(marked["__init__.py"], f"# {COPYRIGHT}\n# {LICENSE}\n")

    def test_untracked_ignored_and_unmapped_files_are_left_alone(self):
        (self.directory / "untracked.py").write_text("x = 1\n")
        marked = self.mark(
            {
                "data.json": "{}\n",
                "pkg/vendor/allenai_s2/upstream.py": "x = 1\n",
                "pkg/tests/fixtures/sample.md": "# Sample\n",
                "tracked.py": "x = 1\n",
            }
        )
        self.assertEqual(marked["data.json"], "{}\n")
        self.assertEqual(marked["pkg/vendor/allenai_s2/upstream.py"], "x = 1\n")
        self.assertEqual(marked["pkg/tests/fixtures/sample.md"], "# Sample\n")
        self.assertEqual((self.directory / "untracked.py").read_text(), "x = 1\n")


if __name__ == "__main__":
    unittest.main()

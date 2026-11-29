# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The pipeline needs no optional part that is not here (design section 2.7)."""

import re
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

import yaml

from ci import render_pipelines
from ci.check_pipeline_parts import part_folder, problems

ROOT = Path(__file__).resolve().parents[1]


def removable():
    """Each optional part folder here, each reference area, and packs/ and reference/."""
    folders = [top for top in ("packs", "reference") if (ROOT / top).is_dir()]
    for pattern in ("packs/*", "reference/*", "reference/*/*"):
        folders += sorted(
            path.relative_to(ROOT).as_posix() for path in ROOT.glob(pattern) if path.is_dir()
        )
    return folders


def checkout_without(target: Path, without: set[str]) -> None:
    """Link the checkout into target, leaving out the given folders, with an empty
    ci/pipelines/ for the rendering."""
    replaced = without | {"ci/pipelines"}

    def link(relative: str) -> None:
        source = ROOT / relative
        (target / relative).mkdir(parents=True, exist_ok=True)
        for entry in source.iterdir():
            name = f"{relative}/{entry.name}".lstrip("/")
            if name in without or name == ".git":
                continue
            if name == "ci/pipelines":
                (target / name).mkdir()
            elif any(other.startswith(name + "/") for other in replaced):
                link(name)
            else:
                (target / name).symlink_to(entry)

    link("")


def render_in(root: Path) -> None:
    with mock.patch.object(render_pipelines, "ROOT", root):
        for name, content in render_pipelines.render().items():
            (root / "ci/pipelines" / name).write_text(content)


def write(root: Path, relative: str, text: str) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(text))


class PipelinePartsTests(unittest.TestCase):
    def test_a_job_that_names_a_missing_part_must_test_for_it(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            write(
                root,
                ".gitlab-ci.yml",
                """
                include:
                  - local: packs/demo/ci.yml
                    rules:
                      - exists: [packs/demo/ci.yml]
                  - local: ci/missing.yml
                  - local: ci/selected.yml
                    rules:
                      - exists: [README.md]
                  - local: ci/excluded.yml
                    rules:
                      - exists: [README.md]
                        when: never
                unguarded:
                  script:
                    - pytest packs/demo/tests
                guarded:
                  script:
                    - if [ -d packs/demo ]; then pytest packs/demo/tests; fi
                parent:
                  script:
                    - if [ -d packs ]; then pytest packs/demo/tests; fi
                looped:
                  script:
                    - |
                      for part in packs/demo reference/area/name; do
                        if [ -d "$part" ]; then ruff check "$part"; fi
                      done
                  needs:
                    - job: optional_part_job
                      optional: true
                needing:
                  script: [true]
                  needs: [unguarded, part_job]
                  dependencies: [part_job]
                """,
            )
            write(root, "README.md", "here\n")
            self.assertEqual(
                problems(root),
                [
                    "the root pipeline may include ci/missing.yml, which is not here",
                    "the root pipeline may include ci/selected.yml, which is not here",
                    "unguarded names packs/demo/tests, which is not here, without testing for it",
                    # A test of packs/ does not show that packs/demo is here.
                    "parent names packs/demo/tests, which is not here, without testing for it",
                    "needing needs part_job, which is not defined",
                    "needing depends on part_job, which is not defined",
                ],
            )

    def test_a_path_written_inside_a_part_that_is_here_is_not_missing(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "packs/demo").mkdir(parents=True)
            write(root, ".gitlab-ci.yml", "build:\n  script: [make packs/demo/dist/out.whl]\n")
            self.assertEqual(problems(root), [])

    def test_part_folders(self):
        self.assertEqual(part_folder("packs/clay/scripts/x.py"), "packs/clay")
        self.assertEqual(
            part_folder("reference/orchestration/nemo/.build/"), "reference/orchestration/nemo"
        )
        self.assertEqual(part_folder("reference/application"), "reference/application")
        self.assertEqual(part_folder("packs"), "packs")


if __name__ == "__main__":
    unittest.main()

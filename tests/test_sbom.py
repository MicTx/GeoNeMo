# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ci/sbom.py reads every lock in the repository, and every Python lock is a uv lock."""

import importlib.util
import json
import shutil
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("sbom", ROOT / "ci/sbom.py")
sbom = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = sbom
spec.loader.exec_module(sbom)


def covered() -> set[str]:
    paths = set()
    for source in sbom.all_sources():
        if source.kind == "project":
            paths.add("uv.lock" if source.path == "." else f"{source.path}/uv.lock")
        elif source.kind == "script":
            paths.add(f"{source.path}.lock")
        elif source.kind == "npm":
            paths.add(source.path)
    return paths


class SbomTests(unittest.TestCase):
    def test_every_lock_is_a_source(self):
        locks = {path.relative_to(ROOT).as_posix() for path in sbom.tracked_locks()}
        self.assertEqual(locks - covered(), set(), "add the lock to SOURCES in ci/sbom.py")

    def test_every_python_lock_is_a_uv_lock(self):
        # Scanners read uv.lock files; a skill script's uv lock is <script>.py.lock.
        for path in sbom.tracked_locks():
            if path.name != "package-lock.json":
                with self.subTest(path=str(path.relative_to(ROOT))):
                    self.assertTrue(path.name == "uv.lock" or path.match(sbom.SCRIPT_LOCKS))

    def test_every_source_exists(self):
        for source in sbom.SOURCES:
            # The standalone toolkit check runs without the optional parts' folders.
            part = (*Path(source.path).parts, "")[0]
            if part in {"packs", "reference"} and not (ROOT / part).is_dir():
                continue
            with self.subTest(source=source.path):
                self.assertTrue((ROOT / source.path).exists())

    @unittest.skipUnless(shutil.which("uv"), "needs uv to export the locks")
    def test_the_sbom_lists_each_component_once_with_its_environments(self):
        bom = json.loads(sbom.render())
        self.assertEqual(bom["bomFormat"], "CycloneDX")
        refs = [component["bom-ref"] for component in bom["components"]]
        self.assertEqual(len(refs), len(set(refs)))
        for component in bom["components"]:
            with self.subTest(component=component["bom-ref"]):
                self.assertTrue(
                    any(p["name"] == "geonemo:environment" for p in component["properties"])
                )


if __name__ == "__main__":
    unittest.main()

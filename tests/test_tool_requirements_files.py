# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Every use case's tool-requirements.yaml matches its schema (decision P104)."""

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml
from optional_parts import MARITIME_AGENTS, needs

from ci import check_tool_requirements

ROOT = Path(__file__).resolve().parents[1]
MARITIME = ROOT / MARITIME_AGENTS / check_tool_requirements.FILE_NAME


class ToolRequirementsFiles(unittest.TestCase):
    def test_every_file_in_the_repository_passes(self) -> None:
        self.assertEqual(check_tool_requirements.main([]), 0)

    def test_the_check_finds_every_tracked_file(self) -> None:
        if shutil.which("git") is None or not (ROOT / ".git").exists():
            self.skipTest("needs a Git checkout to list the tracked files")
        tracked = subprocess.run(
            ["git", "ls-files", "--", f"*{check_tool_requirements.FILE_NAME}"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.split()
        # A deleted optional part's file is still tracked in a standalone copy (section 2.7).
        present = sorted(ROOT / path for path in tracked if (ROOT / path).is_file())
        self.assertEqual(present, check_tool_requirements.files())


# The fixture is the maritime use case's file, with one fault each.
@needs(MARITIME_AGENTS)
class ToolRequirementsChecks(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        schema = self.root / check_tool_requirements.SCHEMA
        schema.parent.mkdir(parents=True)
        shutil.copy(ROOT / check_tool_requirements.SCHEMA, schema)
        self.path = self.root / "reference/orchestration/harbor" / check_tool_requirements.FILE_NAME
        self.path.parent.mkdir(parents=True)
        self.document = yaml.safe_load(MARITIME.read_text(encoding="utf-8"))

    def errors(self) -> list[str]:
        self.path.write_text(yaml.safe_dump(self.document), encoding="utf-8")
        return check_tool_requirements.check(self.path, self.root)

    def test_the_maritime_file_passes_on_its_own(self) -> None:
        self.assertEqual(self.errors(), [])
        self.assertEqual(check_tool_requirements.files(self.root), [self.path])

    def test_an_unknown_schema_is_refused(self) -> None:
        self.document["schema"] = "geonemo.tool-requirements/v2"
        self.assertIn("schema:", " ".join(self.errors()))

    def test_an_unknown_key_is_refused(self) -> None:
        self.document["image_tools"] = ["ship_analyze"]
        self.assertIn("Additional properties", " ".join(self.errors()))

    def test_a_repeated_tool_is_refused(self) -> None:
        self.document["tools"].append(self.document["tools"][0])
        self.assertIn("tools:", " ".join(self.errors()))

    def test_an_invalid_tool_name_is_refused(self) -> None:
        self.document["vision_tools"] = ["Ship-Analyze"]
        self.assertIn("vision_tools/0", " ".join(self.errors()))

    def test_a_requirement_needs_exactly_one_need(self) -> None:
        self.document["requirements"][0]["tool"] = "gkb_publish"
        self.assertIn("requirements/0", " ".join(self.errors()))
        del self.document["requirements"][0]["tool"]
        del self.document["requirements"][0]["skill"]
        self.assertIn("requirements/0", " ".join(self.errors()))

    def test_an_evidence_extension_is_a_namespace_without_its_version(self) -> None:
        self.document["evidence_extensions"] = ["geonemo.ship-detection/v4"]
        self.assertIn("evidence_extensions/0", " ".join(self.errors()))

    def test_a_route_grant_needs_routes_of(self) -> None:
        del self.document["route_grants"][0]["routes_of"]
        self.assertIn("route_grants/0", " ".join(self.errors()))

    def test_lists_may_name_only_the_files_own_tools(self) -> None:
        for key in ("collection_tools", "vision_tools", "retired_tools"):
            with self.subTest(key=key):
                self.document = yaml.safe_load(MARITIME.read_text(encoding="utf-8"))
                self.document[key] = ["catalog_search"]
                self.assertIn("does not add: ['catalog_search']", " ".join(self.errors()))
        self.document = yaml.safe_load(MARITIME.read_text(encoding="utf-8"))
        self.document["route_grants"][0]["tools"] = ["harbor_count"]
        self.assertIn("does not add: ['harbor_count']", " ".join(self.errors()))

    def test_the_command_fails_on_an_invalid_file(self) -> None:
        self.document["tools"] = []
        self.path.write_text(yaml.safe_dump(self.document), encoding="utf-8")
        self.assertEqual(check_tool_requirements.main([str(self.path)]), 1)


if __name__ == "__main__":
    unittest.main()

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The skills' pinned tool list stays consistent with the toolkit's MCP catalog.

`skills/contracts/geonemo-services-tools.json` is not a copy of the toolkit catalog (decision
P18): it lists only the tools the skills rely on, in a simpler form without length limits.
Each of those tools must still exist in `contracts/mcp/tools-v1.json` with the same fields,
the same required fields and the same field types.
"""

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKILLS = ROOT / "skills" / "contracts" / "geonemo-services-tools.json"
TOOLKIT = ROOT / "contracts" / "mcp" / "tools-v1.json"


def _types(field):
    """A field's JSON types; `["string", "null"]` and an `anyOf` of the two are the same."""
    if "anyOf" in field:
        return sorted({kind for option in field["anyOf"] for kind in _types(option)})
    kind = field.get("type")
    return sorted([kind] if isinstance(kind, str) else kind or [])


def _shape(schema):
    fields = {name: _types(field) for name, field in schema.get("properties", {}).items()}
    return fields, sorted(schema.get("required", []))


class SkillsToolCatalogTest(unittest.TestCase):
    def setUp(self):
        self.skills = json.loads(SKILLS.read_text(encoding="utf-8"))
        self.toolkit = json.loads(TOOLKIT.read_text(encoding="utf-8"))["tools"]

    def test_every_tool_the_skills_use_matches_the_toolkit_catalog(self):
        for tool in self.skills["tools"]:
            with self.subTest(tool=tool["name"]):
                self.assertIn(tool["name"], self.toolkit, "the toolkit no longer serves this tool")
                self.assertEqual(_shape(tool["input_schema"]), _shape(self.toolkit[tool["name"]]))

    def test_the_recorded_tool_names_match_the_listed_tools(self):
        names = sorted(tool["name"] for tool in self.skills["tools"])
        self.assertEqual(sorted(self.skills["source"]["deployed_tool_names"]), names)


if __name__ == "__main__":
    unittest.main()

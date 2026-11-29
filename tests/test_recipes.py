# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Workflow recipes match their schema and the agent definitions they describe."""

import shutil
import tempfile
import unittest
from pathlib import Path

import yaml
from optional_parts import MARITIME_AGENTS, needs

from ci import check_recipes

ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / "reference/orchestration/maritime/recipes/vessel-collection-sweep.yaml"


# The checks' fixture is the maritime orchestration's collection sweep and its definition.
@needs(MARITIME_AGENTS)
class RecipeChecks(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        (self.root / check_recipes.SCHEMA).parent.mkdir(parents=True)
        shutil.copy(ROOT / check_recipes.SCHEMA, self.root / check_recipes.SCHEMA)
        part = self.root / "reference/orchestration/maritime"
        shutil.copytree(
            ROOT / "reference/orchestration/maritime/agents/vessel-collection-observer-spec",
            part / "agents/vessel-collection-observer-spec",
        )
        shutil.copy(ROOT / "reference/orchestration/maritime/agents/catalog.yaml", part / "agents")
        (part / "recipes").mkdir()
        self.path = part / "recipes/sweep.yaml"
        self.recipe = yaml.safe_load(RECIPE.read_text(encoding="utf-8"))

    def errors(self) -> list[str]:
        self.path.write_text(yaml.safe_dump(self.recipe), encoding="utf-8")
        return check_recipes.check(self.path, self.root)

    def test_every_recipe_in_the_repository_passes(self) -> None:
        files = check_recipes.recipes()
        self.assertTrue(files)
        self.assertEqual([e for path in files for e in check_recipes.check(path)], [])

    def test_the_maritime_sweep_passes_on_its_own(self) -> None:
        self.assertEqual(self.errors(), [])

    def test_a_tool_the_definition_lacks_is_refused(self) -> None:
        self.recipe["roles"][0]["tools"].append("vessel_detection_cancel")
        self.assertIn("tools differ", " ".join(self.errors()))

    def test_skills_must_match_the_definition(self) -> None:
        self.recipe["roles"][0]["skills"].pop()
        self.assertIn("skills differ", " ".join(self.errors()))

    def test_a_role_without_a_definition_is_refused(self) -> None:
        self.recipe["roles"][0]["name"] = "unknown-observer"
        self.assertIn("no agent definition", " ".join(self.errors()))

    def test_a_published_document_must_match_its_tool(self) -> None:
        self.recipe["produces"][0]["document_type"] = "summary"
        self.assertIn("ship_finding_publish publishes", " ".join(self.errors()))

    def test_a_published_document_needs_a_roles_tool(self) -> None:
        self.recipe["produces"][0]["tool"] = "regional_assessment_publish"
        self.assertIn("not one of the roles' tools", " ".join(self.errors()))

    def test_gkb_project_events_need_gkb_read(self) -> None:
        tools = self.recipe["roles"][0]["tools"]
        tools.remove("gkb_read")
        self.recipe["triggers"].append({"kind": "event", "source": "gkb_project"})
        errors = " ".join(self.errors())
        self.assertIn("needs a role with gkb_read", errors)

    def test_the_schema_refuses_unknown_triggers(self) -> None:
        self.recipe["triggers"].append({"kind": "webhook"})
        self.assertTrue(self.errors())

    def test_the_schema_refuses_unknown_selector_filters(self) -> None:
        self.recipe["triggers"][1]["selector"]["filters"].append("cloud_cover")
        self.assertTrue(self.errors())

    def test_recipe_names_are_unique_within_an_orchestration_only(self) -> None:
        other = self.root / "reference/orchestration/other"
        shutil.copytree(self.path.parent.parent / "agents", other / "agents")
        (other / "recipes").mkdir()
        self.path.write_text(yaml.safe_dump(self.recipe), encoding="utf-8")
        twin = other / "recipes/sweep.yaml"
        twin.write_text(yaml.safe_dump(self.recipe), encoding="utf-8")
        original = check_recipes.ROOT
        check_recipes.ROOT = self.root
        try:
            self.assertEqual(check_recipes.main([str(self.path), str(twin)]), 0)
            copy = self.path.parent / "copy.yaml"
            copy.write_text(yaml.safe_dump(self.recipe), encoding="utf-8")
            self.assertEqual(check_recipes.main([str(self.path), str(copy)]), 1)
        finally:
            check_recipes.ROOT = original


if __name__ == "__main__":
    unittest.main()

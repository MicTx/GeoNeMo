# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The generated reference pages build from the contract files, without Sphinx or the server."""

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "docs" / "_ext"))
import reference_gen as gen  # noqa: E402

try:
    HAVE_YAML = importlib.util.find_spec("yaml") is not None
except ModuleNotFoundError:
    HAVE_YAML = False


class TypeStrings(unittest.TestCase):
    def test_openapi_31_shapes(self) -> None:
        text = gen.type_str(
            {"anyOf": [{"type": "string", "format": "date-time"}, {"type": "null"}]}
        )
        self.assertEqual(text, "string (date-time) or null")
        self.assertEqual(gen.type_str({"const": "ok"}), '`"ok"`')
        self.assertEqual(gen.type_str({"enum": ["a", "b"]}), 'one of `"a"`, `"b"`')
        self.assertEqual(
            gen.type_str({"type": "array", "items": {"type": "integer"}}), "array of integer"
        )
        self.assertEqual(
            gen.type_str({"type": "object", "additionalProperties": {"type": "string"}}),
            "map of string",
        )
        self.assertEqual(gen.type_str({}), "any")

    def test_ref_links_to_the_schema_page(self) -> None:
        text = gen.type_str({"$ref": "#/components/schemas/Run"})
        self.assertEqual(text, "{ref}`Run <schema-run>`")
        self.assertEqual(gen.type_str({"$ref": "#/$defs/Run"}, gen.plain_ref), "`Run`")

    def test_tables_escape_pipes_and_newlines(self) -> None:
        self.assertEqual(gen.cell("a | b\nc"), "a \\| b c")


class Contracts(unittest.TestCase):
    def test_rest_pages_cover_every_operation_once(self) -> None:
        pages = gen.rest_pages(ROOT)
        documents = gen.load_openapi(ROOT)
        self.assertTrue(documents, "at least the toolkit's contract file is present")
        expected = {
            (path, method)
            for _, document in documents
            for path, item in document["paths"].items()
            for method in item
            if method in gen.METHODS
        }
        text = "\n".join(pages.values())
        for path, method in expected:
            self.assertEqual(text.count(f"## `{method.upper()} {path}`"), 1, (method, path))
        self.assertIn("rest/schemas.md", pages)
        schema_pages = [name for name in pages if name.startswith("rest/schemas/")]
        self.assertGreater(len(schema_pages), 1)
        for name in schema_pages:
            self.assertLessEqual(pages[name].count("\n## "), gen.SCHEMAS_PER_PAGE, name)
        self.assertIn("rest/index.md", pages)

    def test_every_schema_reference_has_a_target(self) -> None:
        pages = gen.rest_pages(ROOT)
        labels = {
            line[1:-2]
            for name, text in pages.items()
            if name.startswith("rest/schemas/")
            for line in text.splitlines()
            if line.startswith("(schema-")
        }
        used = set()
        for text in pages.values():
            for part in text.split("{ref}`")[1:]:
                target = part.split("`", 1)[0]
                if "<schema-" in target:
                    used.add(target.rsplit("<", 1)[1].rstrip(">"))
        self.assertTrue(used)
        self.assertEqual(used - labels, set())

    def test_no_internal_wording(self) -> None:
        text = "\n".join(gen.rest_pages(ROOT).values())
        self.assertNotIn("trusted network", text.lower())

    def test_missing_part_files_are_skipped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "contracts/openapi").mkdir(parents=True)
            source = (ROOT / "contracts/openapi/core-v1.json").read_text(encoding="utf-8")
            (root / "contracts/openapi/core-v1.json").write_text(source, encoding="utf-8")
            self.assertEqual([name for name, _ in gen.load_openapi(root)], [gen.OPENAPI_FILES[0]])
            self.assertEqual(gen.mcp_pages(root), {})

    def test_every_mcp_tool_is_listed_and_grouped(self) -> None:
        document = json.loads((ROOT / gen.MCP_TOOLS).read_text(encoding="utf-8"))
        pages = gen.mcp_pages(ROOT)
        for name in document["tools"]:
            self.assertIn(f"### `{name}`", pages["mcp-tools.md"])
            self.assertNotEqual(gen.tool_tier(name), "other", f"{name} has no group")
        # The bridge catalog is in the reference orchestration, which a toolkit-only checkout lacks.
        self.assertEqual("bridge-tools.md" in pages, (ROOT / gen.BRIDGE_TOOLS).is_file())


class Snapshots(unittest.TestCase):
    def test_cli_and_settings_pages(self) -> None:
        snapshots = gen.load_snapshots(ROOT)
        self.assertEqual(snapshots[0]["owner"], "core")
        pages = {**gen.cli_pages(ROOT), **gen.settings_pages(ROOT)}
        self.assertIn("## `geonemo-services api`", pages["server-cli/commands.md"])
        self.assertIn("### `geonemo-services gkb reset`", pages["server-cli/gkb.md"])
        self.assertIn("server-cli/gkb", pages["server-cli.md"])
        self.assertIn("`GEONEMO_PORT`", pages["settings.md"])

    def test_snapshots_hold_no_internal_hosts(self) -> None:
        for snapshot in gen.load_snapshots(ROOT):
            text = json.dumps(snapshot)
            for word in ("nvidia.com", "gitlab", "/scratch/", "/home/"):
                self.assertNotIn(word, text, snapshot["owner"])


class ClientCli(unittest.TestCase):
    def test_help_of_each_subcommand_is_captured(self) -> None:
        helps = {
            "": "usage: geonemo [-h] {login,whoami}\n\npositional arguments:\n  {login,whoami}\n",
            "login": "usage: geonemo login [-h]\n",
            "whoami": "usage: geonemo whoami [-h]\n",
        }
        page = gen.client_cli_pages(lambda args: helps[" ".join(args[:-1])])["client-cli.md"]
        self.assertIn("## `geonemo login`", page)
        self.assertIn("## `geonemo whoami`", page)


class Deployment(unittest.TestCase):
    def test_parts_page_lists_each_part_and_provider(self) -> None:
        text = gen.parts_page(ROOT)
        self.assertIn("`sentinel`", text)
        self.assertIn("`agent_orchestration`", text)
        self.assertEqual(gen.providers(ROOT)["agent_orchestration"], ["nemo", "none"])

    @unittest.skipUnless(HAVE_YAML, "PyYAML is not installed")
    def test_compose_page_lists_toolkit_services(self) -> None:
        text = gen.compose_page(ROOT)
        self.assertIn("`gkb-worker`", text)
        self.assertIn("## Production stack", text)

    def test_json_schema_page_lists_each_file(self) -> None:
        text = gen.schemas_page(ROOT)
        for path in (ROOT / "contracts/schemas").rglob("*.json"):
            self.assertIn(path.relative_to(ROOT).as_posix(), text)
        self.assertNotIn("https://", text)

    def test_python_client_page_has_the_client_and_errors(self) -> None:
        pages = gen.python_client_pages(ROOT)
        self.assertIn(
            ".. autoclass:: geonemo.client.GeoNeMoClient", pages["python-client/client.md"]
        )
        self.assertIn(
            ".. autoexception:: geonemo.client.errors.ServicesClientError",
            pages["python-client/errors.md"],
        )
        self.assertIn("python-client/gkb", pages["python-client.md"])
        self.assertNotIn("Fake", pages["python-client/gkb.md"])


if __name__ == "__main__":
    unittest.main()

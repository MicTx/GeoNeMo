# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The contracts at the repository root: each exists once, and nothing copies it."""

import json
import tempfile
import unittest
from pathlib import Path

from ci import sync_contracts

ROOT = Path(__file__).resolve().parents[1]


class ContractTests(unittest.TestCase):
    def test_contracts_exist_and_none_is_copied(self):
        self.assertEqual(sync_contracts.drift(), [])
        self.assertEqual(sync_contracts.pairs(), [])

    def test_contracts_parse_and_keep_their_shape(self):
        openapi = json.loads((ROOT / "contracts/openapi/v1.json").read_text())
        self.assertTrue(openapi["openapi"].startswith("3."))
        self.assertIsInstance(openapi["paths"], dict)
        catalog = json.loads((ROOT / "contracts/mcp/tools-v1.json").read_text())
        self.assertEqual(set(catalog), {"resource_templates", "resources", "tools"})
        self.assertTrue(catalog["tools"])
        for path in (ROOT / "contracts/schemas").rglob("*.json"):
            self.assertIn("$schema", json.loads(path.read_text()), path)

    def test_every_contract_file_is_listed(self):
        sources = {str(source) for source in sync_contracts.sources()}
        files = {
            str(path.relative_to(ROOT))
            for path in (ROOT / "contracts").rglob("*")
            if path.is_file() and path.suffix == ".json"
        }
        self.assertEqual(files - sources, set(), "list new contracts in contracts/copies.toml")
        for source in sources:
            self.assertTrue((ROOT / source).is_file(), source)

    def test_a_contract_may_have_no_copy(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "contracts/schemas").mkdir(parents=True)
            (root / "contracts/copies.toml").write_text(
                '[[contract]]\nsource = "contracts/schemas/new-v1.schema.json"\n'
            )
            (root / "contracts/schemas/new-v1.schema.json").write_text("{}\n")
            self.assertEqual(
                sync_contracts.sources(root), [Path("contracts/schemas/new-v1.schema.json")]
            )
            self.assertEqual(sync_contracts.pairs(root), [])
            self.assertEqual(sync_contracts.drift(root), [])

    def test_a_missing_contract_or_stale_copy_is_reported(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "contracts/openapi").mkdir(parents=True)
            (root / "contracts/copies.toml").write_text(
                '[[copy]]\nsource = "contracts/openapi/v1.json"\ncopy = "old/v1.json"\n'
                '[[contract]]\nsource = "contracts/mcp/tools-v1.json"\n'
            )
            (root / "contracts/openapi/v1.json").write_text("{}\n")
            self.assertEqual(
                sync_contracts.drift(root),
                [
                    "missing contract contracts/mcp/tools-v1.json",
                    "missing copy old/v1.json of contracts/openapi/v1.json",
                ],
            )
            (root / "old").mkdir()
            (root / "old/v1.json").write_text('{"changed": true}\n')
            self.assertIn(
                "old/v1.json differs from contracts/openapi/v1.json", sync_contracts.drift(root)
            )

    def test_no_copy_remains_at_a_pre_restructure_path(self):
        for old in (
            "services/openapi/v1.json",
            "services/contracts/production-mcp.json",
            "services/extensions/gkb.review-v1.schema.json",
            "knowledge/gkb/extensions/gkb.review-v1.schema.json",
        ):
            self.assertFalse((ROOT / old).exists(), old)


if __name__ == "__main__":
    unittest.main()

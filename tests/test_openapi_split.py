# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The contract files are cut from v1.json without changing it, one owner per operation."""

import contextlib
import importlib.util
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ci import split_openapi
from ci.split_openapi import Owner, Owners, SplitError

ROOT = Path(__file__).resolve().parents[1]
OPENAPI = ROOT / "contracts/openapi"
try:  # the root tests also run without the server's environment
    SERVER = importlib.util.find_spec("geonemo.core.api") is not None
except ModuleNotFoundError:
    SERVER = False


def operations(document: dict) -> dict:
    return {
        (path, method): operation
        for path, item in document["paths"].items()
        for method, operation in item.items()
        if method in split_openapi.METHODS
    }


def owner(path: str, *operations: tuple[str, str]) -> Owner:
    return Owner(path, path, f"{path} operations", frozenset(operations))


class SplitLogic(unittest.TestCase):
    def setUp(self) -> None:
        ref = {"$ref": "#/components/schemas/Run"}
        self.document = {
            "openapi": "3.1.0",
            "info": {"title": "x", "version": "1"},
            "security": [{"ApiBearer": []}],
            "components": {
                "schemas": {
                    "Run": {"properties": {"status": {"$ref": "#/components/schemas/Status"}}},
                    "Status": {"enum": ["ok"]},
                    "Unused": {"type": "string"},
                },
                "securitySchemes": {"ApiBearer": {"type": "http"}},
            },
            "paths": {
                "/v1/catalog": {"get": {"operationId": "catalog"}},
                "/v1/runs": {
                    "get": {"responses": {"200": {"content": {"j": {"schema": ref}}}}},
                    "parameters": [],
                },
                "/v1/telemetry": {"post": {"operationId": "telemetry"}},
            },
        }
        self.core = owner("core", ("/v1/catalog", "get"))
        self.agent = owner("agent", ("/v1/runs", "get"))
        self.monitoring = owner("monitoring", ("/v1/telemetry", "post"))
        self.owners = Owners((self.core, self.agent, self.monitoring))

    def test_each_owner_gets_its_operations(self) -> None:
        documents = split_openapi.split(self.document, self.owners)
        self.assertEqual(set(documents), {"core", "agent", "monitoring"})
        self.assertEqual(set(documents["core"]["paths"]), {"/v1/catalog"})
        self.assertEqual(set(documents["agent"]["paths"]), {"/v1/runs"})
        self.assertEqual(set(documents["monitoring"]["paths"]), {"/v1/telemetry"})
        self.assertEqual(documents["monitoring"]["info"]["title"], "monitoring")

    def test_each_document_carries_the_schemas_its_operations_reach(self) -> None:
        documents = split_openapi.split(self.document, self.owners)
        agent = documents["agent"]["components"]
        self.assertEqual(set(agent["schemas"]), {"Run", "Status"})
        self.assertEqual(documents["core"]["components"]["schemas"], {})
        self.assertEqual(agent["securitySchemes"], {"ApiBearer": {"type": "http"}})

    def test_path_level_fields_stay_with_the_kept_operations(self) -> None:
        agent = split_openapi.split(self.document, self.owners)["agent"]
        self.assertEqual(agent["paths"]["/v1/runs"]["parameters"], [])

    def test_an_operation_with_two_owners_is_refused(self) -> None:
        both = owner("both", ("/v1/telemetry", "post"), ("/v1/runs", "get"))
        with self.assertRaises(SplitError) as raised:
            split_openapi.split(self.document, Owners((self.core, self.agent, both)))
        self.assertEqual(raised.exception.problems, ["GET /v1/runs is declared by agent and both"])

    def test_an_operation_without_an_owner_is_refused(self) -> None:
        with self.assertRaises(SplitError) as raised:
            split_openapi.split(self.document, Owners((self.core, self.agent)))
        self.assertEqual(raised.exception.problems, ["POST /v1/telemetry is declared by no owner"])

    def test_a_missing_part_may_own_the_unclaimed_operations(self) -> None:
        documents = split_openapi.split(
            self.document, Owners((self.core, self.agent), missing=("monitoring",))
        )
        self.assertEqual(set(documents), {"core", "agent"})

    def test_operations_outside_the_document_are_ignored(self) -> None:
        extra = owner("monitoring", ("/v1/telemetry", "post"), ("/v1/hidden", "get"))
        documents = split_openapi.split(self.document, Owners((self.core, self.agent, extra)))
        self.assertEqual(set(documents["monitoring"]["paths"]), {"/v1/telemetry"})


class Main(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "contracts/openapi").mkdir(parents=True)
        shutil.copy(OPENAPI / "v1.json", self.root / "contracts/openapi/v1.json")

    def run_main(self, *argv: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = split_openapi.main(list(argv), root=self.root)
        return code, out.getvalue(), err.getvalue()

    @unittest.skipUnless(SERVER, "needs the server's environment")
    def test_a_checkout_without_the_parts_checks_the_toolkit_file(self) -> None:
        # Section 2.7: with packs/ and reference/ gone, the toolkit's file is still cut and
        # checked, and the missing parts' files are skipped.
        shutil.copy(ROOT / "pyproject.toml", self.root / "pyproject.toml")
        (self.root / split_openapi.PARTS_LIST).parent.mkdir(parents=True)
        shutil.copy(ROOT / split_openapi.PARTS_LIST, self.root / split_openapi.PARTS_LIST)
        shutil.copy(ROOT / split_openapi.CORE, self.root / split_openapi.CORE)
        code, out, err = self.run_main("--check")
        self.assertEqual((code, err), (0, ""))
        self.assertIn("skipped the missing parts", out)
        self.assertIn(f"{split_openapi.CORE}: ", out)
        self.assertNotIn(split_openapi.AGENT_SERVICE, out)

    def fake_owners(self, *, empty: tuple[str, ...] = ()) -> Owners:
        every = frozenset(split_openapi.operations(json.loads((OPENAPI / "v1.json").read_text())))
        return Owners((Owner("part/openapi/part-v1.json", "t", "d", every),), empty=empty)

    def test_write_creates_the_folder_and_check_then_passes(self) -> None:
        with mock.patch.object(split_openapi, "owners", return_value=self.fake_owners()):
            self.assertEqual(self.run_main("--write")[0], 0)
            self.assertTrue((self.root / "part/openapi/part-v1.json").is_file())
            self.assertEqual(self.run_main("--check")[0], 0)
            (self.root / "part/openapi/part-v1.json").write_text("{}\n")
            code, _, err = self.run_main("--check")
        self.assertEqual(code, 1)
        self.assertIn("part/openapi/part-v1.json is out of date", err)

    def test_a_left_over_file_is_reported_then_removed(self) -> None:
        left = self.root / "old/openapi/old-v1.json"
        left.parent.mkdir(parents=True)
        left.write_text("{}\n")
        found = self.fake_owners(empty=("old/openapi/old-v1.json",))
        with mock.patch.object(split_openapi, "owners", return_value=found):
            code, _, err = self.run_main("--check")
            self.assertEqual(code, 1)
            self.assertIn("old/openapi/old-v1.json is left over", err)
            self.run_main("--write")
        self.assertFalse(left.exists())

    def test_an_operation_with_no_owner_fails_the_check(self) -> None:
        found = Owners((Owner("part/openapi/part-v1.json", "t", "d", frozenset()),))
        with mock.patch.object(split_openapi, "owners", return_value=found):
            code, _, err = self.run_main("--check")
        self.assertEqual(code, 1)
        self.assertIn("is declared by no owner", err)


class Placement(unittest.TestCase):
    def test_each_listed_part_has_its_file_in_its_folder(self) -> None:
        parts = split_openapi.listed_parts()
        for part in parts:
            if part.folder is None:
                self.assertIsNone(part.contract, part.name)
                continue
            self.assertTrue((ROOT / part.folder / "pyproject.toml").is_file(), part.name)
            if part.module == split_openapi.AGENT_SERVICE_PART:
                self.assertEqual(part.contract, split_openapi.AGENT_SERVICE)
            else:
                self.assertEqual(
                    part.contract, f"{part.folder.as_posix()}/openapi/{part.name}-v1.json"
                )


def committed() -> tuple[dict[str, dict], bool]:
    """Every committed contract file cut from v1.json, and whether every listed part is here."""
    parts = split_openapi.listed_parts()
    paths = [split_openapi.CORE, split_openapi.AGENT_SERVICE]
    paths += [part.contract for part in parts if part.contract and part.contract not in paths]
    files = {
        path: json.loads((ROOT / path).read_text(encoding="utf-8"))
        for path in paths
        if (ROOT / path).is_file()
    }
    return files, all(part.folder is not None for part in parts)


class CommittedSplit(unittest.TestCase):
    def setUp(self) -> None:
        self.v1 = json.loads((OPENAPI / "v1.json").read_text(encoding="utf-8"))
        self.files, self.complete = committed()

    def test_the_toolkit_and_agent_service_files_are_in_contracts(self) -> None:
        self.assertIn(split_openapi.CORE, self.files)
        self.assertIn(split_openapi.AGENT_SERVICE, self.files)

    def test_each_operation_is_the_served_one_and_in_exactly_one_file(self) -> None:
        served = operations(self.v1)
        owners: dict[tuple[str, str], list[str]] = {}
        for path, document in self.files.items():
            for key, operation in operations(document).items():
                self.assertEqual(operation, served[key], (path, key))
                owners.setdefault(key, []).append(path)
        self.assertEqual({key: paths for key, paths in owners.items() if len(paths) > 1}, {})
        if self.complete:
            # Decision P181: every operation of v1.json is in a contract file.
            self.assertEqual(set(served) - set(owners), set())

    def test_every_referenced_schema_is_present_and_unchanged(self) -> None:
        for path, document in self.files.items():
            schemas = document["components"]["schemas"]
            self.assertEqual(schemas, split_openapi._schemas(self.v1, document["paths"]), path)
            for name, schema in schemas.items():
                self.assertEqual(schema, self.v1["components"]["schemas"][name], (path, name))

    def test_the_agent_service_carries_the_shared_run_models(self) -> None:
        agent = self.files[split_openapi.AGENT_SERVICE]
        self.assertIn("Run", agent["components"]["schemas"])
        self.assertIn("RunStatus", agent["components"]["schemas"])

if __name__ == "__main__":
    unittest.main()

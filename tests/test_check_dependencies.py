# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ci/check_dependencies.py refuses packages nobody approved."""

import importlib.util
import sys
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "check_dependencies", ROOT / "ci/check_dependencies.py"
)
check = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = check
spec.loader.exec_module(check)

APPROVED = {
    "ecosystem": "pypi",
    "name": "Shiny_Lib",
    "issue": 7,
    "reason": "needed",
}


def document(pypi=(), npm=(), approved=()):
    return {"baseline": {"pypi": list(pypi), "npm": list(npm)}, "approved": list(approved)}


def used(*packages):
    return {check.key(ecosystem, name): {"server"} for ecosystem, name in packages}


class DependencyCheckTests(unittest.TestCase):
    def test_listed_packages_pass_and_python_names_are_normalized(self):
        errors, _ = check.evaluate(
            used(("pypi", "Typing.Extensions"), ("npm", "@scope/pkg"), ("pypi", "shiny-lib")),
            document(pypi=["typing_extensions"], npm=["@scope/pkg"], approved=[APPROVED]),
            None,
        )
        self.assertEqual(errors, [])

    def test_a_package_nobody_approved_fails_with_the_entry_to_add(self):
        errors, _ = check.evaluate(
            used(("pypi", "numpy"), ("npm", "left-pad")), document(["numpy"]), None
        )
        self.assertEqual(len(errors), 1)
        self.assertIn("npm:left-pad is used (server) but not approved", errors[0])
        self.assertIn('name = "left-pad"', errors[0])

    def test_npm_names_are_not_normalized(self):
        errors, _ = check.evaluate(used(("npm", "Left_Pad")), document(npm=["left-pad"]), None)
        self.assertEqual(len(errors), 1)

    def test_an_approval_needs_every_field(self):
        partial = {**APPROVED, "reason": ""}
        errors, _ = check.evaluate(used(("pypi", "shiny-lib")), document(approved=[partial]), None)
        self.assertEqual(errors, [f"{check.LIST}: approved entry pypi:shiny-lib lacks reason"])

    def test_the_baseline_is_frozen_against_the_base(self):
        base = document(["numpy"])
        errors, _ = check.evaluate(
            used(("pypi", "numpy"), ("pypi", "torch")), document(["numpy", "torch"]), base
        )
        self.assertEqual(len(errors), 1)
        self.assertIn("pypi:torch was added to the baseline", errors[0])
        errors, notes = check.evaluate(
            used(("pypi", "numpy"), ("pypi", "shiny-lib")),
            document(["numpy"], approved=[APPROVED]),
            base,
        )
        self.assertEqual(errors, [])
        self.assertIn("approved in this change: pypi:shiny-lib (issue #7): needed", notes)

    def test_removing_a_package_is_allowed(self):
        errors, notes = check.evaluate(used(), document(["numpy"]), document(["numpy", "torch"]))
        self.assertEqual(errors, [])
        self.assertIn("1 listed packages are no longer used", notes[0])

    def test_requirement_names(self):
        text = "# comment\n-r other.txt\nnumpy>=1,<3\ntorch==2.1 ; python_version>'3'\n\n"
        self.assertEqual(check.requirement_names(text), {"numpy", "torch"})

    def test_the_committed_list_is_well_formed(self):
        document_ = tomllib.loads((ROOT / check.LIST).read_text())
        self.assertEqual(set(document_["baseline"]), set(check.ECOSYSTEMS))
        for ecosystem, names in document_["baseline"].items():
            self.assertEqual(names, sorted(set(names)), f"{ecosystem} baseline is not sorted")
        errors, _ = check.evaluate({}, document_, None)
        self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()

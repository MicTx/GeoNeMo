# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The server's and parts' pyproject files list every package in their folders (phase 5)."""

import unittest

from ci import server_packages

# The parts that build with package-dir besides the server; a part that is not here is skipped.
PARTS = (
    "packs/sentinel",
    "packs/maritime",
    "packs/clay",
    "packs/nemotron",
    "reference/application/monitoring",
    "reference/orchestration/agent-service",
)


class PackagingTests(unittest.TestCase):
    def test_every_package_folder_is_listed(self):
        found = server_packages.distributions()
        self.assertIn(server_packages.ROOT / "pyproject.toml", found)
        present = [part for part in PARTS if (server_packages.ROOT / part).is_dir()]
        self.assertGreaterEqual(len(found), 1 + len(present))
        for pyproject in found:
            with self.subTest(pyproject=str(pyproject.relative_to(server_packages.ROOT))):
                _, configured = server_packages.configured(pyproject)
                self.assertEqual(sorted(configured), server_packages.expected(pyproject))

    def test_each_import_name_has_one_folder(self):
        layout = server_packages.layout()
        self.assertEqual(len(set(layout.values())), len(layout))
        self.assertEqual(layout["geonemo.core"].name, "core")
        self.assertEqual(layout["geonemo_services"].parent.name, "compat")


if __name__ == "__main__":
    unittest.main()

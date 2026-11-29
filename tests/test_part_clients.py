# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Each optional part's area clients ship with the part (#99, decision P119).

They are the part's ``client/`` folder. The part's server distribution ships the folder for
the server, and a light client distribution, built from the folder alone, ships it for
users' machines. Its wheel holds every module in the folder, at the folder's import path,
and depends only on the toolkit client and other parts' light clients.
"""

import tomllib
import unittest
from pathlib import Path

from ci import server_packages

ROOT = server_packages.ROOT
LIGHT_CLIENTS = {
    "packs/sentinel/client": "geonemo-sentinel-client",
    "packs/maritime/client": "geonemo-maritime-client",
    "reference/application/monitoring/client": "geonemo-monitoring-client",
    "reference/orchestration/agent-service/client": "geonemo-agent-service-client",
}


def import_path(folder: Path) -> str:
    """The folder's import name, from the server distributions' package layout."""
    for name, top in server_packages.layout().items():
        if folder.resolve().is_relative_to(top):
            return ".".join([name, *folder.resolve().relative_to(top).parts])
    raise AssertionError(f"{folder} is in no server distribution")


class LightClientTests(unittest.TestCase):
    def test_each_light_client_ships_its_whole_folder_at_its_import_path(self):
        for folder, name in LIGHT_CLIENTS.items():
            with self.subTest(folder=folder):
                path = ROOT / folder
                if not path.is_dir():
                    self.skipTest(f"{folder} is not here (design section 2.7)")
                project = tomllib.loads((path / "pyproject.toml").read_text(encoding="utf-8"))
                self.assertEqual(project["project"]["name"], name)
                wheel = project["tool"]["hatch"]["build"]["targets"]["wheel"]
                self.assertEqual(
                    sorted(wheel["only-include"]), sorted(p.name for p in path.glob("*.py"))
                )
                self.assertEqual(wheel["sources"], {"": import_path(path).replace(".", "/")})

    def test_light_clients_depend_only_on_light_clients(self):
        light = {"geonemo-client", *LIGHT_CLIENTS.values()}
        for folder in LIGHT_CLIENTS:
            with self.subTest(folder=folder):
                if not (ROOT / folder).is_dir():
                    self.skipTest(f"{folder} is not here (design section 2.7)")
                project = tomllib.loads((ROOT / folder / "pyproject.toml").read_text())
                for requirement in project["project"]["dependencies"]:
                    self.assertIn(requirement.split(">")[0].split("=")[0].strip(), light)

    def test_light_clients_stay_outside_the_workspace(self):
        workspace = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["uv"]["workspace"]
        for folder in LIGHT_CLIENTS:
            with self.subTest(folder=folder):
                self.assertIn(folder, workspace["exclude"])
                self.assertNotIn(folder, workspace["members"])


if __name__ == "__main__":
    unittest.main()

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Each deployment's parts list matches the configuration schema and the code."""

import shutil
import tempfile
import textwrap
import unittest
from pathlib import Path

import yaml

from ci import check_parts, import_rules

ROOT = Path(__file__).resolve().parents[1]
SERVER_IMAGE = ROOT / "deploy/images/server.Dockerfile"

TIERS = """
allowlist_max = 0

[[scan]]
base = "src"
package = "pkg"

[[rule]]
path = "src/pkg/"
tier = "core"

[[rule]]
path = "src/pkg/agents/"
tier = "reforch"

[[rule]]
path = "src/pkg/sentinel/"
tier = "pack:sentinel"

[[rule]]
path = "src/pkg/vessels/"
tier = "pack:maritime"
"""
PARTS = """
schema: geonemo.parts/v1
parts:
  - {name: agent-service, module: pkg.agents.part}
  - {name: maritime, module: pkg.vessels.part}
  - {name: sentinel, module: pkg.sentinel.part}
providers:
  agent_orchestration: nemo
  gpu_job_backend: nemo-platform-jobs
  detector_runtime: nemo-platform-jobs
  model_gateways: configs/gateways.yaml
  embedding_profiles: configs/profiles.yaml
"""


def loaded(path: Path) -> list[tuple[str, tuple[str, ...] | None]]:
    """What a parts list makes core load: each module, and the API services that load it."""
    parts = yaml.safe_load(path.read_text(encoding="utf-8"))["parts"]
    return [(part["module"], tuple(part.get("services") or ()) or None) for part in parts]


# A pack's package, whose geonemo-pack-* dependencies are the packs it requires.
PACK = """
[project]
name = "geonemo-pack-{name}"
dependencies = [{requires}]
"""


def absent_parts(parts: list[dict]) -> list[str]:
    """The listed parts whose folder is not here (a deleted optional part, section 2.7)."""
    config = import_rules.load()
    return [
        part["name"]
        for part in parts
        for scan in config.roots
        if part["module"].split(".")[: len(scan.prefix)] == scan.prefix
        and not (import_rules.ROOT / scan.folder).is_dir()
    ]


class EnvironmentTests(unittest.TestCase):
    def test_each_environment_has_a_valid_parts_list(self):
        files = check_parts.environments()
        self.assertEqual(
            [path.parent.name for path in files], ["development", "disposable", "production"]
        )
        for path in files:
            with self.subTest(path=path.parent.name):
                # A list that names a part that is not here fails the check, as it should.
                absent = absent_parts(yaml.safe_load(path.read_text(encoding="utf-8"))["parts"])
                if absent:
                    self.skipTest("optional parts not here: " + ", ".join(absent))
                self.assertEqual(check_parts.check(path), [])

    def test_the_server_image_loads_the_production_parts_list(self):
        # Core reads the parts list the image was built with (decision P135).
        image = SERVER_IMAGE.read_text(encoding="utf-8")
        self.assertIn("ARG GEONEMO_PARTS_LIST=deploy/production/parts.yaml", image)
        self.assertIn("COPY ${GEONEMO_PARTS_LIST} ./parts.yaml", image)
        self.assertIn("GEONEMO_PARTS_FILE=/app/parts.yaml", image)

    def test_stacks_that_run_the_default_image_load_its_parts(self):
        # The development and disposable stacks run the image built with the production
        # list, so they must name the same parts until their Compose builds pass their own.
        production = loaded(ROOT / "deploy/production/parts.yaml")
        for name in ("development", "disposable"):
            with self.subTest(environment=name):
                self.assertEqual(loaded(ROOT / f"deploy/{name}/parts.yaml"), production)

    def test_no_stack_overrides_its_parts_list(self):
        overrides = ("GEONEMO_PARTS", "GEONEMO_PARTS_FILE")
        for folder in ("deploy", "packs", "reference"):
            for path in (ROOT / folder).rglob("*"):
                skipped = "node_modules" in path.parts
                if path.suffix not in {".yml", ".yaml", ".env", ".sh"} or skipped:
                    continue
                text = path.read_text(encoding="utf-8", errors="replace")
                with self.subTest(path=path.relative_to(ROOT).as_posix()):
                    self.assertFalse([name for name in overrides if name in text])


class CheckTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        self.write("ci/boundaries/tiers.toml", TIERS)
        self.write("ci/boundaries/allowlist.txt", "")
        self.write("packs/sentinel/pyproject.toml", PACK.format(name="sentinel", requires=""))
        self.write(
            "packs/maritime/pyproject.toml",
            PACK.format(name="maritime", requires='"geonemo-pack-sentinel>=0.2.0,<0.3"'),
        )
        schema = ROOT / check_parts.SCHEMA
        (self.root / check_parts.SCHEMA).parent.mkdir(parents=True)
        shutil.copy(schema, self.root / check_parts.SCHEMA)
        for module in ("__init__", "config", "agents/__init__", "agents/part"):
            self.write(f"src/pkg/{module}.py")
        for module in ("sentinel/__init__", "sentinel/part", "vessels/__init__", "vessels/part"):
            self.write(f"src/pkg/{module}.py")
        self.write("configs/gateways.yaml", "gateways: [{id: local}]\n")
        self.write("configs/profiles.yaml", "profiles: [{id: one, gateway_id: local}]\n")

    def write(self, rel: str, text: str = "") -> Path:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text), encoding="utf-8")
        return path

    def errors(self, text: str = PARTS) -> list[str]:
        return check_parts.check(self.write("deploy/test/parts.yaml", text), self.root)

    def test_a_consistent_list_passes(self):
        self.assertEqual(self.errors(), [])

    def test_the_schema_rejects_unknown_providers_and_fields(self):
        errors = self.errors(PARTS.replace("nemo-platform-jobs\n  detector", "slurm\n  detector"))
        self.assertEqual(len(errors), 1)
        self.assertIn("providers/gpu_job_backend", errors[0])
        errors = self.errors(PARTS + "extra: true\n")
        self.assertIn("Additional properties are not allowed", errors[0])

    def test_a_missing_part_fails(self):
        (self.root / "src/pkg/vessels/part.py").unlink()
        self.assertIn("module pkg.vessels.part does not exist", self.errors()[0])

    def test_a_required_module_is_not_a_part(self):
        errors = self.errors(PARTS.replace("pkg.agents.part", "pkg.config"))
        self.assertIn("pkg.config is core, not an optional part", errors[0])

    def test_a_pack_needs_the_packs_it_requires(self):
        errors = self.errors(PARTS.replace("  - {name: sentinel, module: pkg.sentinel.part}\n", ""))
        self.assertEqual(errors, [f"{self.shown()}: part 'maritime' requires the sentinel pack"])

    def test_providers_agree_with_the_parts(self):
        without_agents = PARTS.replace("  - {name: agent-service, module: pkg.agents.part}\n", "")
        self.assertIn(
            "agent_orchestration nemo needs a reforch part", self.errors(without_agents)[0]
        )
        self.assertIn(
            "detector_runtime is none, but a pack:maritime part is listed",
            self.errors(
                PARTS.replace("detector_runtime: nemo-platform-jobs", "detector_runtime: none")
            )[0],
        )

    def test_parts_are_listed_once(self):
        twice = PARTS.replace(
            "parts:\n", "parts:\n  - {name: sentinel, module: pkg.sentinel.part}\n"
        )
        self.assertIn("is listed twice", self.errors(twice)[0])

    def test_profiles_name_registered_gateways(self):
        self.write("configs/profiles.yaml", "profiles: [{id: one, gateway_id: remote}]\n")
        self.assertIn("names unknown gateway 'remote'", self.errors()[0])

    def shown(self) -> str:
        return "deploy/test/parts.yaml"


if __name__ == "__main__":
    unittest.main()

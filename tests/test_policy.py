# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The production policy collects today's grants and matches the policy schema."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path

import yaml
from optional_parts import AGENT_TEMPLATES, MARITIME_AGENTS, needs

from ci import collect_policy

ROOT = Path(__file__).resolve().parents[1]


class PolicyChecks(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        for relative in (
            collect_policy.SCHEMA,
            collect_policy.AGENT_SERVICE_API,
            collect_policy.AGENT_SCOPE,
            Path("deploy/production/mcp-scope.json"),
            Path("deploy/production/gpu-controls.json"),
        ):
            (self.root / relative).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(ROOT / relative, self.root / relative)
        for part in (MARITIME_AGENTS, AGENT_TEMPLATES):
            if (ROOT / part).is_dir():  # an optional part that is not here has no roles
                shutil.copytree(ROOT / part / "agents", self.root / part / "agents")
        self.policy = self.root / "deploy/production/policy.yaml"
        self.policy.parent.mkdir(parents=True, exist_ok=True)
        self.policy.write_text(collect_policy.render("production", self.root), encoding="utf-8")

    @needs(MARITIME_AGENTS, AGENT_TEMPLATES)
    def test_the_committed_policies_are_current_and_valid(self) -> None:
        files = sorted(ROOT.glob("deploy/*/policy.yaml"))
        self.assertTrue(files)
        self.assertEqual([e for path in files for e in collect_policy.check(path)], [])

    @needs(MARITIME_AGENTS, AGENT_TEMPLATES)
    def test_every_grant_source_is_expressed(self) -> None:
        grants = collect_policy.collect("production", self.root)["grants"]
        kinds = {grant["subject"]["kind"] for grant in grants}
        self.assertEqual(kinds, {"role", "deployment", "mcp_server", "gpu_operators"})
        roles = {g["subject"]["name"] for g in grants if g["subject"]["kind"] == "role"}
        self.assertEqual(
            roles,
            {
                "eo-vessel-observer",
                "regional-eo-observer",
                "report-generator",
                "retrieval-assistant",
                "sar-vessel-observer",
                "vessel-collection-observer",
                "vessel-fusion-analyst",
            },
        )
        self.assertEqual(
            collect_policy.schema_errors(
                collect_policy.collect("production", self.root), self.root
            ),
            [],
        )

    @needs(MARITIME_AGENTS)
    def test_role_tools_come_from_the_agent_definition(self) -> None:
        grants = collect_policy.role_grants(self.root)
        spec = (
            self.root
            / "reference/orchestration/maritime/agents/vessel-fusion-analyst-spec/agent.yaml"
        )
        tools = yaml.safe_load(spec.read_text())["mcp"]["servers"]["geonemo"]["allowed_tools"]
        fusion = next(g for g in grants if g["subject"]["name"] == "vessel-fusion-analyst")
        self.assertEqual(fusion["tools"], tools)

    def test_a_changed_source_makes_the_policy_stale(self) -> None:
        scope = self.root / "deploy/production/mcp-scope.json"
        data = json.loads(scope.read_text())
        data["allowed_tools"].remove("vessel_detection_cancel")
        scope.write_text(json.dumps(data))
        self.assertIn("out of date", " ".join(collect_policy.check(self.policy, self.root)))

    def test_the_schema_refuses_an_unknown_capability(self) -> None:
        document = collect_policy.collect("production", self.root)
        document["grants"][0]["capabilities"] = ["root"]
        self.assertTrue(collect_policy.schema_errors(document, self.root))

    def test_the_mcp_scope_keeps_its_wildcards(self) -> None:
        grant = collect_policy.mcp_grant(self.root / "deploy/production/mcp-scope.json", self.root)
        self.assertEqual(grant["collections"], ["*"])
        self.assertEqual(grant["capabilities"], ["gkb.write"])

    def test_deployment_limits_follow_the_contracts(self) -> None:
        self.assertEqual(
            collect_policy.deployment_limits(self.root),
            {"tools": 64, "collections": 32, "datasets": 32},
        )
        api = self.root / collect_policy.AGENT_SERVICE_API
        document = json.loads(api.read_text())
        request = document["components"]["schemas"]["CreateDeploymentRequest"]["properties"]
        request["datasets"]["maxItems"] = 16
        api.write_text(json.dumps(document))
        self.assertIn("out of date", " ".join(collect_policy.check(self.policy, self.root)))

    @needs(MARITIME_AGENTS)
    def test_roles_in_pack_catalogs_are_collected(self) -> None:
        agents = self.root / "packs/example/agents"
        shutil.copytree(
            ROOT / "reference/orchestration/maritime/agents/vessel-fusion-analyst-spec",
            agents / "pack-analyst-spec",
        )
        (agents / "catalog.yaml").write_text(
            "schema_version: 1\nagents:\n- name: pack-analyst\n  lifecycle: active\n"
        )
        names = {g["subject"]["name"] for g in collect_policy.role_grants(self.root)}
        self.assertIn("pack-analyst", names)


if __name__ == "__main__":
    unittest.main()

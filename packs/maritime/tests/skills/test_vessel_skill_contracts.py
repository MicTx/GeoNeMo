# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

# The toolkit Skills component, whose docs describe these skills for code editors.
ROOT = Path(__file__).resolve().parents[4] / "skills"
SKILLS = Path(__file__).resolve().parents[2] / "skills"
S1 = SKILLS / "geonemo-sentinel-1-vessel-detection"
S2 = SKILLS / "geonemo-sentinel-2-vessel-detection"
KNOWLEDGE = SKILLS / "geonemo-ship-knowledge"

SHARED_TOOLS = {
    "vessel_detection_get_status",
    "vessel_detection_get_result",
    "vessel_detection_cancel",
}
CATALOG_TOOLS = {
    "catalog_list_collections",
    "catalog_search",
    "catalog_get_record",
}


def package_text(package: Path) -> str:
    return "\n".join(
        path.read_text(encoding="utf-8")
        for path in sorted(package.rglob("*"))
        if path.is_file()
        and "evals" not in path.parts
        and path.suffix in {".md", ".json", ".yml"}
    )


def test_finders_are_sensor_specific_and_have_standalone_renderers() -> None:
    expected = {
        S1: "sentinel_1_vessel_detection_start",
        S2: "sentinel_2_vessel_detection_start",
    }
    for package, start_tool in expected.items():
        source = package_text(package)
        assert start_tool in source
        assert SHARED_TOOLS <= {tool for tool in SHARED_TOOLS if tool in source}
        assert CATALOG_TOOLS <= {tool for tool in CATALOG_TOOLS if tool in source}

    assert "sentinel_2_vessel_detection_start" not in package_text(S1)
    assert "sentinel_1_vessel_detection_start" not in package_text(S2)
    assert (S1 / "scripts/render_vessel_report.py").is_file()
    assert (S1 / "scripts/vessel_report_common.py").read_bytes() == (S2 / "scripts/vessel_report_common.py").read_bytes()
    assert {path.name for path in (S2 / "scripts").glob("*.py")} == {
        "render_vessel_report.py", "vessel_report_common.py"
    }


def test_sentinel_2_visualization_preserves_detector_authority() -> None:
    skill = (S2 / "SKILL.md").read_text(encoding="utf-8")
    contracts = (S2 / "references/tool-contracts.md").read_text(encoding="utf-8")
    assert "vessel_detection_render_report" in skill
    assert "do not call\n   `vessel_detection_render_report`" in skill
    assert "new run-scoped workspace directory" in skill
    assert "run `scripts/render_vessel_report.py render` locally" in skill
    assert "Always give the user a clickable local link" in skill
    assert "report.html" in skill
    assert "add, remove, or reclassify a candidate" in skill
    assert "vessel-detection-visual-report/v1" in contracts
    assert "first 200 candidates" in contracts
    assert "native B04 grid" in contracts
    assert "unrestricted pixel over-zoom" in contracts
    assert "every result candidate" in contracts
    assert "nearby marker obscures its center" in contracts
    assert "product-manifest" in contracts
    assert "X-GeoNemo-Asset-SHA256" in contracts
    assert "publish, upload, or register the report with the GeoNeMo server" in contracts
    assert "absolute local `report/report.html` path" in contracts


def test_finders_keep_the_host_owned_runtime_boundary() -> None:
    for package in (S1, S2):
        skill = (package / "SKILL.md").read_text(encoding="utf-8")
        contracts = (package / "references/tool-contracts.md").read_text(encoding="utf-8")
        package_source = package_text(package).casefold()
        assert "exactly one" in skill.casefold()
        assert "collection" in skill and "record_id" in skill
        assert "Never fall back to a VLM" in skill
        for caller_control in ("path", "url", "model", "threshold", "gpu"):
            assert caller_control in package_source
        assert "The service, not the caller or skill" in contracts


def test_sentinel_2_accepts_l1c_and_l2a_without_injected_domain_warning() -> None:
    source = package_text(S2)
    assert "Both supported L1C and\nL2A products" in source
    assert "DOMAIN_SHIFT_UNVALIDATED" not in source
    assert "L2A" in (S2 / "SKILL.md").read_text(encoding="utf-8")


def test_finders_exact_read_one_discovered_record_before_submission() -> None:
    for package in (S1, S2):
        skill = (package / "SKILL.md").read_text(encoding="utf-8")
        contracts = (package / "references/tool-contracts.md").read_text(encoding="utf-8")
        assert "Search results are discovery only" in skill
        assert "exact unchanged `collection`, `record_id`" in skill
        assert '"text":null' in contracts
        assert '"bbox":[4.0,51.0,5.0,52.0]' in contracts
        assert '"when_from":"2026-09-11T00:00:00Z"' in contracts
        assert '"cursor":null,"limit":20' in contracts
        assert "does not prove that its private SAFE manifest is inference-ready" in contracts
        assert "asynchronous service controller validates" in contracts
        calls = [
            json.loads(block)
            for block in re.findall(r"```json\s*\n(.*?)\n```", contracts, re.DOTALL)
        ]
        search = calls[0]
        exact_read = next(call for call in calls if "record_id" in call and "idempotency_key" not in call)
        start = next(call for call in calls if "idempotency_key" in call)
        assert search["collection"] == exact_read["collection"] == start["collection"]
        assert exact_read["record_id"] == start["record_id"]


def test_code_editor_onboarding_uses_one_services_mcp_connection() -> None:
    guide = "\n".join(
        (ROOT.parent / "docs/use" / name).read_text(encoding="utf-8")
        for name in ("mcp.md", "vessel-detection.md")
    )
    normalized_guide = " ".join(guide.split())
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert '"transport":"streamable-http"' in guide
    assert '"url":"https://geonemo.example.com/mcp"' in guide
    assert "ssh -N -L" not in guide
    assert "authenticated HTTPS" in normalized_guide
    assert "Authentication does not establish tenant isolation" in normalized_guide
    assert "separate credential audiences" in normalized_guide
    assert "no `geonemo-agents`" in readme
    assert CATALOG_TOOLS | SHARED_TOOLS <= {
        tool for tool in CATALOG_TOOLS | SHARED_TOOLS if tool in guide
    }
    assert "sentinel_1_vessel_detection_start" in guide
    assert "sentinel_2_vessel_detection_start" in guide
    assert "Skill resources can still load" in normalized_guide
    assert "incomplete or not-ready product manifest" in guide


def test_ship_knowledge_supports_only_the_reviewed_extension_versions() -> None:
    validator = KNOWLEDGE / "scripts/validate_ship_artifact.py"
    module = ast.parse(validator.read_text(encoding="utf-8"), filename=str(validator))
    assignment = next(
        node
        for node in module.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "KNOWN" for target in node.targets)
    )
    assert ast.literal_eval(assignment.value) == {
        "geonemo.ship-campaign/v1",
        "geonemo.ship-detection/v4",
        "geonemo.ship-lineage/v1",
        "geonemo.ship-observation/v4",
        "geonemo.ship-report/v1",
    }
    assert "geonemo.ship-analysis/v3" not in package_text(KNOWLEDGE)
    assert "geonemo.ship-detection/v3" not in package_text(KNOWLEDGE)


def test_ship_knowledge_preserves_exact_read_and_publication_boundaries() -> None:
    skill = (KNOWLEDGE / "SKILL.md").read_text(encoding="utf-8")
    assert "every unchanged" in skill
    assert "Search is discovery only" in skill
    assert "explicit `gkb.write` authority" in skill
    assert "Never claim persistence from a draft or commit plan" in skill
    assert "Failed or cancelled detector runs are failures, not zero-count observations" in skill

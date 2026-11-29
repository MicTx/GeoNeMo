# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Each stack combines the overlays of the parts its parts.yaml lists (design section 2.8)."""

from __future__ import annotations

import subprocess
import sys

import pytest
import yaml

import compose_stack
from deploy_parts import listed, missing, needs, present

ROOT = compose_stack.ROOT
compose_files = compose_stack.compose_files
PARTS = ("reference/application", "reference/orchestration", "packs/maritime")


@pytest.mark.parametrize(
    "path", sorted(ROOT.glob("deploy/*/parts.yaml")), ids=lambda p: p.parent.name
)
def test_the_standard_library_reader_matches_yaml(path):
    assert compose_files.read_parts(path) == yaml.safe_load(path.read_text())["parts"]


@needs(*listed("production"))
def test_production_combines_each_part_overlay_and_mirror_in_order():
    assert compose_files.stack(
        "production", ["deploy/production/compose.yml", "deploy/media.yml"], require=True
    ) == [
        "deploy/compose.yml",
        *(f"{part}/compose/compose.yml" for part in PARTS),
        "deploy/production/compose.yml",
        "reference/application/compose/production/compose.yml",
        "reference/orchestration/compose/production/compose.yml",
        "deploy/media.yml",
        "reference/orchestration/compose/media.yml",
        "packs/maritime/compose/media.yml",
    ]


@needs("packs/clay")
def test_a_part_overlay_is_added_as_it_is():
    files = compose_files.stack("production", ["packs/clay/compose/production.yml"])
    assert files[-1] == "packs/clay/compose/production.yml"


def _root(tmp_path, modules):
    (tmp_path / "deploy/sample").mkdir(parents=True)
    (tmp_path / "deploy/compose.yml").write_text("services: {}\n")
    (tmp_path / "deploy/sample/compose.yml").write_text("services: {}\n")
    parts = "".join(f"  - name: {name}\n    module: {module}\n" for name, module in modules)
    (tmp_path / "deploy/sample/parts.yaml").write_text(f"schema: geonemo.parts/v1\nparts:\n{parts}")
    present = tmp_path / "reference/orchestration/agent-service"
    present.mkdir(parents=True)
    (present / "part.py").write_text("")
    (tmp_path / "reference/orchestration/compose/sample").mkdir(parents=True)
    for name in ("compose.yml", "sample/compose.yml"):
        (tmp_path / "reference/orchestration/compose" / name).write_text("services: {}\n")
    return tmp_path


def test_development_and_ci_skip_a_missing_part(tmp_path):
    root = _root(
        tmp_path,
        [
            ("missing", "geonemo.packs.missing.part"),
            ("agent-service", "geonemo.reference.orchestration.agent_service.part"),
        ],
    )
    notes = []
    files = compose_files.stack(
        "sample",
        ["deploy/sample/compose.yml", "packs/missing/compose/sample.yml"],
        root=root,
        warn=notes.append,
    )
    assert files == [
        "deploy/compose.yml",
        "reference/orchestration/compose/compose.yml",
        "deploy/sample/compose.yml",
        "reference/orchestration/compose/sample/compose.yml",
    ]
    assert notes == [
        "skipping missing part missing (geonemo.packs.missing.part)",
        "skipping packs/missing/compose/sample.yml: its part is missing",
    ]


def test_production_refuses_a_listed_part_that_is_missing(tmp_path):
    root = _root(tmp_path, [("missing", "geonemo.packs.missing.part")])
    with pytest.raises(compose_files.StackError, match="lists parts that are missing: missing"):
        compose_files.stack("sample", require=True, root=root)


@pytest.mark.parametrize(
    "overlays",
    [["/etc/compose.yml"], ["deploy/../x.yml"], ["deploy/none.yml"], ["tools/compose.yml"]],
)
def test_overlays_must_be_existing_repository_files(overlays):
    with pytest.raises(compose_files.StackError):
        compose_files.stack("development", overlays)


def test_it_runs_on_the_bare_standard_library():
    # Production hosts and CI's docker image have no third-party packages. Production
    # requires every part it lists; without them (section 2.7) the check skips them instead.
    require = [] if missing(*listed("production")) else ["--require"]
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            str(ROOT / "deploy/compose_files.py"),
            *require,
            "production",
            "deploy/production/compose.yml",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.splitlines()[:2] == ["-f", "deploy/compose.yml"]


def _overlay_services(path):
    return set(compose_stack.load(path).get("services") or {})


def test_deploy_overlays_name_no_optional_parts_services():
    """So that a stack still renders when a part is missing."""
    owned = compose_stack.owners()
    assert present(
        {
            "reference/application": {"console", "phoenix"},
            "reference/orchestration": {"agent-controller"},
            "packs/maritime": {"vessel-controller"},
        }
    ) <= set(owned)
    for path in sorted(ROOT.glob("deploy/**/*.yml")):
        if path.name == "templates.yml":
            continue
        named = _overlay_services(path) & set(owned)
        assert not named, (path.relative_to(ROOT), named)


def test_a_parts_overlays_name_only_its_own_and_toolkit_services():
    owned = compose_stack.owners()
    for path in sorted(ROOT.glob("*/*/compose/**/*.yml")):
        part = path.relative_to(ROOT).parts[:2]
        # The collection canary runs only with the parts it names (its script checks).
        if path.name == "collection-canary.yml":
            continue
        others = {
            s for s in _overlay_services(path) if owned.get(s, "/".join(part)) != "/".join(part)
        }
        assert not others, (path.relative_to(ROOT), others)


def test_server_processes_share_one_environment():
    services = compose_stack.stack()["services"]
    shared = compose_stack.shared_environment()
    names = {"services-api", "gkb-worker"} | present(
        {
            "reference/application": {"monitoring-api", "telemetry-retention", "agent-monitor"},
            "reference/orchestration": {"agent-service-api", "agent-controller"},
            "packs/maritime": {"vessel-controller"},
        }
    )
    # The API processes that do not load the agent service part get no agents database
    # login (decision P217); every other setting is the same.
    toolkit = {"services-api", "monitoring-api"}
    agents = "GEONEMO_AGENTS_DATABASE_URL"
    for name in sorted(names):
        environment = services[name]["environment"]
        expected = {k: v for k, v in shared.items() if name not in toolkit or k != agents}
        assert {k: environment[k] for k in expected} == expected, name
        assert (agents in environment) is (name not in toolkit), name
        assert environment["GEONEMO_ACCESS_DATABASE_URL"] == shared["GEONEMO_ACCESS_DATABASE_URL"]


def test_the_shared_development_api_settings_leave_vessel_detection_off():
    """The development stack starts no pack's own services, so it turns on no feature
    that needs one: with the flags on and no vessel controller, readiness fails.
    """
    templates = yaml.safe_load((ROOT / "deploy/development/templates.yml").read_text())["services"]
    assert not [name for name in templates["api"]["environment"] if "VESSEL" in name]
    # The lifecycle project starts the controller, so it keeps the feature on.
    assert templates["lifecycle"]["environment"]["GEONEMO_VESSEL_DETECTION_ENABLED"] == "1"
    base = (ROOT / "deploy/templates.yml").read_text()
    for flag in ("ENABLED", "S1_ENABLED", "S2_ENABLED"):
        name = f"GEONEMO_VESSEL_DETECTION_{flag}"
        assert f"{name}: ${{{name}:-0}}" in base

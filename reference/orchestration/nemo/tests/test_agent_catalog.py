# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import httpx
import pytest
import yaml

from ci.sync_agent_catalog import sync_catalog
from ci.validate_agent_catalog import (
    AGENT_ROOTS,
    agent_definitions,
    agent_roots,
    load_catalog,
    load_catalogs,
)


def test_catalog_sync_module_cli_loads_from_repository_root() -> None:
    root = Path(__file__).parents[1]
    result = subprocess.run(
        [sys.executable, "-m", "ci.sync_agent_catalog", "--help"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "--services-url" in result.stdout


def test_checked_in_catalogs_match_all_native_agents() -> None:
    catalog = load_catalogs(agent_roots())

    definitions = {
        yaml.safe_load((directory / "agent.yaml").read_text())["name"]
        for directory in agent_definitions()
    }
    assert set(catalog) == definitions
    assert [root.name for root in agent_roots()] == ["agents", "agents"]
    assert [root.parent.name for root in agent_roots()] == ["templates", "maritime"]


def _root(base: Path, relative: str, names: list[str]) -> Path:
    root = base / relative
    for name in names:
        definition = root / f"{name}-spec" / "agent.yaml"
        definition.parent.mkdir(parents=True)
        definition.write_text(f"name: {name}\n", encoding="utf-8")
    entries = [
        {"name": name, "lifecycle": "active", "interaction_modes": ["chat"]} for name in names
    ]
    (root / "catalog.yaml").write_text(
        yaml.safe_dump({"schema_version": 1, "agents": entries}), encoding="utf-8"
    )
    return root


def test_agent_roots_merge_in_key_order_and_skip_a_missing_root(tmp_path: Path) -> None:
    component = tmp_path / "nemo"
    component.mkdir()
    _root(component, AGENT_ROOTS[0], ["zeta", "alpha"])

    assert agent_roots(component) == [component / AGENT_ROOTS[0]]
    assert [path.name for path in agent_definitions(component)] == ["alpha-spec", "zeta-spec"]

    _root(component, AGENT_ROOTS[1], ["middle"])
    assert [path.name for path in agent_definitions(component)] == [
        "alpha-spec",
        "middle-spec",
        "zeta-spec",
    ]
    assert set(load_catalogs(agent_roots(component))) == {"alpha", "middle", "zeta"}


def test_agent_roots_reject_names_repeated_across_roots(tmp_path: Path) -> None:
    component = tmp_path / "nemo"
    component.mkdir()
    _root(component, AGENT_ROOTS[0], ["alpha"])
    _root(component, AGENT_ROOTS[1], ["alpha"])

    with pytest.raises(ValueError, match="unique across agent roots"):
        agent_definitions(component)
    with pytest.raises(ValueError, match="duplicated across agent roots"):
        load_catalogs(agent_roots(component))


def test_agent_roots_require_at_least_one_root(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no native agent root"):
        agent_roots(tmp_path)


def test_catalog_rejects_missing_definition_entry(tmp_path: Path) -> None:
    agents = tmp_path / "agents"
    definition = agents / "example-spec" / "agent.yaml"
    definition.parent.mkdir(parents=True)
    definition.write_text("name: example\n", encoding="utf-8")
    catalog = tmp_path / "catalog.yaml"
    catalog.write_text(yaml.safe_dump({"schema_version": 1, "agents": []}), encoding="utf-8")

    with pytest.raises(ValueError, match="non-empty"):
        load_catalog(catalog, agents)


def test_catalog_sync_uses_protected_ci_headers_and_reviewed_payload(tmp_path: Path) -> None:
    agents = tmp_path / "agents"
    definition = agents / "example-spec" / "agent.yaml"
    definition.parent.mkdir(parents=True)
    definition.write_text("name: example\n", encoding="utf-8")
    catalog = agents / "catalog.yaml"
    catalog.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "agents": [
                    {
                        "name": "example",
                        "lifecycle": "deprecated",
                        "interaction_modes": [],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["X-GeoNemo-Protected-CI-Token"] == "secret"
        assert request.headers["X-GeoNemo-CI-Ref"] == "main"
        assert request.headers["X-GeoNemo-CI-Protected"] == "true"
        assert request.read()
        return httpx.Response(
            200,
            json={"source_revision": "a" * 40, "items": [{"name": "example"}]},
            request=request,
        )

    result = sync_catalog(
        services_url="https://services.test",
        roots=[agents],
        source_revision="a" * 40,
        ci_token="secret",
        ci_ref="main",
        ci_protected="true",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    assert result["source_revision"] == "a" * 40

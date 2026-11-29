# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ast
import importlib
import sys
from pathlib import Path


def test_public_package_imports_without_server_storage_or_mcp_modules():
    package = importlib.import_module("geonemo.client")
    assert package.GkbClient
    assert package.CatalogClient
    assert package.StatusClient
    assert package.FakeServicesClient


def test_client_source_contains_no_forbidden_implementation_dependencies():
    root = Path(__file__).parents[1] / "src" / "geonemo" / "client"
    forbidden = (
        "agent_harness",
        "fastapi",
        "psycopg",
        "pymilvus",
        "sqlalchemy",
        "mcp.server",
    )
    source = "\n".join(
        path.read_text(encoding="utf-8") for path in sorted(root.glob("*.py"))
    ).casefold()
    for dependency in forbidden:
        assert dependency.casefold() not in source


def test_the_models_module_imports():
    models = importlib.import_module("geonemo.client.models")
    assert all(hasattr(models, name) for name in models.__all__)


# The optional parts' area clients (#99). They ship as light client distributions, so they
# import only the toolkit client, its libraries and other parts' client areas.
REPOSITORY = Path(__file__).resolve().parents[3]
PART_CLIENTS = (
    "packs/maritime/client",
    "packs/sentinel/client",
    "reference/application/monitoring/client",
    "reference/orchestration/agent-service/client",
)
LIGHT = {"geonemo.client", "httpx", "pydantic", "yaml"}


def _client_area(module: str) -> bool:
    parts = module.split(".")
    return parts[:2] in (["geonemo", "packs"], ["geonemo", "reference"]) and "client" in parts


def _package(folder: str) -> str:
    """The import name of a part's client folder, such as geonemo.packs.maritime.client."""
    parts = folder.split("/")
    return ".".join(["geonemo", *(part.replace("-", "_") for part in parts)])


def _absolute(node: ast.ImportFrom, package: str) -> str:
    """A relative import resolved against the client folder's package."""
    if not node.level:
        return node.module or ""
    base = package.split(".")[: len(package.split(".")) - node.level + 1]
    return ".".join([*base, *([node.module] if node.module else [])])


def test_the_parts_client_areas_import_only_the_light_client():
    for folder in PART_CLIENTS:
        package = _package(folder)
        for path in sorted((REPOSITORY / folder).glob("*.py")):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.ImportFrom):
                    # A relative import must stay inside the client folder too.
                    names = [_absolute(node, package)]
                elif isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                else:
                    continue
                for name in names:
                    top = name.split(".")[0]
                    assert (
                        top in sys.stdlib_module_names
                        or top == "__future__"
                        or any(name == light or name.startswith(light + ".") for light in LIGHT)
                        or _client_area(name)
                    ), f"{path.relative_to(REPOSITORY)} imports {name}"

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The vessel worker images import the runtime contract without server libraries.

The worker images copy the server's source but install only the worker's requirements. The
runtime contract imports the maritime and Sentinel clients, so importing them must not run
server code that needs, for example, the settings library.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

# Libraries the server installs and the worker images do not.
SERVER_ONLY = (
    "authlib",
    "fastapi",
    "h3",
    "jsonschema",
    "mcp",
    "nemo_platform",
    "opentelemetry",
    "psycopg",
    "pydantic_settings",
    "starlette",
    "typer",
    "uvicorn",
)
PROGRAM = """
import importlib, importlib.abc, sys
blocked = set(sys.argv[2].split(","))
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in blocked:
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
sys.meta_path.insert(0, Block())
importlib.import_module(sys.argv[1])
"""


@pytest.mark.parametrize(
    "module",
    [
        "geonemo.packs.maritime.vessel_detection.runtime_contract",
        "geonemo_services.tools.vessel_detection.runtime_contract",
        "geonemo.packs.maritime.client.vessel_detection",
        "geonemo.packs.sentinel.client.sentinel",
    ],
)
def test_the_worker_imports_need_no_server_library(module):
    result = subprocess.run(
        [sys.executable, "-c", PROGRAM, module, ",".join(SERVER_ONLY)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr[-2000:]

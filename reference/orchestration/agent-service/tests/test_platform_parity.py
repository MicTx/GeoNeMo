# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The agent service's NeMo Platform client code matches tools' (decision P154).

A reference part does not import tools (rule R1), so the agent service keeps its own copy
of the SDK factory, the error mapping and the Platform Jobs capability reader. Both copies
serve the same locked NeMo Platform, so a change to one must be made to the other: this
compares their code, leaving out each module's docstring.
"""

from __future__ import annotations

import ast
import inspect

import pytest

from geonemo.reference.orchestration.agent_service.nemo_platform import (
    errors,
    job_capabilities,
    sdk,
)
from geonemo.tools import platform_jobs
from geonemo.tools.platform import errors as tools_errors
from geonemo.tools.platform import sdk as tools_sdk


def _code(module) -> str:
    tree = ast.parse(inspect.getsource(module))
    first = tree.body[0] if tree.body else None
    if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
        tree.body = tree.body[1:]
    return ast.dump(tree)


@pytest.mark.parametrize(
    ("copy", "original"),
    [(errors, tools_errors), (sdk, tools_sdk), (job_capabilities, platform_jobs)],
    ids=["errors", "sdk", "job_capabilities"],
)
def test_the_agent_service_copy_matches_tools(copy, original) -> None:
    assert _code(copy) == _code(original), (
        f"{copy.__name__} differs from {original.__name__}; change both (decision P154)"
    )

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from geonemo_agents.deepagents_compat import confined_absolute_path, patch_mcp_tools


def test_confined_absolute_skill_path_is_accepted(tmp_path: Path) -> None:
    skill = tmp_path / "skills" / "example" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text("skill", encoding="utf-8")

    assert confined_absolute_path(tmp_path, str(skill)) == skill


def test_absolute_path_outside_workspace_remains_virtual(tmp_path: Path) -> None:
    outside = tmp_path.parent / "outside" / "SKILL.md"

    assert confined_absolute_path(tmp_path, str(outside)) is None
    assert confined_absolute_path(tmp_path, "skills/example/SKILL.md") is None


def test_tool_recovery_is_scoped_and_idempotent() -> None:
    calls = []

    def converter(*args, **kwargs):
        calls.append((args, kwargs))
        return SimpleNamespace(handle_tool_error=False, handle_validation_error=False)

    tools = SimpleNamespace(convert_mcp_tool_to_langchain_tool=converter)
    patch_mcp_tools(tools)
    patched = tools.convert_mcp_tool_to_langchain_tool
    patch_mcp_tools(tools)
    assert tools.convert_mcp_tool_to_langchain_tool is patched

    scoped = patched("session", "tool", server_name="geonemo", tool_name_prefix=True)
    feedback = scoped.handle_tool_error(Exception("text must be a string"))
    assert "text must be a string" in feedback
    assert "correct invalid arguments" in feedback
    assert scoped.handle_validation_error(Exception("invalid text"))
    for name in (None, "other"):
        other = patched("session", "tool", server_name=name)
        assert other.handle_tool_error is False
        assert other.handle_validation_error is False
    assert calls[0] == (
        ("session", "tool"),
        {"server_name": "geonemo", "tool_name_prefix": True},
    )

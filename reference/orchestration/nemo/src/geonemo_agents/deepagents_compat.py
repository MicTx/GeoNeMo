# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Narrow compatibility for the locked Fabric/DeepAgents runtime."""

from __future__ import annotations

from functools import wraps
from pathlib import Path, PurePosixPath
from typing import Any


def _tool_error_feedback(error: Exception) -> str:
    return (
        f"GeoNemo tool call failed: {error}\n"
        "Check the tool schema and correct invalid arguments before retrying."
    )


def patch_mcp_tools(tools_module: Any) -> None:
    """Return declared MCP/validation errors as error ToolMessages for our bridge.

    LangChain's MCP adapter raises ToolException for MCP isError responses, but
    the locked ToolNode only handles ToolInvocationError by default. Enable the
    tool's own handlers, retaining error status and leaving transport/runtime
    exceptions untouched. Other MCP servers keep their original behavior.
    """

    original = tools_module.convert_mcp_tool_to_langchain_tool
    if getattr(original, "_geonemo_tool_error_recovery", False):
        return

    @wraps(original)
    def convert(*args: Any, **kwargs: Any) -> Any:
        tool = original(*args, **kwargs)
        if kwargs.get("server_name") == "geonemo":
            tool.handle_tool_error = _tool_error_feedback
            tool.handle_validation_error = _tool_error_feedback
        return tool

    convert._geonemo_tool_error_recovery = True
    tools_module.convert_mcp_tool_to_langchain_tool = convert


def _install_tool_error_recovery() -> None:
    try:
        from langchain_mcp_adapters import tools
    except ImportError:
        # Source-only bridge environments intentionally omit the agent runtime.
        return
    patch_mcp_tools(tools)


def confined_absolute_path(root: Path, key: str) -> Path | None:
    """Resolve an absolute path only when it remains inside *root*."""

    if not key.startswith("/"):
        return None
    candidate = Path(key).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError:
        return None
    return candidate


def install() -> None:
    """Install scoped tool recovery and Platform-native skill path support."""

    _install_tool_error_recovery()

    try:
        from deepagents.backends.filesystem import FilesystemBackend
        from deepagents.backends.utils import to_posix_path
        from deepagents.middleware import skills as skills_module
    except ImportError:
        # Source-only bridge environments intentionally do not install DeepAgents.
        return

    if getattr(FilesystemBackend, "_geonemo_confined_paths", False):
        return

    original = FilesystemBackend._resolve_path

    def resolve_path(self: Any, key: str) -> Path:
        if self.virtual_mode:
            confined = confined_absolute_path(self.cwd, key)
            if confined is not None:
                return confined
        return original(self, key)

    FilesystemBackend._resolve_path = resolve_path
    FilesystemBackend._geonemo_confined_paths = True

    if getattr(skills_module, "_geonemo_individual_skill_paths", False):
        return

    original_list = skills_module._list_skills_with_errors
    original_alist = skills_module._alist_skills_with_errors

    def manifest_path(source_path: str) -> str:
        return str(PurePosixPath(to_posix_path(source_path)) / "SKILL.md")

    def list_skills(backend: Any, source_path: str) -> tuple[list[Any], str | None]:
        skill_md_path = manifest_path(source_path)
        response = backend.download_files([skill_md_path])[0]
        if response.error == skills_module.FILE_NOT_FOUND:
            return original_list(backend, source_path)
        metadata = skills_module._skill_metadata_from_response(
            response, source_path, skill_md_path
        )
        return ([metadata] if metadata is not None else []), None

    async def alist_skills(backend: Any, source_path: str) -> tuple[list[Any], str | None]:
        skill_md_path = manifest_path(source_path)
        response = (await backend.adownload_files([skill_md_path]))[0]
        if response.error == skills_module.FILE_NOT_FOUND:
            return await original_alist(backend, source_path)
        metadata = skills_module._skill_metadata_from_response(
            response, source_path, skill_md_path
        )
        return ([metadata] if metadata is not None else []), None

    skills_module._list_skills_with_errors = list_skills
    skills_module._alist_skills_with_errors = alist_skills
    skills_module._geonemo_individual_skill_paths = True

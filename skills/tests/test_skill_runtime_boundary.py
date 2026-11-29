# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ast
from pathlib import Path
import re


ROOT = Path(__file__).parents[1]
SKILLS_ROOT = ROOT / "skills"

BANNED_ANYWHERE = {
    "/v1/chat/completions": "model completion endpoint",
    "/v1/completions": "model completion endpoint",
    "/v1/responses": "model response endpoint",
    "OPENAI_API_KEY": "model credential",
    "LITELLM_API_KEY": "model credential",
    "NVIDIA_API_KEY": "model credential",
    "ANTHROPIC_API_KEY": "model credential",
    "GEONEMO_SERVICE_TOKEN": "service credential",
    "GEONEMO_VLM_": "model runtime configuration",
    "GEONEMO_CATALOG_URL": "backend configuration",
    "GEONEMO_GKB_URL": "backend configuration",
    "serve --transport": "server command",
}
BANNED_IMPORTS = {
    "aiohttp": "network client/server",
    "anthropic": "model client",
    "asyncio": "asynchronous network/process runtime",
    "boto3": "network service client",
    "botocore": "network service client",
    "fastapi": "resident server",
    "fastmcp": "MCP server",
    "flask": "resident server",
    "ftplib": "network client",
    "grpc": "network RPC client/server",
    "http.client": "network client",
    "http.server": "resident server",
    "httpx": "network client",
    "imaplib": "network client",
    "importlib": "dynamic import mechanism",
    "litellm": "model client",
    "multiprocessing": "external process execution",
    "openai": "model client",
    "paramiko": "network client",
    "poplib": "network client",
    "pycurl": "network client",
    "pymongo": "network service client",
    "redis": "network service client",
    "requests": "network client",
    "smtplib": "network client",
    "socket": "network access",
    "socketserver": "resident server",
    "starlette": "resident server",
    "subprocess": "external process execution",
    "telnetlib": "network client",
    "urllib": "network client namespace",
    "urllib3": "network client",
    "uvicorn": "resident server",
    "websocket": "network client",
    "websockets": "network client/server",
    "wsgiref": "resident server",
    "xmlrpc.client": "network client",
    "zmq": "network messaging client/server",
}
BANNED_CODE_PATTERNS = {
    re.compile(r"\bFastMCP\s*\("): "MCP registration",
    re.compile(r"\.run\s*\(\s*transport\s*="): "MCP server entrypoint",
    re.compile(r"add_parser\s*\(\s*['\"]serve['\"]"): "server subcommand",
    re.compile(r"(?i)\b(?:curl|wget)\b"): "command-line network client",
    re.compile(r"\bfetch\s*\("): "network client call",
    re.compile(
        r"\bos\.(?:popen|system|exec[a-z_]*|spawn[a-z_]*|posix_spawnp?)\s*\("
    ): "external process execution",
}


def text_files(root: Path = SKILLS_ROOT) -> list[Path]:
    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file()
        and not path.is_symlink()
        and (
            path.name == "Dockerfile"
            or path.suffix.lower() in {
            ".bat", ".cjs", ".go", ".js", ".json", ".jsx", ".lock", ".md",
            ".mjs", ".pl", ".ps1", ".py", ".rb", ".rs", ".sh", ".toml",
            ".ts", ".tsx", ".yaml", ".yml",
            }
        )
    )


# Optional parts call these checks with their own skills directory.
def test_skill_packages_contain_no_runtime_endpoints_or_credentials(root: Path = SKILLS_ROOT) -> None:
    violations = []
    for path in text_files(root):
        text = path.read_text(encoding="utf-8")
        for token, description in BANNED_ANYWHERE.items():
            if token.casefold() in text.casefold():
                violations.append(f"{path.relative_to(root.parent)}: {description} ({token})")
    assert not violations, "\n".join(violations)


def test_skill_python_contains_no_network_or_server_implementation(root: Path = SKILLS_ROOT) -> None:
    violations = []
    for path in root.glob("**/*.py"):
        text = path.read_text(encoding="utf-8")
        tree = ast.parse(text, filename=str(path))
        imported = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.append(node.module)
        for name in imported:
            for banned, description in BANNED_IMPORTS.items():
                if name == banned or name.startswith(f"{banned}."):
                    violations.append(
                        f"{path.relative_to(root.parent)}: {description} import ({name})"
                    )
        for pattern, description in BANNED_CODE_PATTERNS.items():
            if pattern.search(text):
                violations.append(f"{path.relative_to(root.parent)}: {description}")
    assert not violations, "\n".join(violations)


def test_all_executable_script_sources_contain_no_network_commands(root: Path = SKILLS_ROOT) -> None:
    violations = []
    executable_suffixes = {
        ".bat", ".cjs", ".go", ".js", ".jsx", ".mjs", ".pl", ".ps1",
        ".py", ".rb", ".rs", ".sh", ".ts", ".tsx",
    }
    for path in root.rglob("*"):
        if not path.is_file() or (
            path.name != "Dockerfile" and path.suffix.lower() not in executable_suffixes
        ):
            continue
        text = path.read_text(encoding="utf-8")
        for pattern, description in BANNED_CODE_PATTERNS.items():
            if pattern.search(text):
                violations.append(f"{path.relative_to(root.parent)}: {description}")
    assert not violations, "\n".join(violations)


def test_external_process_pattern_covers_os_exec_and_spawn_families() -> None:
    process_patterns = [
        pattern
        for pattern, description in BANNED_CODE_PATTERNS.items()
        if description == "external process execution"
    ]
    for source in (
        "os.execve('/bin/tool', [], {})",
        "os.spawnvp(os.P_WAIT, 'tool', ['tool'])",
        "os.posix_spawn('/bin/tool', [], {})",
        "os.posix_spawnp('tool', [], {})",
    ):
        assert any(pattern.search(source) for pattern in process_patterns), source

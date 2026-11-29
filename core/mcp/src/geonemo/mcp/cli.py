# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""HTTP and scoped-stdio entry points for the unified MCP server."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from .scope import ToolScope
from .server import create_server


def http_main() -> None:
    parser = argparse.ArgumentParser(description="Serve the unified GeoNeMo MCP endpoint")
    parser.add_argument("--host", default=os.environ.get("GEONEMO_MCP_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("GEONEMO_MCP_PORT", "8200")))
    parser.add_argument("--path", default="/mcp")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    if not args.path.startswith("/") or "?" in args.path or "#" in args.path:
        parser.error("--path must be an absolute URL path")
    scope_file = os.environ.get("GEONEMO_MCP_SCOPE_FILE")
    scope = ToolScope.from_file(Path(scope_file)) if scope_file else None
    from mcp.server.auth.settings import AuthSettings

    from .auth import ServicesTokenVerifier

    os.environ["GEONEMO_MCP_HTTP"] = "1"
    auth = AuthSettings(
        issuer_url=os.environ.get("GEONEMO_PUBLIC_SERVICES_ENDPOINT", "http://localhost:8000"),
        resource_server_url=os.environ.get(
            "GEONEMO_PUBLIC_MCP_ENDPOINT", "http://localhost:8200/mcp"
        ),
        validate_token_resource=True,
        required_scopes=["services:read"],
    )
    create_server(scope=scope, auth=auth, token_verifier=ServicesTokenVerifier()).run(
        transport="streamable-http",
        host=args.host,
        port=args.port,
        streamable_http_path=args.path,
        stateless_http=True,
        json_response=True,
        max_request_body_size=1024 * 1024,
    )


def stdio_main() -> None:
    parser = argparse.ArgumentParser(description="Run the scoped GeoNeMo tools stdio bridge")
    parser.add_argument("--scope-file", type=Path)
    args = parser.parse_args()
    scope = ToolScope.from_file(args.scope_file) if args.scope_file else None
    create_server(scope=scope).run(transport="stdio")


if __name__ == "__main__":
    http_main()

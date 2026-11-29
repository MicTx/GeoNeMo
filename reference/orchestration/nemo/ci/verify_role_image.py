# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare role overlays to the tested runtime and exercise the real image launcher."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib.metadata as metadata
import json
import os
import socket
import subprocess
import time
from pathlib import Path


def runtime_identity() -> dict:
    import geonemo_agents

    package = Path(geonemo_agents.__file__).parent
    sources = {
        str(path.relative_to(package)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(package.rglob("*.py"))
    }
    sources["../sitecustomize.py"] = hashlib.sha256(
        (package.parent / "sitecustomize.py").read_bytes()
    ).hexdigest()
    return {
        "sources": sources,
        "dependencies": {
            d.metadata["Name"].lower().replace("_", "-"): d.version
            for d in metadata.distributions()
        },
    }


def verify_identity(expected: dict, actual: dict) -> None:
    if expected != actual:
        raise ValueError(
            "role installation changed the verified bridge or runtime dependencies"
        )


def check_hooks() -> None:
    import runpy

    from deepagents.backends.filesystem import FilesystemBackend
    from langchain_mcp_adapters import tools as mcp_tools
    from nemo_agents_plugin.fabric import server
    from nemo_fabric_adapters.deepagents import adapter
    from nemo_relay import llm, scope, tools

    assert runpy._geonemo_native_entrypoint
    assert FilesystemBackend._geonemo_confined_paths
    assert mcp_tools.convert_mcp_tool_to_langchain_tool._geonemo_tool_error_recovery
    assert server._geonemo_invocation_uuid
    assert server._StreamingChatCompletionIterator._geonemo_step_progress
    assert adapter._geonemo_direct_inference
    assert adapter._geonemo_mcp_credentials
    assert adapter._geonemo_mcp_sessions
    assert adapter.DeepAgentsRuntime.invoke._geonemo_trace_context
    for emitter in (scope._native_push_scope, llm._native_llm_call, tools._native_tool_call):
        assert emitter._geonemo_trace_context


def verify_role(root: Path) -> None:
    import httpx
    import yaml
    from geonemo_services_client import AgentScopeV1, AgentScopeV2, AgentScopeV3

    from geonemo_agents.config import Settings
    from geonemo_agents.mcp_server import build_bridge, create_mcp_server
    from geonemo_agents.native import COLLECTION_TOOLS, load_native_agent

    verify_identity(
        json.loads((root / "runtime-identity.json").read_text()), runtime_identity()
    )
    check_hooks()
    spec = load_native_agent(root / "canonical")
    original_path = Path(os.environ["AGENT_CONFIG_PATH"])
    payload = yaml.safe_load(original_path.read_text())
    assert payload["name"] == spec.name
    installed_skills = tuple(Path(p).name for p in payload["skills"]["paths"])
    assert installed_skills == spec.skills
    skills_root = (original_path.parent / payload["skills"]["paths"][0]).resolve().parent
    revision = (skills_root.parent / "REVISION").read_text().strip()
    model = (
        AgentScopeV3
        if "agent_task_get" in spec.allowed_tools
        else (AgentScopeV2 if "collection_work_get" in spec.allowed_tools else AgentScopeV1)
    )
    scope_args = {
        "services_url": "http://127.0.0.1:9",
        "project_id": "ci-role-check",
        "allowed_collections": (
            ("ci-collection",) if COLLECTION_TOOLS.intersection(spec.allowed_tools) else ()
        ),
        "allowed_tools": spec.allowed_tools,
        "skills": spec.skills,
        "skills_revision": revision,
        "skills_root": str(skills_root),
        "agent_name": spec.name,
        "agent_revision": "sha256:" + hashlib.sha256(original_path.read_bytes()).hexdigest(),
    }
    if model is not AgentScopeV1:
        scope_args.update(instance_id="ci-instance", capabilities=("gkb.write",))
    if model is AgentScopeV2:
        scope_args["workflow_id"] = "ci-workflow"
    scope_file = Path("/tmp/nemo/geonemo-scope.json")
    scope_file.parent.mkdir(parents=True, exist_ok=True)
    scope_file.write_bytes(model(**scope_args).to_json_bytes())
    bridge = build_bridge(Settings.from_scope_file(scope_file))
    tools = asyncio.run(create_mcp_server(bridge).list_tools())
    assert {tool.name for tool in tools} == set(spec.allowed_tools)

    # Use the actual image entrypoint, supplied by Docker inspect, with no host port mapping.
    launcher = json.loads((root / "launcher.json").read_text())
    assert "geonemo-runtime" in " ".join(launcher), "image bypasses the scope guard"
    with socket.socket() as port_socket:
        port_socket.bind(("127.0.0.1", 0))
        port = port_socket.getsockname()[1]
    env = {**os.environ, "PORT": str(port), "NVIDIA_API_KEY": "offline-role-fixture"}
    with Path("/tmp/ci-role-server.log").open("w+") as log:
        process = subprocess.Popen(launcher, env=env, stdout=log, stderr=log)
        try:
            with httpx.Client(trust_env=False, timeout=1) as client:
                deadline = time.monotonic() + 30
                while time.monotonic() < deadline:
                    if process.poll() is not None:
                        raise RuntimeError("role launcher exited before readiness")
                    try:
                        response = client.get(f"http://127.0.0.1:{port}/health")
                        if response.status_code == 200 and response.json() == {"status": "ok"}:
                            break
                    except httpx.TransportError:
                        pass
                    time.sleep(0.1)
                else:
                    raise RuntimeError("role launcher failed readiness within 30s")
        except Exception:
            log.flush()
            log.seek(0)
            print(log.read()[-8000:])
            raise
        finally:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
    print(
        f"Verified {spec.name}: exact runtime, hooks, skills, MCP assignment and real launcher"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", action="store_true")
    parser.add_argument("--root", type=Path, default=Path("/workspace/ci-role-inputs"))
    args = parser.parse_args()
    if args.snapshot:
        print(json.dumps(runtime_identity(), sort_keys=True))
    else:
        verify_role(args.root)


if __name__ == "__main__":
    main()

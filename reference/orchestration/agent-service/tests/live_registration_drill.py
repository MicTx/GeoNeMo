# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the three-pass disposable release-registration verification."""

from __future__ import annotations

import io
import json
import sys
import tarfile

import httpx
import yaml

API = "http://127.0.0.1:8132"
PLATFORM = "http://127.0.0.1:8182"
# Under the agent service's default image prefix, which admits no real image.
IMAGE = "registry.invalid/geonemo/agents/test@sha256:" + "a" * 64


def archive(name: str) -> bytes:
    config = {
        "config_format": "nemo-agents-spec-v1",
        "name": name,
        "description": "Disposable registration drill.",
        "default_harness": "deepagents",
        "harnesses": {"deepagents": {"kind": "deepagents", "settings": {"deepagents": {}}}},
        "models": {
            "default": {
                "provider": "nvidia",
                "model": "test-model",
                "api_key_env": "NVIDIA_API_KEY",
                "temperature": 0.0,
            }
        },
        "skills": {"paths": ["./workspace/skills/release-drill"]},
        "mcp": {
            "servers": {
                "geonemo": {
                    "transport": "stdio",
                    "url": "geonemo-tools",
                    "args": ["--scope-file", "/tmp/nemo/geonemo-scope.json"],
                    "allowed_tools": ["catalog_search", "catalog_extent"],
                    "exposure": "harness_native",
                }
            }
        },
        "tools": {
            "blocked": ["task", "execute", "ls", "write_file", "edit_file", "glob", "grep"]
        },
        "runtime": {"timeout_seconds": 300, "max_turns": 24},
        "environment": {"workspace": "./workspace", "artifacts": "./artifacts"},
        "telemetry": {
            "enabled": True,
            "provider": "relay",
            "opentelemetry": {
                "enabled": True,
                "endpoints": [{"type": "openinference", "transport": "grpc"}],
            },
        },
    }
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode="w:gz") as tar:
        for path, body in {
            "agent.yaml": yaml.safe_dump(config, sort_keys=False).encode(),
            "ETHOS.md": f"# {name}\n".encode(),
            "workspace/REVISION": ("b" * 40 + "\n").encode(),
            "workspace/skills/release-drill/SKILL.md": (
                b"---\nname: release-drill\ndescription: Disposable verification skill.\n---\n"
            ),
        }.items():
            member = tarfile.TarInfo(path)
            member.size = len(body)
            tar.addfile(member, io.BytesIO(body))
    return output.getvalue()


def request(method: str, path: str, **kwargs) -> httpx.Response:
    response = httpx.request(method, API + path, timeout=30, **kwargs)
    return response


def create(name: str) -> dict:
    response = request(
        "POST",
        "/v1/agent-imports",
        files={"agent_root": ("agent.tar.gz", archive(name), "application/gzip")},
        data={"image_ref": IMAGE},
    )
    if response.is_error:
        raise RuntimeError(f"agent import failed ({response.status_code}): {response.text}")
    response.raise_for_status()
    return response.json()


if sys.argv[1] == "create":
    imported = create("release-drill")
    committed = request("POST", f"/v1/agent-imports/{imported['id']}/commit")
    committed.raise_for_status()
    agents = request("GET", "/v1/agents").json()["items"]
    agent = next(row for row in agents if row["name"] == "release-drill")
    registration = request(
        "GET",
        f"/v1/agents/{agent['id']}/releases/"
        f"{committed.json()['id']}/platform-registration",
    )
    registration.raise_for_status()
    print(
        json.dumps(
            {
                "import": imported["id"],
                "release": committed.json()["id"],
                "agent": agent["id"],
                "registration": registration.json(),
            },
            sort_keys=True,
        )
    )
elif sys.argv[1] == "adopt":
    before = httpx.get(PLATFORM + "/__test__/state").json()
    imported = create("release-drill")
    committed = request("POST", f"/v1/agent-imports/{imported['id']}/commit")
    committed.raise_for_status()
    after = httpx.get(PLATFORM + "/__test__/state").json()
    new_mutations = after["mutations"][len(before["mutations"]) :]
    assert all(
        row[:2] == ["POST", "agent"] and row[2].startswith("geonemo-validate-")
        for row in new_mutations
    ), f"adoption unexpectedly mutated durable Platform resources: {new_mutations}"
    print(
        json.dumps(
            {
                "import": imported["id"],
                "release": committed.json()["id"],
                "platform_mutations": len(after["mutations"]),
                "validation_mutations": len(new_mutations),
            },
            sort_keys=True,
        )
    )
elif sys.argv[1] == "conflict":
    httpx.post(PLATFORM + "/__test__/clear").raise_for_status()
    imported = create("conflict-drill")
    httpx.post(PLATFORM + "/__test__/conflict").raise_for_status()
    before = httpx.get(PLATFORM + "/__test__/state").json()
    failed = request("POST", f"/v1/agent-imports/{imported['id']}/commit")
    assert failed.status_code == 503, failed.text
    current = request("GET", f"/v1/agent-imports/{imported['id']}").json()
    agents = request("GET", "/v1/agents").json()["items"]
    agent = next(row for row in agents if row["name"] == "conflict-drill")
    gated = request(
        "POST",
        f"/v1/agents/{agent['id']}/deployments",
        json={
            "release_id": current["committed_release_id"],
            "channel": "candidate",
            "project_id": "coast",
            "collections": [],
            "ttl_seconds": 3600,
        },
    )
    assert gated.status_code == 409, gated.text
    state = httpx.get(PLATFORM + "/__test__/state").json()
    assert not any(row[0] in {"DELETE", "PATCH"} for row in state["mutations"])
    assert all(state["agents"].get(name) == value for name, value in before["agents"].items())
    assert all(
        state["filesets"].get(name) == value for name, value in before["filesets"].items()
    )
    assert not any(name.startswith("conflict-drill-r") for name in state["agents"])
    print(
        json.dumps(
            {
                "release": current["committed_release_id"],
                "failure": failed.json(),
                "deploy_gate": gated.json(),
                "mutations": len(state["mutations"]),
            },
            sort_keys=True,
        )
    )

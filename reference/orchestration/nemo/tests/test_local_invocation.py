# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).parents[1]
MODULE_PATH = ROOT / "ci" / "invoke_local_agent.py"
SPEC = importlib.util.spec_from_file_location("invoke_local_agent", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
invoke_local_agent = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(invoke_local_agent)


def write_bundle(root: Path, name: str, env: dict[str, str] | None) -> Path:
    root.mkdir()
    server: dict[str, object] = {
        "transport": "stdio",
        "url": "geonemo-tools",
        "allowed_tools": ["gkb_search", "ship_analyze"],
    }
    if env is not None:
        server["env"] = env
    payload = {
        "name": name,
        "mcp": {"servers": {"geonemo": server}},
    }
    (root / "agent.yaml").write_text(yaml.safe_dump(payload), encoding="utf-8")
    (root / "REVISION").write_text("reviewed\n", encoding="utf-8")
    (root / "geonemo-scope.json").write_text(
        json.dumps(
            {
                "skills_root": "/tmp/nemo/workspace/skills",
                "allowed_tools": server["allowed_tools"],
            }
        ),
        encoding="utf-8",
    )
    return root


def test_ship_capable_bundle_keeps_credentials_out_of_files(tmp_path: Path) -> None:
    source = write_bundle(
        tmp_path / "source",
        "eo-vessel-observer",
        None,
    )
    output = tmp_path / "output"
    output.mkdir()

    config_path = invoke_local_agent.prepare_bundle(source, output, "developer-secret")

    rendered = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    original = yaml.safe_load((source / "agent.yaml").read_text(encoding="utf-8"))
    assert "env" not in rendered["mcp"]["servers"]["geonemo"]
    assert "allowed_tools" not in rendered["mcp"]["servers"]["geonemo"]
    assert not (output / ".nvidia-api-key").exists()
    assert "developer-secret" not in config_path.read_text(encoding="utf-8")
    assert "env" not in original["mcp"]["servers"]["geonemo"]
    assert rendered["mcp"]["servers"]["geonemo"]["args"] == [
        "--scope-file",
        str(output / "geonemo-scope.json"),
    ]
    scope = (output / "geonemo-scope.json").read_text(encoding="utf-8")
    assert str(output / "workspace" / "skills") in scope
    assert (output / "REVISION").read_text(encoding="utf-8") == "reviewed\n"
    assert config_path == output / "agent.yaml"
    assert (config_path.parent / "geonemo-scope.json").is_file()
    assert config_path.stat().st_mode & 0o777 == 0o600


def test_materialized_bundle_uses_scope_allowlist(tmp_path: Path) -> None:
    source = write_bundle(tmp_path / "source", "clay-demo", None)
    path = source / "agent.yaml"
    payload = yaml.safe_load(path.read_text())
    payload["mcp"]["servers"]["geonemo"].pop("allowed_tools")
    path.write_text(yaml.safe_dump(payload))
    config = invoke_local_agent.prepare_bundle(source, tmp_path / "output", "developer-secret")
    assert yaml.safe_load(config.read_text())["mcp"]["servers"]["geonemo"]["args"] == [
        "--scope-file",
        str(config.parent / "geonemo-scope.json"),
    ]


def test_local_invocation_rejects_allowlist_mismatch(tmp_path: Path) -> None:
    source = write_bundle(tmp_path / "source", "clay-demo", None)
    (source / "geonemo-scope.json").write_text('{"allowed_tools":["gkb_search"]}')
    with pytest.raises(ValueError, match="must match"):
        invoke_local_agent.prepare_bundle(source, tmp_path / "output", "developer-secret")


def test_direct_bundle_rejects_a_source_mcp_credential_environment(tmp_path: Path) -> None:
    source = write_bundle(
        tmp_path / "source",
        "sar-vessel-observer",
        {"NVIDIA_API_KEY": "unexpected-value"},
    )

    with pytest.raises(ValueError, match="must not contain credentials"):
        invoke_local_agent.prepare_bundle(source, tmp_path / "output", "developer-secret")


def test_direct_invocation_keeps_option_like_prompt_as_one_argument() -> None:
    command = invoke_local_agent.invocation_command(Path("/workspace/agent.yaml"), "--help")

    assert command[-1] == "--input=--help"


def test_local_wrapper_forwards_authenticated_services_without_secret_argv(
    tmp_path: Path,
) -> None:
    source = write_bundle(tmp_path / "source", "clay-demo", None)
    (source / "pyproject.toml").write_text('[project]\nname="clay-demo"\nversion="0.1.0"\n')
    commands = tmp_path / "bin"
    commands.mkdir()
    docker = commands / "docker"
    docker.write_text(
        "#!/usr/bin/env python3\n"
        "import json,os,sys\n"
        "args=sys.argv[1:]\n"
        "names=[args[i+1] for i,arg in enumerate(args[:-1]) if arg=='--env']\n"
        "env={name:os.environ.get(name) for name in names if '=' not in name}\n"
        "open(os.environ['WRAPPER_CAPTURE'],'w').write(json.dumps({'args':args,'env':env}))\n"
    )
    docker.chmod(0o755)
    capture = tmp_path / "capture.json"
    environment = dict(os.environ)
    environment.pop("GEONEMO_PROVIDER_API_KEY_FILE", None)
    environment.update(
        PATH=str(commands) + os.pathsep + environment["PATH"],
        GEONEMO_DEV_ENV_FILE=str(tmp_path / "no-defaults.env"),
        GEONEMO_PLATFORM_IMAGE="reviewed-toolchain",
        NVIDIA_API_KEY="model-fixture",
        GEONEMO_SERVICES_TOKEN="services-fixture",
        WRAPPER_CAPTURE=str(capture),
    )
    subprocess.run(
        [str(ROOT / "scripts/geonemo-dev"), "invoke-local", str(source), "Verify the bundle"],
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )
    result = json.loads(capture.read_text())
    assert result["env"]["GEONEMO_SERVICES_TOKEN"] == "services-fixture"
    assert result["env"]["NVIDIA_API_KEY"] == "model-fixture"
    assert all("fixture" not in arg for arg in result["args"])

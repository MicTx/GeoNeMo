# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import yaml

from ci.validate_agent_catalog import agent_definitions
from geonemo_agents.native import load_native_agent

ROOT = Path(__file__).parents[1]


def test_pipeline_gates_automatic_protected_publication() -> None:
    pipeline = yaml.safe_load((ROOT / ".gitlab-ci.yml").read_text())
    publish = pipeline["publish_agent_releases"]
    rule = publish["rules"][0]
    assert "$CI_COMMIT_BRANCH == $CI_DEFAULT_BRANCH" in rule["if"]
    assert '$CI_COMMIT_REF_PROTECTED == "true"' in rule["if"]
    assert rule["when"] == "on_success" and rule["allow_failure"] is False
    assert publish["rules"][-1] == {"when": "never"}
    assert publish["interruptible"] is False and publish["resource_group"]
    assert publish["environment"]["name"] == "production/agents"
    assert {need["job"] for need in publish["needs"]} >= {
        "python_contract",
        "package_agent_images",
    }
    assert {need["job"] for need in pipeline["package_agent_images"]["needs"]} >= {
        "python_contract",
        "build_agent_runtime",
        "build_toolchain_image",
    }
    assert pipeline["fetch_services_client_source"]["rules"] == [
        {
            "if": '$CI_PIPELINE_SOURCE == "merge_request_event" && $CI_MERGE_REQUEST_IID '
            "&& $CI_COMMIT_TAG == null"
        },
        {
            "if": "$CI_COMMIT_BRANCH == $CI_DEFAULT_BRANCH "
            '&& $CI_COMMIT_REF_PROTECTED == "true" && $CI_COMMIT_TAG == null'
        },
    ]
    assert pipeline["download_services_client"]["needs"][0]["optional"] is True


def test_skills_fetch_uses_exact_monorepo_revision_and_component_only() -> None:
    pipeline = yaml.safe_load((ROOT / ".gitlab-ci.yml").read_text())
    assert pipeline["variables"]["GEONEMO_SKILLS_REPOSITORY"] == (
        "$CI_SERVER_URL/$CI_PROJECT_PATH.git"
    )
    job = pipeline["fetch_skills_source"]
    commands = "\n".join(job["script"])
    assert '/geonemo/geonemo.git"' in commands
    assert 'rev-parse HEAD)" = "$GEONEMO_SKILLS_COMMIT"' in commands
    assert "cp -R .build/skills-checkout/skills/. .build/skills-source/" in commands
    assert '"$GEONEMO_SKILLS_COMMIT" > .build/skills-source/REVISION' in commands
    assert job["artifacts"]["paths"] == [".build/skills-source/"]


def test_cli_exposes_producer_and_services_invocation_commands() -> None:
    from geonemo_agents.cli import _parser

    help_text = _parser().format_help()
    for command in ("new", "validate", "export", "package", "publish", "release", "invoke"):
        assert command in help_text


def test_checked_in_examples_are_endpoint_free_native_definitions() -> None:
    definitions = {
        definition.name: definition
        for definition in (
            load_native_agent(path.parent)
            for path in (directory / "agent.yaml" for directory in agent_definitions())
        )
    }

    assert definitions
    for definition in definitions.values():
        payload = yaml.safe_load((definition.root / "agent.yaml").read_text(encoding="utf-8"))
        assert definition.skills
        assert definition.allowed_tools
        assert all(
            path.startswith("./workspace/skills/geonemo-")
            for path in payload["skills"]["paths"]
        )
        server = payload["mcp"]["servers"]["geonemo"]
        assert server["args"] == ["--scope-file", "/tmp/nemo/geonemo-scope.json"]
        assert server["allowed_tools"] == list(definition.allowed_tools)
        assert "env" not in server
        assert "base_url" not in payload["models"]["default"]
        endpoints = payload["telemetry"]["opentelemetry"]["endpoints"]
        assert endpoints and all("endpoint" not in endpoint for endpoint in endpoints)
        assert "metadata" not in payload["environment"]


def test_developer_environment_file_is_defaults_not_an_override() -> None:
    wrapper = (ROOT / "scripts" / "geonemo-dev").read_text(encoding="utf-8")
    assert 'eval "already_set=\\${$key+x}"' in wrapper
    assert '. "$ENV_FILE"' not in wrapper


def test_invoke_remote_imports_from_an_uninstalled_checkout(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    python = bin_dir / "python3"
    python.write_text(
        "#!/bin/sh\nprintf 'PYTHONPATH=%s\\n' \"$PYTHONPATH\"\nprintf 'ARGS=%s\\n' \"$*\"\n",
        encoding="utf-8",
    )
    python.chmod(0o755)
    environment = os.environ.copy()
    environment.update(
        {
            "PATH": f"{bin_dir}:/usr/bin:/bin",
            "PYTHONPATH": "",
            "GEONEMO_DEV_ENV_FILE": str(tmp_path / "missing.env"),
            "GEONEMO_SERVICES_URL": "http://127.0.0.1:8101",
            "GEONEMO_GKB_PROJECT_ID": "console-preview",
        }
    )

    result = subprocess.run(
        [
            str(ROOT / "scripts" / "geonemo-dev"),
            "invoke-remote",
            "eo-vessel-observer",
            "inspect",
        ],
        check=True,
        capture_output=True,
        text=True,
        env=environment,
    )

    assert f"PYTHONPATH={ROOT / 'src'}" in result.stdout
    assert str(ROOT / "ci" / "invoke_remote_agent.py") in result.stdout

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import subprocess
import tomllib
from pathlib import Path

import httpx
import pytest
import yaml

from geonemo_agents import cli
from geonemo_agents.native import NativeAgentError, load_native_agent
from geonemo_agents.packaging import (
    PackageResult,
    bind_bundled_pyproject,
    package_agent,
    prepare_package_context,
    resolve_image_digest,
)

ROOT = Path(__file__).parents[1]


def _project(tmp_path: Path) -> tuple[Path, Path]:
    project = tmp_path / "producer"
    agent = project / "agents" / "portable-spec"
    agent.mkdir(parents=True)
    (agent / "agent.yaml").write_bytes(
        (ROOT.parent / "templates/agents/report-generator-spec/agent.yaml").read_bytes()
    )
    definition = load_native_agent(agent)
    skills = agent / "workspace" / "skills"
    skills.mkdir(parents=True)
    (agent / "workspace" / "REVISION").write_text(f"{'a' * 40}\n", encoding="utf-8")
    for name in definition.skills:
        skill = skills / name
        skill.mkdir()
        (skill / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: test\n---\n", encoding="utf-8"
        )
    pyproject = project / "pyproject.toml"
    pyproject.write_text(
        "[project]\nname='portable-runtime'\nversion='1.0.0'\ndependencies=[]\n"
        "[build-system]\nrequires=['hatchling']\nbuild-backend='hatchling.build'\n",
        encoding="utf-8",
    )
    (project / ".env.development").write_text("TOKEN=secret\n", encoding="utf-8")
    (project / "runtime.py").write_text("VALUE = 1\n", encoding="utf-8")
    return agent, pyproject


def test_portable_context_preserves_canonical_agent_and_omits_env_files(
    tmp_path: Path,
) -> None:
    agent, pyproject = _project(tmp_path)
    canonical = (agent / "agent.yaml").read_bytes()

    config, staged_project = prepare_package_context(agent, pyproject, tmp_path / "staged")

    assert (agent / "agent.yaml").read_bytes() == canonical
    assert staged_project.is_file()
    assert (staged_project.parent / "runtime.py").is_file()
    assert not (staged_project.parent / ".env.development").exists()
    projected = yaml.safe_load(config.read_text(encoding="utf-8"))
    assert projected["models"]["default"]["base_url"] == "http://127.0.0.1:9/v1"
    assert "allowed_tools" not in projected["mcp"]["servers"]["geonemo"]


def test_package_invokes_locked_publish_semantics_and_resolves_exact_repo(
    tmp_path: Path, monkeypatch
) -> None:
    agent, pyproject = _project(tmp_path)
    calls: list[list[str]] = []
    digest = "b" * 64

    def fake_run(command: list[str], **kwargs):
        calls.append(command)
        if command[:3] == ["docker", "image", "inspect"]:
            return subprocess.CompletedProcess(
                command,
                0,
                stdout=(
                    f"other.example/report-generator@sha256:{'a' * 64}\n"
                    f"registry.example/team/report-generator@sha256:{digest}\n"
                ),
                stderr="",
            )
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.delenv("GEONEMO_PLATFORM_IMAGE", raising=False)
    monkeypatch.setattr(subprocess, "run", fake_run)
    result = package_agent(
        agent,
        pyproject,
        registry="registry.example/team",
        revision="revision-1",
        output_root=tmp_path / "contexts",
    )

    package = calls[0]
    tag = "registry.example/team/report-generator:revision-1"
    assert package[:3] == ["nemo", "agents", "package"]
    assert package[package.index("--tag") + 1] == tag
    assert package[package.index("--registry") + 1] == "registry.example/team"
    assert package[package.index("--push-tag") + 1] == tag
    assert "--publish" in package
    assert result.image_ref == f"registry.example/team/report-generator@sha256:{digest}"


def test_bundled_project_binds_only_the_services_wheel() -> None:
    source = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    wheel = "geonemo_services_client-0.3.0-py3-none-any.whl"

    rendered = bind_bundled_pyproject(source, services_wheel=wheel)

    dependencies = tomllib.loads(rendered)["project"]["dependencies"]
    assert f"geonemo-services-client @ file:///workspace/vendor/{wheel}" in dependencies
    assert "geonemo-services-client==0.3.0" not in dependencies
    assert not [item for item in dependencies if item.startswith("nvidia-nat")]
    assert (
        rendered.replace(
            f'"geonemo-services-client @ file:///workspace/vendor/{wheel}"',
            '"geonemo-services-client==0.3.0"',
        )
        == source
    )
    with pytest.raises(NativeAgentError, match="exactly one Services client"):
        bind_bundled_pyproject(rendered, services_wheel=wheel)


def test_agent_project_carries_no_nemo_agent_toolkit_pins() -> None:
    lock = tomllib.loads((ROOT / "nvidia-platform.lock.toml").read_text(encoding="utf-8"))
    project = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert not [key for key in lock if key.startswith("nat")]
    assert "nvidia-nat" not in project
    assert "__GEONEMO_PLATFORM_RUNTIME_CONSTRAINTS__" not in project


def test_package_with_services_wheel_binds_it_and_passes_no_nat_option(
    tmp_path: Path, monkeypatch
) -> None:
    agent, pyproject = _project(tmp_path)
    pyproject.write_text(
        "[project]\nname='portable-runtime'\nversion='1.0.0'\n"
        'dependencies=["geonemo-services-client==0.3.0"]\n',
        encoding="utf-8",
    )
    wheel = tmp_path / "geonemo_services_client-0.3.0-py3-none-any.whl"
    wheel.write_bytes(b"wheel")
    calls: list[list[str]] = []

    def fake_run(command: list[str], **kwargs):
        calls.append(command)
        stdout = ""
        if command[:3] == ["docker", "image", "inspect"]:
            stdout = f"registry.example/team/report-generator@sha256:{'c' * 64}\n"
        return subprocess.CompletedProcess(command, 0, stdout=stdout, stderr="")

    monkeypatch.delenv("GEONEMO_PLATFORM_IMAGE", raising=False)
    monkeypatch.setattr(subprocess, "run", fake_run)
    result = package_agent(
        agent,
        pyproject,
        registry="registry.example/team",
        revision="revision-1",
        output_root=tmp_path / "contexts",
        services_client_wheel=wheel,
    )

    staged = result.context_root / "pyproject.toml"
    dependencies = tomllib.loads(staged.read_text(encoding="utf-8"))["project"]["dependencies"]
    assert dependencies == [f"geonemo-services-client @ file:///workspace/vendor/{wheel.name}"]
    assert (result.context_root / "vendor" / wheel.name).read_bytes() == b"wheel"
    assert not [argument for argument in calls[0] if argument.startswith("--nat")]


def test_package_cli_has_no_nat_version_option(capsys) -> None:
    with pytest.raises(SystemExit):
        cli.main(["package", "--help"])
    assert "--nat-version" not in capsys.readouterr().out


def test_containerized_package_mounts_developer_registry_auth(
    tmp_path: Path, monkeypatch
) -> None:
    agent, pyproject = _project(tmp_path)
    auth = tmp_path / "docker-auth"
    auth.mkdir()
    (auth / "config.json").write_text('{"auths": {}}\n', encoding="utf-8")
    docker_binary = tmp_path / "docker"
    docker_binary.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    docker_binary.chmod(0o755)
    docker_socket = tmp_path / "docker.sock"
    docker_socket.touch()
    calls: list[list[str]] = []
    runtime_image = "registry.example/runtime@sha256:" + "e" * 64
    monkeypatch.setenv("GEONEMO_AGENT_RUNTIME_IMAGE", runtime_image)

    def fake_run(command: list[str], **kwargs):
        calls.append(command)
        if command[:3] == [str(docker_binary), "image", "inspect"]:
            return subprocess.CompletedProcess(
                command,
                0,
                stdout=f"registry.example/team/report-generator@sha256:{'c' * 64}\n",
                stderr="",
            )
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = package_agent(
        agent,
        pyproject,
        registry="registry.example/team",
        revision="revision-2",
        platform_image="registry.example/platform@sha256:" + "d" * 64,
        docker_config=auth,
        docker_bin=docker_binary,
        docker_socket=docker_socket,
    )

    package = calls[0]
    assert f"GEONEMO_AGENT_RUNTIME_IMAGE={runtime_image}" in package
    assert "DOCKER_CONFIG=/tmp/geonemo-docker-config" in package
    auth_mount = package[package.index("DOCKER_CONFIG=/tmp/geonemo-docker-config") + 2]
    source = Path(auth_mount.removesuffix(":/tmp/geonemo-docker-config/config.json:ro"))
    assert source.parent.parent == result.context_root.parent
    assert source.parent != result.context_root
    assert source.parent.name.startswith(".docker-auth-")
    assert source.name == "config.json"
    assert not source.parent.exists()


def test_digest_resolution_skips_a_different_repository(monkeypatch) -> None:
    wanted = "registry.example/team/agent"
    digest = "c" * 64

    def fake_run(command: list[str], **kwargs):
        return subprocess.CompletedProcess(
            command,
            0,
            stdout=(
                f"registry.example/old/agent@sha256:{'d' * 64}\n{wanted}@sha256:{digest}\n"
            ),
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert resolve_image_digest(f"{wanted}:revision") == f"{wanted}@sha256:{digest}"


def test_services_import_error_preserves_admission_detail(tmp_path: Path, monkeypatch) -> None:
    archive = tmp_path / "agent.tar.gz"
    archive.write_bytes(b"archive")

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/agent-imports"
        return httpx.Response(
            422,
            json={"detail": "ci_provenance must be valid JSON"},
            request=request,
        )

    real_client = httpx.Client
    monkeypatch.setattr(
        cli.httpx,
        "Client",
        lambda **kwargs: real_client(
            transport=httpx.MockTransport(handler),
            **kwargs,
        ),
    )

    with pytest.raises(
        cli.NativeAgentError,
        match=(
            "GeoNemo Services agent import failed with HTTP 422: "
            "ci_provenance must be valid JSON"
        ),
    ):
        cli.import_and_commit_archive(
            archive,
            f"registry.example/team/agent@sha256:{'a' * 64}",
            services_url="http://services.example",
            ci_provenance="not-json",
        )


def test_release_retains_archive_and_reports_deployment(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    agent, pyproject = _project(tmp_path)
    archive = tmp_path / "kept" / "release.tar.gz"
    packaged = PackageResult(
        agent_name="report-generator",
        revision="revision-1",
        image_tag="registry.example/team/report-generator:revision-1",
        image_ref=f"registry.example/team/report-generator@sha256:{'e' * 64}",
        context_root=tmp_path / "context",
    )

    monkeypatch.setattr(cli, "_run_package", lambda _args: packaged)

    def fake_export(_agent, output, **_kwargs):
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(b"archive")
        return output

    monkeypatch.setattr(cli, "export_native_agent", fake_export)
    monkeypatch.setattr(
        cli,
        "import_and_commit_archive",
        lambda *args, **kwargs: {"id": "release-id", "agent_id": "agent-id"},
    )
    monkeypatch.setattr(
        cli,
        "deploy_candidate",
        lambda *args, **kwargs: {"id": "deployment-id", "status": "ready"},
    )

    result = cli.main(
        [
            "release",
            str(agent),
            "--pyproject",
            str(pyproject),
            "--registry",
            "registry.example/team",
            "--services-url",
            "http://services.example",
            "--archive-output",
            str(archive),
            "--connection-id",
            "connection-id",
            "--model-id",
            "Exact/Model",
            "--deploy",
            "--wait",
            "--project-id",
            "project",
            "--collections",
            '["collection"]',
        ]
    )

    assert result == 0
    output = json.loads(capsys.readouterr().out)
    assert archive.read_bytes() == b"archive"
    assert output["archive"] == str(archive)
    assert output["image_ref"] == packaged.image_ref
    assert output["deployment"]["status"] == "ready"

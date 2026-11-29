# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Portable NeMo packaging orchestration for native GeoNemo agent repositories."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .native import NativeAgentError, export_native_agent, load_native_agent

PACKAGE_MODEL_ENDPOINT = "http://127.0.0.1:9/v1"
PACKAGE_OTLP_ENDPOINT = "http://127.0.0.1:9"
REVISION = re.compile(r"[A-Za-z0-9_.-]{1,128}")
IMAGE_DIGEST = re.compile(r"[^\s@]+@sha256:[0-9a-f]{64}")
_IGNORED_PROJECT_NAMES = {
    ".build",
    ".git",
    ".hg",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".svn",
    ".tox",
    ".venv",
    "__pycache__",
    "node_modules",
}


@dataclass(frozen=True, slots=True)
class PackageResult:
    """Immutable result of a pushed NeMo agent image."""

    agent_name: str
    revision: str
    image_tag: str
    image_ref: str
    context_root: Path


def bind_bundled_pyproject(
    source: str,
    *,
    services_wheel: str,
) -> str:
    """Bind the offline Services client wheel into a bundled project."""

    services_requirement = '"geonemo-services-client==0.3.0"'
    if source.count(services_requirement) != 1:
        raise NativeAgentError("project must contain exactly one Services client requirement")
    return source.replace(
        services_requirement,
        f'"geonemo-services-client @ file:///workspace/vendor/{services_wheel}"',
    )


def render_package_projection(config_path: Path) -> None:
    """Apply only the deterministic compatibility projection required by Platform 0.5."""

    import yaml

    definition = load_native_agent(config_path.parent, require_packaged_skills=True)
    value = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise NativeAgentError("agent.yaml must contain an object")
    model = value.get("models", {}).get("default")
    if not isinstance(model, dict):
        raise NativeAgentError("agent.yaml must contain models.default")
    model["base_url"] = PACKAGE_MODEL_ENDPOINT
    server = value.get("mcp", {}).get("servers", {}).get("geonemo")
    if not isinstance(server, dict) or server.get("allowed_tools") != list(
        definition.allowed_tools
    ):
        raise NativeAgentError("canonical native MCP assignment changed during packaging")
    # Fabric 0.3.0b1 validates this native field but its DeepAgents descriptor
    # neither declares nor enforces it. Services validates the canonical archive,
    # then the scoped MCP host exposes exactly that canonical assignment.
    del server["allowed_tools"]
    endpoints = value.get("telemetry", {}).get("opentelemetry", {}).get("endpoints")
    if not isinstance(endpoints, list) or not endpoints:
        raise NativeAgentError("agent.yaml must declare an OpenTelemetry endpoint shape")
    matched = False
    for endpoint in endpoints:
        if isinstance(endpoint, dict) and endpoint.get("type") == "openinference":
            endpoint["endpoint"] = PACKAGE_OTLP_ENDPOINT
            matched = True
    if not matched:
        raise NativeAgentError("agent.yaml must declare an OpenInference endpoint")
    config_path.write_text(yaml.safe_dump(value, sort_keys=False, width=96), encoding="utf-8")


def _ignore_project(_directory: str, names: list[str]) -> set[str]:
    return {
        name
        for name in names
        if name in _IGNORED_PROJECT_NAMES
        or name == ".env"
        or name.startswith(".env.")
        or name.endswith((".key", ".pem"))
        or name.endswith((".pyc", ".pyo"))
        or name == "Dockerfile.generated"
    }


def _reject_project_symlinks(project_root: Path) -> None:
    for path in project_root.rglob("*"):
        try:
            relative = path.relative_to(project_root)
        except ValueError:
            continue
        if any(part in _IGNORED_PROJECT_NAMES for part in relative.parts):
            continue
        if path.is_symlink():
            raise NativeAgentError(f"package project refuses symlink: {relative}")


def prepare_package_context(
    agent_root: Path | str,
    pyproject: Path | str,
    destination: Path | str,
    *,
    skills_root: Path | str | None = None,
    services_client_wheel: Path | str | None = None,
) -> tuple[Path, Path]:
    """Create an isolated project context plus an ephemeral Platform 0.5 projection."""

    source_agent = Path(agent_root).resolve()
    definition = load_native_agent(source_agent)
    source_pyproject = Path(pyproject).resolve()
    if not source_pyproject.is_file() or source_pyproject.is_symlink():
        raise NativeAgentError("--pyproject must be a regular non-symlink file")
    project_root = source_pyproject.parent
    output = Path(destination).resolve()
    if output in {Path("/"), source_agent, project_root}:
        raise NativeAgentError("package output must be a dedicated staging directory")
    try:
        output.relative_to(source_agent)
    except ValueError:
        pass
    else:
        raise NativeAgentError("package output must not be inside the agent directory")
    _reject_project_symlinks(project_root)
    if output.exists():
        shutil.rmtree(output)
    shutil.copytree(project_root, output, ignore=_ignore_project, symlinks=False)

    packaged_agent = output / "geonemo-package" / definition.name
    packaged_agent.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="geonemo-agent-context-") as temporary:
        archive = Path(temporary) / "agent.tar.gz"
        export_native_agent(
            source_agent,
            archive,
            skills_root=Path(skills_root) if skills_root is not None else None,
        )
        with tarfile.open(archive, "r:gz") as bundle:
            bundle.extractall(packaged_agent, filter="data")
    render_package_projection(packaged_agent / "agent.yaml")

    staged_pyproject = output / source_pyproject.name
    if services_client_wheel is not None:
        wheel = Path(services_client_wheel).resolve()
        if not wheel.is_file() or wheel.is_symlink():
            raise NativeAgentError("--services-client-wheel must be a regular file")
        vendor = output / "vendor"
        vendor.mkdir(exist_ok=True)
        shutil.copy2(wheel, vendor / wheel.name)
        staged_pyproject.write_text(
            bind_bundled_pyproject(
                staged_pyproject.read_text(encoding="utf-8"),
                services_wheel=wheel.name,
            ),
            encoding="utf-8",
        )
    return packaged_agent / "agent.yaml", staged_pyproject


def resolve_revision(value: str | None, project_root: Path) -> str:
    """Validate an explicit revision or derive the current project Git SHA."""

    revision = value or os.getenv("GEONEMO_AGENT_REVISION")
    if not revision:
        try:
            process = subprocess.run(
                ["git", "-C", str(project_root), "rev-parse", "HEAD"],
                check=True,
                capture_output=True,
                text=True,
            )
        except (OSError, subprocess.CalledProcessError) as error:
            raise NativeAgentError(
                "--revision is required when the project is not a Git checkout"
            ) from error
        revision = process.stdout.strip()
    if REVISION.fullmatch(revision) is None:
        raise NativeAgentError("revision is not a valid image tag component")
    return revision


def image_tag(registry: str, agent_name: str, revision: str) -> str:
    """Build the canonical fully-qualified mutable image tag."""

    clean_registry = registry.rstrip("/")
    if (
        not clean_registry
        or any(character.isspace() for character in clean_registry)
        or "@" in clean_registry
    ):
        raise NativeAgentError("--registry is not a valid registry path")
    return f"{clean_registry}/{agent_name}:{revision}"


def _docker_command(
    *,
    docker_bin: Path,
    platform_image: str,
    context_root: Path,
    agent_config: Path,
    pyproject: Path,
    package_args: list[str],
    platform_wheel: Path | None,
    docker_socket: Path,
    docker_libexec: Path | None,
    docker_config: Path | None,
) -> list[str]:
    config_relative = agent_config.relative_to(context_root)
    project_relative = pyproject.relative_to(context_root)
    command = [
        str(docker_bin),
        "run",
        "--rm",
        "--user",
        "0:0",
        "--entrypoint",
        "",
        "--env",
        "HOME=/tmp",
        "--volume",
        f"{docker_socket}:/var/run/docker.sock",
        "--volume",
        f"{context_root}:/workspace/context",
        "--volume",
        f"{docker_bin}:/usr/local/bin/docker:ro",
    ]
    if runtime_image := os.environ.get("GEONEMO_AGENT_RUNTIME_IMAGE"):
        command.extend(["--env", f"GEONEMO_AGENT_RUNTIME_IMAGE={runtime_image}"])
    if docker_libexec is not None:
        command.extend(["--volume", f"{docker_libexec}:/usr/local/libexec/docker:ro"])
    if docker_config is not None:
        command.extend(
            [
                "--env",
                "DOCKER_CONFIG=/tmp/geonemo-docker-config",
                "--volume",
                f"{docker_config / 'config.json'}:/tmp/geonemo-docker-config/config.json:ro",
            ]
        )
    if platform_wheel is not None:
        command.extend(
            [
                "--env",
                "NEMO_AGENTS_WHEEL=/workspace/nemo-platform.whl",
                "--volume",
                f"{platform_wheel}:/workspace/nemo-platform.whl:ro",
            ]
        )
    command.extend(
        [
            "--workdir",
            "/workspace/context",
            platform_image,
            "nemo",
            "agents",
            "package",
            "--agent",
            f"/workspace/context/{config_relative.as_posix()}",
            "--pyproject",
            f"/workspace/context/{project_relative.as_posix()}",
            *package_args,
        ]
    )
    return command


def resolve_image_digest(image: str, *, docker_bin: Path | str = "docker") -> str:
    """Resolve the exact repository digest, never another tag's first RepoDigest."""

    repository = image.rsplit(":", 1)[0]
    try:
        process = subprocess.run(
            [
                str(docker_bin),
                "image",
                "inspect",
                "--format",
                "{{range .RepoDigests}}{{println .}}{{end}}",
                image,
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raise NativeAgentError(f"could not inspect published image {image}") from error
    prefix = f"{repository}@sha256:"
    for candidate in process.stdout.split():
        if candidate.startswith(prefix) and IMAGE_DIGEST.fullmatch(candidate):
            return candidate
    raise NativeAgentError(
        "published image did not resolve to its immutable repository@sha256 reference"
    )


def package_agent(
    agent_root: Path | str,
    pyproject: Path | str,
    *,
    registry: str,
    revision: str | None = None,
    output_root: Path | str | None = None,
    skills_root: Path | str | None = None,
    services_client_wheel: Path | str | None = None,
    platform_image: str | None = None,
    platform: str | None = None,
    platform_wheel: Path | str | None = None,
    docker_bin: Path | str = "docker",
    docker_socket: Path | str = "/var/run/docker.sock",
    docker_libexec: Path | str | None = None,
    docker_config: Path | str | None = None,
) -> PackageResult:
    """Build, publish, and resolve one native agent image with the locked CLI semantics."""

    source_pyproject = Path(pyproject).resolve()
    definition = load_native_agent(agent_root)
    resolved_revision = resolve_revision(revision, source_pyproject.parent)
    tag = image_tag(registry, definition.name, resolved_revision)
    context = (
        Path(output_root).resolve() / definition.name
        if output_root is not None
        else source_pyproject.parent / ".build" / "package" / definition.name
    )
    agent_config, staged_project = prepare_package_context(
        agent_root,
        source_pyproject,
        context,
        skills_root=skills_root,
        services_client_wheel=services_client_wheel,
    )
    package_args = [
        "--tag",
        tag,
        "--publish",
        "--registry",
        registry.rstrip("/"),
        # Locked Platform 0.5 otherwise prefixes registry to the already fully
        # qualified --tag and pushes registry/registry/agent:revision.
        "--push-tag",
        tag,
    ]
    if platform:
        package_args.extend(["--platform", platform])
    docker_path = Path(docker_bin)
    selected_platform_image = platform_image or os.getenv("GEONEMO_PLATFORM_IMAGE")
    if selected_platform_image:
        if not docker_path.is_absolute():
            resolved_docker = shutil.which(str(docker_path))
            if not resolved_docker:
                raise NativeAgentError("docker is required with --platform-image")
            docker_path = Path(resolved_docker)
        wheel_path = Path(platform_wheel).resolve() if platform_wheel else None
        if wheel_path is not None and (not wheel_path.is_file() or wheel_path.is_symlink()):
            raise NativeAgentError("--platform-wheel must be a regular non-symlink file")
        socket_path = Path(docker_socket).resolve()
        if not socket_path.exists():
            raise NativeAgentError("--docker-socket does not exist")
        libexec_path = Path(docker_libexec).resolve() if docker_libexec else None
        configured_auth = docker_config or os.getenv("DOCKER_CONFIG")
        if configured_auth:
            docker_config_path = Path(configured_auth).expanduser().resolve()
            config_file = docker_config_path / "config.json"
            if not config_file.is_file() or config_file.is_symlink():
                raise NativeAgentError("--docker-config must contain a regular config.json")
        else:
            default_config = Path.home() / ".docker"
            docker_config_path = (
                default_config.resolve()
                if (default_config / "config.json").is_file()
                and not (default_config / "config.json").is_symlink()
                else None
            )
        staged_docker_config: Path | None = None
        if docker_config_path is not None:
            staged_docker_config = Path(
                tempfile.mkdtemp(prefix=".docker-auth-", dir=context.parent)
            )
            shutil.copy2(
                docker_config_path / "config.json",
                staged_docker_config / "config.json",
            )
            (staged_docker_config / "config.json").chmod(0o600)
        command = _docker_command(
            docker_bin=docker_path,
            platform_image=selected_platform_image,
            context_root=context,
            agent_config=agent_config,
            pyproject=staged_project,
            package_args=package_args,
            platform_wheel=wheel_path,
            docker_socket=socket_path,
            docker_libexec=libexec_path,
            docker_config=staged_docker_config,
        )
    else:
        command = [
            "nemo",
            "agents",
            "package",
            "--agent",
            str(agent_config),
            "--pyproject",
            str(staged_project),
            *package_args,
        ]
    try:
        try:
            subprocess.run(command, check=True)
        except (OSError, subprocess.CalledProcessError) as error:
            raise NativeAgentError("nemo agents package failed") from error
    finally:
        if selected_platform_image and staged_docker_config is not None:
            shutil.rmtree(staged_docker_config)
    immutable = resolve_image_digest(tag, docker_bin=docker_path)
    return PackageResult(
        agent_name=definition.name,
        revision=resolved_revision,
        image_tag=tag,
        image_ref=immutable,
        context_root=context,
    )


def parse_collections(raw: str, *, name="collections", maximum=64) -> list[str]:
    """Parse a bounded deployment source allowlist."""

    try:
        value = json.loads(raw)
    except json.JSONDecodeError as error:
        raise NativeAgentError(f"--{name} is invalid JSON: {error}") from error
    if (
        not isinstance(value, list)
        or len(value) > maximum
        or any(not isinstance(item, str) or not item or len(item) > 256 for item in value)
        or len(set(value)) != len(value)
    ):
        raise NativeAgentError(
            f"--{name} must be a unique array of at most {maximum} non-empty names"
        )
    return value

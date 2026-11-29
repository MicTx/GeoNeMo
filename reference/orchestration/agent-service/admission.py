# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Safe admission of a native NeMo agent-root tarball.

The archive is only a transport envelope.  The admitted source remains the
native directory rooted at ``agent.yaml``; this module deliberately does not
invent a second GeoNeMo agent manifest.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import math
import re
import tarfile
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any, Protocol
from urllib.parse import urlsplit

import yaml

from .tool_requirements import AGENT_SERVICE, ToolRequirements

MAX_AGENT_FILES = 475
MAX_AGENT_TREE_BYTES = 2 * 1024 * 1024
MAX_AGENT_PATH_BYTES = 240
# The enclosing API permits 8 MiB bodies. Keep the file part well below that
# so multipart headers and bounded provenance fields can never exhaust it.
MAX_ARCHIVE_BYTES = 2 * 1024 * 1024

_NAME = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?$")
_REVISION = re.compile(r"^[0-9a-f]{40}$")
_IMAGE = re.compile(
    r"^(?P<repository>"
    r"[a-z0-9]+(?:[._-][a-z0-9]+)*(?::[0-9]+)?"
    r"(?:/[a-z0-9]+(?:[._-][a-z0-9]+)*)+"
    r")@sha256:(?P<digest>[0-9a-f]{64})$"
)
_CONFIG_KEYS = {
    "config_format",
    "name",
    "description",
    "default_harness",
    "harnesses",
    "models",
    "prompts",
    "instructions",
    "skills",
    "mcp",
    "tools",
    "runtime",
    "environment",
    "telemetry",
}
_REQUIRED_BLOCKED_TOOLS = {
    "task",
    "execute",
    "ls",
    "write_file",
    "edit_file",
    "glob",
    "grep",
}
_NESTED_ARCHIVE_SUFFIXES = (
    ".tar",
    ".tar.gz",
    ".tar.bz2",
    ".tar.xz",
    ".tgz",
    ".tbz",
    ".tbz2",
    ".txz",
    ".zip",
    ".gz",
    ".bz2",
    ".xz",
    ".7z",
    ".rar",
)


class AgentAdmissionError(ValueError):
    """Raised when an uploaded definition cannot enter the hosting plane."""


class AgentValidatorUnavailable(RuntimeError):
    """Raised when the locked NeMo validator cannot prove compatibility."""


class AgentDefinitionValidator(Protocol):
    def validate_definition(self, config: dict[str, Any]) -> dict[str, Any]: ...


@dataclass(frozen=True)
class AdmittedAgentRoot:
    agent_name: str
    description: str
    definition_digest: str
    image_ref: str
    image_digest: str
    config: dict[str, Any]
    skills_revision: str
    skill_paths: tuple[str, ...]
    allowed_tools: tuple[str, ...]
    files: tuple[str, ...]
    archive: bytes


def _safe_member_name(name: str) -> PurePosixPath:
    if not name or "\x00" in name or "\\" in name:
        raise AgentAdmissionError("archive contains an invalid path")
    path = PurePosixPath(name)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise AgentAdmissionError("archive paths must be normalized and relative")
    if len(path.as_posix().encode("utf-8")) > MAX_AGENT_PATH_BYTES:
        raise AgentAdmissionError("archive path is too long")
    return path


def _read_tree(archive: bytes) -> dict[str, bytes]:
    if not archive:
        raise AgentAdmissionError("agent_root must not be empty")
    if len(archive) > MAX_ARCHIVE_BYTES:
        raise AgentAdmissionError("compressed agent_root exceeds the upload limit")
    try:
        container = tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz")
    except (tarfile.TarError, EOFError, OSError) as exc:
        raise AgentAdmissionError("agent_root must be a valid gzip-compressed tar archive") from exc

    raw: dict[PurePosixPath, bytes] = {}
    casefolded: set[str] = set()
    total = 0
    with container:
        members = container.getmembers()
        for member in members:
            path = _safe_member_name(member.name)
            if member.isdir():
                continue
            if not member.isfile():
                raise AgentAdmissionError(
                    "links, devices, and special archive entries are forbidden"
                )
            lowered = path.name.casefold()
            if lowered == "geonemo-scope.json":
                raise AgentAdmissionError("geonemo-scope.json is generated only at deployment time")
            if lowered.endswith(_NESTED_ARCHIVE_SUFFIXES):
                raise AgentAdmissionError("nested archives are forbidden in an agent root")
            folded = path.as_posix().casefold()
            if path in raw or folded in casefolded:
                raise AgentAdmissionError("archive contains duplicate or case-colliding paths")
            if len(raw) >= MAX_AGENT_FILES:
                raise AgentAdmissionError("agent_root contains too many files")
            total += member.size
            if total > MAX_AGENT_TREE_BYTES:
                raise AgentAdmissionError("expanded agent_root exceeds the native fileset limit")
            source = container.extractfile(member)
            if source is None:
                raise AgentAdmissionError("archive member could not be read")
            payload = source.read(MAX_AGENT_TREE_BYTES + 1)
            if len(payload) != member.size:
                raise AgentAdmissionError("archive member size is inconsistent")
            try:
                payload.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise AgentAdmissionError("agent_root files must all be valid UTF-8") from exc
            raw[path] = payload
            casefolded.add(folded)

    if PurePosixPath("agent.yaml") not in raw:
        raise AgentAdmissionError("agent.yaml must be at the archive root")
    if any(path.name == "agent.yaml" and path != PurePosixPath("agent.yaml") for path in raw):
        raise AgentAdmissionError("agent_root must contain exactly one root agent.yaml")
    normalized = {path.as_posix(): payload for path, payload in raw.items()}
    return normalized


def _canonical_archive(files: dict[str, bytes]) -> bytes:
    tar_buffer = io.BytesIO()
    with tarfile.open(fileobj=tar_buffer, mode="w", format=tarfile.PAX_FORMAT) as container:
        for name in sorted(files):
            payload = files[name]
            member = tarfile.TarInfo(name=name)
            member.size = len(payload)
            member.mtime = 0
            member.uid = member.gid = 0
            member.uname = member.gname = ""
            member.mode = 0o644
            container.addfile(member, io.BytesIO(payload))
    return gzip.compress(tar_buffer.getvalue(), compresslevel=9, mtime=0)


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise AgentAdmissionError(f"{name} must be a mapping")
    if not all(isinstance(key, str) for key in value):
        raise AgentAdmissionError(f"{name} keys must be strings")
    return value


def _load_yaml(payload: bytes) -> dict[str, Any]:
    try:
        value = yaml.safe_load(payload.decode("utf-8"))
    except (UnicodeDecodeError, yaml.YAMLError) as exc:
        raise AgentAdmissionError("agent.yaml must be valid UTF-8 YAML") from exc
    return _mapping(value, "agent.yaml")


def _validate_relative_tree_reference(reference: str, files: dict[str, bytes]) -> None:
    path = PurePosixPath(reference.removeprefix("./"))
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise AgentAdmissionError("agent.yaml contains an unsafe tree reference")
    prefix = path.as_posix().rstrip("/") + "/"
    if path.as_posix() not in files and not any(name.startswith(prefix) for name in files):
        raise AgentAdmissionError(f"referenced agent-root path does not exist: {reference}")


def _validate_skill_markdown(skill_name: str, payload: bytes) -> None:
    path = f"workspace/skills/{skill_name}/SKILL.md"
    text = payload.decode("utf-8")
    if not text.startswith("---\n") or "\n---\n" not in text[4:]:
        raise AgentAdmissionError(f"{path} must contain YAML frontmatter")
    frontmatter, _ = text[4:].split("\n---\n", 1)
    try:
        metadata = yaml.safe_load(frontmatter)
    except yaml.YAMLError as exc:
        raise AgentAdmissionError(f"{path} must contain valid YAML frontmatter") from exc
    if not isinstance(metadata, dict):
        raise AgentAdmissionError(f"{path} frontmatter must be a mapping")
    if metadata.get("name") != skill_name:
        raise AgentAdmissionError(f"{path} frontmatter name must match its skill directory")
    description = metadata.get("description")
    if not isinstance(description, str) or not description.strip():
        raise AgentAdmissionError(f"{path} frontmatter must contain a non-empty description")


def _validate_native_config(
    config: dict[str, Any],
    files: dict[str, bytes],
    requirements: ToolRequirements = AGENT_SERVICE,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    unknown = set(config) - _CONFIG_KEYS
    if unknown:
        raise AgentAdmissionError(f"agent.yaml contains unsupported keys: {sorted(unknown)}")
    if config.get("config_format") != "nemo-agents-spec-v1":
        raise AgentAdmissionError("config_format must be nemo-agents-spec-v1")
    name = config.get("name")
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise AgentAdmissionError("agent name must be a DNS-safe lowercase identifier")
    description = config.get("description")
    if not isinstance(description, str) or not description.strip() or len(description) > 2_048:
        raise AgentAdmissionError("agent description must contain 1 to 2048 characters")

    harnesses = _mapping(config.get("harnesses"), "harnesses")
    default_harness = config.get("default_harness")
    if default_harness != "deepagents" or default_harness not in harnesses:
        raise AgentAdmissionError("the managed deepagents harness must be the default")
    selected = _mapping(harnesses[default_harness], "harnesses.deepagents")
    if selected.get("kind") != "deepagents":
        raise AgentAdmissionError("the default harness kind must be deepagents")

    models = _mapping(config.get("models"), "models")
    if not models or "default" not in models:
        raise AgentAdmissionError("agent.yaml must declare a default model")
    for model in models.values():
        model_config = _mapping(model, "model")
        if model_config.get("provider") not in {"nvidia", "openai", "openai-compatible"}:
            raise AgentAdmissionError("models must use a supported hosted protocol provider")
        key_env = model_config.get("api_key_env")
        if key_env not in {None, "NVIDIA_API_KEY"}:
            raise AgentAdmissionError("models must use only the managed NVIDIA_API_KEY reference")
        if model_config.get("settings") not in (None, {}):
            raise AgentAdmissionError("model settings are injected by the hosting plane")

    tools = _mapping(config.get("tools", {}), "tools")
    blocked = tools.get("blocked")
    if not isinstance(blocked, list) or not all(isinstance(item, str) for item in blocked):
        raise AgentAdmissionError("tools.blocked must be a list of tool names")
    missing = _REQUIRED_BLOCKED_TOOLS - set(blocked)
    if missing:
        raise AgentAdmissionError(f"unsafe harness tools are not blocked: {sorted(missing)}")

    skills = _mapping(config.get("skills", {}), "skills")
    skill_paths = skills.get("paths", [])
    if (
        not isinstance(skill_paths, list)
        or not skill_paths
        or not all(isinstance(item, str) for item in skill_paths)
    ):
        raise AgentAdmissionError("skills.paths must be an explicit non-empty list")
    skill_names: list[str] = []
    for reference in skill_paths:
        if not reference.startswith("./workspace/skills/"):
            raise AgentAdmissionError(
                "skills.paths entries must be direct packaged workspace skill directories"
            )
        skill_name = reference.removeprefix("./workspace/skills/")
        if "/" in skill_name or not _NAME.fullmatch(skill_name):
            raise AgentAdmissionError("skills.paths contains an invalid skill name")
        skill_names.append(skill_name)
        _validate_relative_tree_reference(reference, files)
        skill_markdown = f"workspace/skills/{skill_name}/SKILL.md"
        if skill_markdown not in files:
            raise AgentAdmissionError(f"packaged skill is missing {skill_markdown}")
        _validate_skill_markdown(skill_name, files[skill_markdown])
    if len(set(skill_names)) != len(skill_names):
        raise AgentAdmissionError("skills.paths must not contain duplicates")

    mcp = _mapping(config.get("mcp", {}), "mcp")
    servers = _mapping(mcp.get("servers", {}), "mcp.servers")
    if set(servers) != {"geonemo"}:
        raise AgentAdmissionError("exactly one geonemo MCP server is required")
    allowed_tools: set[str] = set()
    for server_name, raw_server in servers.items():
        server = _mapping(raw_server, f"mcp.servers.{server_name}")
        if server.get("transport") != "stdio" or server.get("url") != "geonemo-tools":
            raise AgentAdmissionError("the geonemo MCP server must use the fixed stdio bridge")
        if server.get("args") != ["--scope-file", "/tmp/nemo/geonemo-scope.json"]:
            raise AgentAdmissionError(
                "the geonemo MCP server must use the fixed scope-file selector"
            )
        if server.get("custom_headers"):
            raise AgentAdmissionError("the stdio MCP bridge cannot define custom headers")
        if server.get("env"):
            raise AgentAdmissionError("the stdio MCP bridge cannot define source environment")
        selected = server.get("allowed_tools")
        if (
            not isinstance(selected, list)
            or not selected
            or not all(isinstance(item, str) and item for item in selected)
        ):
            raise AgentAdmissionError(
                f"mcp.servers.{server_name}.allowed_tools must be an explicit non-empty list"
            )
        allowed_tools.update(selected)
    # The tools and their skill and tool requirements come from the agent service and
    # the use cases it is configured with (tool_requirements.py).
    unsupported = requirements.unsupported(allowed_tools)
    if unsupported:
        raise AgentAdmissionError(f"unsupported geonemo tools: {unsupported}")
    refusal = requirements.refusal(allowed_tools, skill_names)
    if refusal is not None:
        raise AgentAdmissionError(refusal)

    for model in models.values():
        if "base_url" in model:
            raise AgentAdmissionError("model base_url is injected by the hosting plane")

    telemetry = _mapping(config.get("telemetry", {}), "telemetry")
    if telemetry.get("enabled") is not True or telemetry.get("provider") != "relay":
        raise AgentAdmissionError("NeMo Relay telemetry must be enabled")
    opentelemetry = _mapping(telemetry.get("opentelemetry", {}), "telemetry.opentelemetry")
    if opentelemetry.get("enabled") is not True:
        raise AgentAdmissionError("OpenInference OTLP telemetry must be enabled")
    endpoints = opentelemetry.get("endpoints")
    if not isinstance(endpoints, list) or not endpoints:
        raise AgentAdmissionError("telemetry must declare an OpenInference projection")
    if not any(
        isinstance(endpoint, dict) and endpoint.get("type") == "openinference"
        for endpoint in endpoints
    ):
        raise AgentAdmissionError("telemetry must declare an OpenInference projection")
    if any(isinstance(endpoint, dict) and "endpoint" in endpoint for endpoint in endpoints):
        raise AgentAdmissionError("telemetry endpoints are injected by the hosting plane")

    environment = _mapping(config.get("environment", {}), "environment")
    if environment.get("provider", "local") != "local":
        raise AgentAdmissionError("the hosting plane requires the local environment provider")
    if environment.get("workspace", "./workspace") != "./workspace":
        raise AgentAdmissionError("environment.workspace must be ./workspace")
    if environment.get("artifacts", "./artifacts") != "./artifacts":
        raise AgentAdmissionError("environment.artifacts must be ./artifacts")
    for key in ("settings", "env", "connection", "metadata"):
        if environment.get(key):
            raise AgentAdmissionError(f"environment.{key} is hosting-plane managed")
    for key in ("control_location", "ownership"):
        if environment.get(key) is not None:
            raise AgentAdmissionError(f"environment.{key} is hosting-plane managed")

    runtime = _mapping(config.get("runtime", {}), "runtime")
    timeout = runtime.get("timeout_seconds", 300)
    turns = runtime.get("max_turns", 24)

    # Platform 0.5 normalizes duration fields to floats. Accept only finite,
    # exactly-integral values and restore the canonical native integer shape.
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(timeout)
        or int(timeout) != timeout
        or not 1 <= timeout <= 3_600
    ):
        raise AgentAdmissionError("runtime.timeout_seconds must be between 1 and 3600")
    if (
        isinstance(turns, bool)
        or not isinstance(turns, (int, float))
        or not math.isfinite(turns)
        or int(turns) != turns
        or not 1 <= turns <= 128
    ):
        raise AgentAdmissionError("runtime.max_turns must be between 1 and 128")
    runtime["timeout_seconds"] = int(timeout)
    runtime["max_turns"] = int(turns)

    serialized = json.dumps(config, sort_keys=True)
    if "://" in serialized:
        raise AgentAdmissionError(
            "service and provider endpoints are injected by the hosting plane"
        )
    if re.search(r'(?i)"(?:password|secret|token|api_key)"\s*:', serialized):
        raise AgentAdmissionError("agent.yaml must not contain inline credential fields")
    if re.search(r"__[A-Z0-9_]+__", serialized):
        raise AgentAdmissionError("agent.yaml contains unresolved materialization placeholders")
    return tuple(skill_paths), tuple(sorted(allowed_tools))


def _load_skills_revision(files: dict[str, bytes]) -> str:
    marker = files.get("workspace/REVISION")
    if marker is None:
        raise AgentAdmissionError(
            "agent_root must contain the immutable workspace/REVISION Skills marker"
        )
    try:
        marker_revision = marker.decode("ascii").strip()
    except UnicodeDecodeError as exc:
        raise AgentAdmissionError("REVISION must contain an ASCII Git revision") from exc
    if not _REVISION.fullmatch(marker_revision):
        raise AgentAdmissionError("REVISION must contain a full lowercase Git revision")
    return marker_revision


def validate_image_ref(image_ref: str, allowed_prefixes: tuple[str, ...]) -> str:
    match = _IMAGE.fullmatch(image_ref)
    if match is None:
        raise AgentAdmissionError("image_ref must be a lowercase digest-qualified OCI reference")
    repository = match.group("repository")
    if allowed_prefixes and not any(
        repository == prefix.rstrip("/") or repository.startswith(prefix.rstrip("/") + "/")
        for prefix in allowed_prefixes
    ):
        raise AgentAdmissionError("image_ref repository is outside the approved prefixes")
    return f"sha256:{match.group('digest')}"


def validate_source_repository(value: str | None) -> str | None:
    if value is None:
        return None
    parsed = urlsplit(value)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise AgentAdmissionError("source_repository must be a credential-free HTTP(S) URL")
    return value.rstrip("/")


def admit_agent_root(
    archive: bytes,
    *,
    image_ref: str,
    allowed_prefixes: tuple[str, ...] = (),
    validator: AgentDefinitionValidator | None = None,
    requirements: ToolRequirements = AGENT_SERVICE,
) -> AdmittedAgentRoot:
    """Validate and normalize an uploaded native agent directory.

    ``requirements`` are the tools the agent service admits; by default only its own. The
    API passes those of its configured use cases (``tool_requirements.for_runtime``).
    """

    image_digest = validate_image_ref(image_ref, allowed_prefixes)
    files = _read_tree(archive)
    config = _load_yaml(files["agent.yaml"])
    if validator is None:
        raise AgentValidatorUnavailable("locked NeMo Platform 0.5 validator is unavailable")
    config = validator.validate_definition(config)
    skill_paths, allowed_tools = _validate_native_config(config, files, requirements)
    agent_name = str(config["name"])
    skills_revision = _load_skills_revision(files)

    digest = hashlib.sha256()
    for name in sorted(files):
        encoded_name = name.encode("utf-8")
        payload = files[name]
        digest.update(len(encoded_name).to_bytes(4, "big"))
        digest.update(encoded_name)
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)
    return AdmittedAgentRoot(
        agent_name=agent_name,
        description=str(config["description"]).strip(),
        definition_digest=f"sha256:{digest.hexdigest()}",
        image_ref=image_ref,
        image_digest=image_digest,
        config=config,
        skills_revision=skills_revision,
        skill_paths=skill_paths,
        allowed_tools=allowed_tools,
        files=tuple(sorted(files)),
        archive=_canonical_archive(files),
    )


def replace_agent_definition(archive: bytes, config: dict[str, Any]) -> bytes:
    """Return a canonical agent root with only its native definition replaced.

    The existing bounded archive reader is deliberately reused so a locally edited
    definition cannot smuggle in files that the normal admission path would reject.
    The returned archive still has to pass :func:`admit_agent_root` before use.
    """

    files = _read_tree(archive)
    files["agent.yaml"] = yaml.safe_dump(config, sort_keys=False).encode("utf-8")
    return _canonical_archive(files)


def packaged_skill_paths(archive: bytes) -> list[str]:
    """List valid direct skills available in an admitted agent's package."""
    paths: list[str] = []
    for path, payload in _read_tree(archive).items():
        parts = PurePosixPath(path).parts
        if (
            len(parts) != 4
            or parts[:2] != ("workspace", "skills")
            or parts[3] != "SKILL.md"
            or not _NAME.fullmatch(parts[2])
        ):
            continue
        try:
            _validate_skill_markdown(parts[2], payload)
        except AgentAdmissionError:
            continue
        paths.append(f"./workspace/skills/{parts[2]}")
    return sorted(paths)


def supported_tool_skills(
    requirements: ToolRequirements = AGENT_SERVICE,
) -> dict[str, str | None]:
    """Expose the same tool/skill requirements enforced during admission."""
    return requirements.skill_paths()


def verify_runtime_transport(archive: bytes) -> str:
    """Require the tested transport sources before admitting a new owned launch."""
    from pathlib import Path

    from fastapi import HTTPException

    manifest = json.loads(Path("configs/agent-inference-transport.json").read_text())
    files = _read_tree(archive)
    approved = [manifest, *manifest.get("additional_runtimes", [])]
    if not any(
        runtime.get("contract") == manifest["contract"]
        and bool(runtime["files"])
        and runtime["files"].keys() >= manifest["files"].keys()
        and all(
            path in files and hashlib.sha256(files[path]).hexdigest() == expected
            for path, expected in runtime["files"].items()
        )
        for runtime in approved
    ):
        raise HTTPException(
            409,
            "release requires the published direct-inference runtime; select a rebuilt release",
        )
    return manifest["contract"]

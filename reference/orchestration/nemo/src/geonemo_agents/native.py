# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate, scaffold, and deterministically export native NeMo agent trees."""

from __future__ import annotations

import argparse
import gzip
import io
import json
import os
import re
import subprocess
import tarfile
import tempfile
from collections.abc import Iterable
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import yaml

from .retrieval_catalog import TOOLS as RETRIEVAL_TOOLS

CONFIG_FORMAT = "nemo-agents-spec-v1"
NATIVE_SCOPE_PATH = "/tmp/nemo/geonemo-scope.json"
NATIVE_SKILLS_ROOT = "./workspace/skills"
MAX_EXPORT_FILES = 475
MAX_EXPORT_BYTES = 2 * 1024 * 1024

_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_SKILL_NAME = re.compile(r"[a-z0-9][a-z0-9-]{0,127}")
_TOOL_NAME = re.compile(r"[a-z][a-z0-9_]{0,127}")
_SAFE_COMPONENT = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]{0,255}")
_ARCHIVE_SUFFIXES = (".tar", ".tar.gz", ".tgz", ".zip")
# geonemo-tools is intentionally a fixed, narrow bridge. Agent definitions may
# select any subset, but they cannot manufacture a new runtime capability.
SUPPORTED_TOOLS = RETRIEVAL_TOOLS | frozenset(
    {
        "sentinel_1_vessel_detection_start",
        "sentinel_2_vessel_detection_start",
        "vessel_detection_get_status",
        "vessel_detection_get_result",
        "vessel_detection_render_report",
        "vessel_detection_cancel",
        "ship_finding_publish",
        "collection_work_get",
        "regional_discover",
        "regional_report_publish",
        "regional_assessment_publish",
        "catalog_search",
        "catalog_scan",
        "agent_task_get",
        "agent_task_commit",
        "catalog_summary",
        "catalog_extent",
        "catalog_overlap",
        "catalog_record",
        "collection_layers_list",
        "collection_layer_read",
        "ontology_get",
        "ontology_search",
        "media_inspect",
        "stage_raster",
        "ship_analyze",
        "ship_finalize",
        "ship_publish",
        "gkb_search",
        "gkb_read",
        "render_report",
        "gkb_publish",
    }
)
VESSEL_TOOL_SKILLS = {
    "regional_discover": "geonemo-imagery-discovery",
    "regional_report_publish": "geonemo-ship-knowledge",
    "regional_assessment_publish": "geonemo-ship-knowledge",
    "sentinel_1_vessel_detection_start": "geonemo-sentinel-1-vessel-detection",
    "sentinel_2_vessel_detection_start": "geonemo-sentinel-2-vessel-detection",
    "vessel_detection_get_status": None,
    "vessel_detection_get_result": None,
    "vessel_detection_render_report": None,
    "vessel_detection_cancel": None,
    "ship_finding_publish": "geonemo-ship-knowledge",
}
VESSEL_REPORT_SKILLS = frozenset(
    {"geonemo-sentinel-1-vessel-detection", "geonemo-sentinel-2-vessel-detection"}
)

COLLECTION_TOOLS = frozenset(
    {
        "regional_discover",
        "regional_report_publish",
        "catalog_search",
        "catalog_scan",
        "catalog_summary",
        "catalog_extent",
        "catalog_overlap",
        "catalog_record",
        "collection_layers_list",
        "collection_layer_read",
        "ontology_get",
        "ontology_search",
        "media_inspect",
        "stage_raster",
        "sentinel_1_vessel_detection_start",
        "sentinel_2_vessel_detection_start",
        "vessel_detection_render_report",
    }
)
SHIP_TOOLS = frozenset({"stage_raster", "ship_analyze", "ship_finalize", "ship_publish"})


class NativeAgentError(ValueError):
    """A native agent definition or export tree is unsafe or invalid."""


@dataclass(frozen=True, slots=True)
class NativeAgentDefinition:
    """GeoNemo metadata derived exclusively from native ``agent.yaml`` fields."""

    root: Path
    name: str
    skills: tuple[str, ...]
    allowed_tools: tuple[str, ...]


def _mapping(value: object, label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise NativeAgentError(f"{label} must be a mapping")
    return value


def _unique_names(value: object, label: str, pattern: re.Pattern[str]) -> tuple[str, ...]:
    if not isinstance(value, list) or not value:
        raise NativeAgentError(f"{label} must be a non-empty array")
    if any(not isinstance(item, str) or pattern.fullmatch(item) is None for item in value):
        raise NativeAgentError(f"{label} contains an invalid name")
    if len(set(value)) != len(value):
        raise NativeAgentError(f"{label} must not contain duplicates")
    return tuple(value)


def load_native_agent(
    agent_root: Path | str,
    *,
    require_packaged_skills: bool = False,
    allow_deployment_bindings: bool = False,
) -> NativeAgentDefinition:
    """Load and validate GeoNemo's native-field conventions for one agent tree."""

    supplied_root = Path(agent_root)
    if supplied_root.is_symlink():
        raise NativeAgentError("agent root must be a non-symlink directory")
    root = supplied_root.resolve()
    if not root.is_dir():
        raise NativeAgentError("agent root must be a non-symlink directory")
    config_path = root / "agent.yaml"
    if not config_path.is_file() or config_path.is_symlink():
        raise NativeAgentError("agent root must contain a regular agent.yaml")
    try:
        payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as error:
        raise NativeAgentError(f"could not read agent.yaml: {error}") from error
    config = _mapping(payload, "agent.yaml")
    if config.get("config_format") != CONFIG_FORMAT:
        raise NativeAgentError(f"config_format must be {CONFIG_FORMAT}")
    agent_name = config.get("name")
    if not isinstance(agent_name, str) or _NAME.fullmatch(agent_name) is None:
        raise NativeAgentError("agent name must be a bounded portable name")
    models = _mapping(config.get("models"), "models")
    for model_name, raw_model in models.items():
        model = _mapping(raw_model, f"models.{model_name}")
        if not allow_deployment_bindings and "base_url" in model:
            raise NativeAgentError("source agent models must not contain provider endpoints")

    skills_config = _mapping(config.get("skills"), "skills")
    raw_skill_paths = skills_config.get("paths")
    if not isinstance(raw_skill_paths, list) or not raw_skill_paths:
        raise NativeAgentError("skills.paths must assign at least one native skill directory")
    expected_prefix = f"{NATIVE_SKILLS_ROOT}/"
    skill_names: list[str] = []
    for raw_path in raw_skill_paths:
        if not isinstance(raw_path, str) or not raw_path.startswith(expected_prefix):
            raise NativeAgentError(
                f"each skills.paths entry must be beneath {NATIVE_SKILLS_ROOT}"
            )
        skill_name = raw_path.removeprefix(expected_prefix)
        if "/" in skill_name or _SKILL_NAME.fullmatch(skill_name) is None:
            raise NativeAgentError(
                "skills.paths entries must identify direct skill directories"
            )
        skill_names.append(skill_name)
    if len(set(skill_names)) != len(skill_names):
        raise NativeAgentError("skills.paths must not contain duplicates")

    mcp = _mapping(config.get("mcp"), "mcp")
    servers = _mapping(mcp.get("servers"), "mcp.servers")
    bridge = _mapping(servers.get("geonemo"), "mcp.servers.geonemo")
    if bridge.get("transport") != "stdio" or bridge.get("url") != "geonemo-tools":
        raise NativeAgentError(
            "geonemo MCP server must use the fixed geonemo-tools stdio bridge"
        )
    if bridge.get("args") != ["--scope-file", NATIVE_SCOPE_PATH]:
        raise NativeAgentError(
            f"geonemo MCP args must select the fixed native scope {NATIVE_SCOPE_PATH}"
        )
    allowed_tools = _unique_names(
        bridge.get("allowed_tools"), "mcp.servers.geonemo.allowed_tools", _TOOL_NAME
    )
    unsupported = sorted(set(allowed_tools) - SUPPORTED_TOOLS)
    if unsupported:
        raise NativeAgentError(f"unsupported geonemo tools: {', '.join(unsupported)}")
    if not allow_deployment_bindings and bridge.get("env") not in (None, {}):
        raise NativeAgentError("source geonemo MCP configuration must not contain credentials")

    telemetry = config.get("telemetry")
    if not allow_deployment_bindings and isinstance(telemetry, dict):
        opentelemetry = telemetry.get("opentelemetry")
        endpoints = opentelemetry.get("endpoints") if isinstance(opentelemetry, dict) else []
        if isinstance(endpoints, list) and any(
            isinstance(endpoint, dict) and "endpoint" in endpoint for endpoint in endpoints
        ):
            raise NativeAgentError("source telemetry must not contain collector endpoints")

    environment = _mapping(config.get("environment"), "environment")
    if "metadata" in environment:
        raise NativeAgentError("GeoNemo agent assignment must use native fields, not metadata")
    if SHIP_TOOLS.intersection(allowed_tools) and "geonemo-ship-analysis" not in skill_names:
        raise NativeAgentError("ship tools require the geonemo-ship-analysis skill")
    if "render_report" in allowed_tools and "geonemo-report-generation" not in skill_names:
        raise NativeAgentError("render_report requires the geonemo-report-generation skill")
    if (
        "vessel_detection_render_report" in allowed_tools
        and not VESSEL_REPORT_SKILLS.intersection(skill_names)
    ):
        raise NativeAgentError(
            "vessel_detection_render_report requires a vessel detection skill"
        )

    for tool, skill in VESSEL_TOOL_SKILLS.items():
        if tool in allowed_tools and skill and skill not in skill_names:
            raise NativeAgentError(f"{tool} requires the {skill} skill")
    if "ship_finding_publish" in allowed_tools and "gkb_publish" not in allowed_tools:
        raise NativeAgentError("ship_finding_publish requires the gkb_publish authority")

    if require_packaged_skills:
        library = root / "workspace" / "skills"
        if not library.is_dir() or library.is_symlink():
            raise NativeAgentError("exportable agent tree is missing workspace/skills")
        manifests = {
            child.name
            for child in library.iterdir()
            if child.is_dir() and not child.is_symlink() and (child / "SKILL.md").is_file()
        }
        missing = sorted(set(skill_names) - manifests)
        extra = sorted(manifests - set(skill_names))
        if missing or extra:
            details = []
            if missing:
                details.append(f"missing: {', '.join(missing)}")
            if extra:
                details.append(f"unassigned: {', '.join(extra)}")
            raise NativeAgentError(
                "packaged skills do not match native paths (" + "; ".join(details) + ")"
            )

    return NativeAgentDefinition(
        root=root,
        name=agent_name,
        skills=tuple(skill_names),
        allowed_tools=allowed_tools,
    )


def _safe_relative(path: Path, root: Path) -> PurePosixPath:
    relative = PurePosixPath(path.relative_to(root).as_posix())
    if (
        relative.is_absolute()
        or not relative.parts
        or any(
            part in {"", ".", ".."} or _SAFE_COMPONENT.fullmatch(part) is None
            for part in relative.parts
        )
    ):
        raise NativeAgentError(f"unsafe native-tree path: {relative}")
    return relative


def _append_tree(
    result: list[tuple[PurePosixPath, bytes]],
    source: Path,
    target: PurePosixPath,
) -> None:
    if source.is_symlink():
        raise NativeAgentError(f"native export refuses symlink: {source}")
    candidates: Iterable[Path] = sorted(source.rglob("*")) if source.is_dir() else (source,)
    for path in candidates:
        if path.is_symlink():
            raise NativeAgentError(f"native export refuses symlink: {path}")
        if path.is_dir():
            continue
        if not path.is_file():
            raise NativeAgentError(f"native export supports regular files only: {path}")
        relative = target / _safe_relative(path, source) if source.is_dir() else target
        if relative.as_posix().casefold().endswith(_ARCHIVE_SUFFIXES):
            raise NativeAgentError(f"native export refuses nested archive: {relative}")
        data = path.read_bytes()
        try:
            data.decode("utf-8")
        except UnicodeDecodeError as error:
            raise NativeAgentError(
                f"native export supports UTF-8 text only: {relative}"
            ) from error
        result.append((relative, data))


def _skills_revision(definition: NativeAgentDefinition, skills_root: Path) -> str:
    repository_root = next(
        (
            parent
            for parent in (definition.root, *definition.root.parents)
            if (parent / "skills.commit").is_file()
        ),
        None,
    )
    marker = skills_root / "REVISION"
    if marker.is_file() and not marker.is_symlink():
        actual = marker.read_text(encoding="utf-8").strip()
    else:
        try:
            process = subprocess.run(
                ["git", "-C", str(skills_root), "rev-parse", "HEAD"],
                check=True,
                capture_output=True,
                text=True,
            )
        except (OSError, subprocess.CalledProcessError) as error:
            raise NativeAgentError("could not determine external skills revision") from error
        actual = process.stdout.strip()
    if re.fullmatch(r"[0-9a-f]{40}", actual) is None:
        raise NativeAgentError("external skills revision must be a lowercase full commit SHA")
    # A producer repository may carry an additional reviewed pin. A standalone
    # agent repository instead pins the exact supplied checkout by recording its
    # full revision in the exported native tree and, ultimately, its tree digest.
    if repository_root is None:
        return actual
    expected = (repository_root / "skills.commit").read_text(encoding="utf-8").strip()
    if actual != expected:
        raise NativeAgentError(f"skills checkout is {actual}; expected {expected}")
    return actual


def _export_files(
    definition: NativeAgentDefinition,
    skills_root: Path | None,
) -> list[tuple[PurePosixPath, bytes]]:
    root = definition.root
    result: list[tuple[PurePosixPath, bytes]] = []
    _append_tree(result, root / "agent.yaml", PurePosixPath("agent.yaml"))
    for optional in ("ETHOS.md", "AGENT-SPEC.md", "REVISION", "SOURCE_REVISION"):
        candidate = root / optional
        if candidate.exists() or candidate.is_symlink():
            _append_tree(result, candidate, PurePosixPath(optional))
    workspace = root / "workspace"
    if workspace.is_dir() or workspace.is_symlink():
        load_native_agent(root, require_packaged_skills=True)
        _append_tree(result, workspace, PurePosixPath("workspace"))
    else:
        if skills_root is None:
            raise NativeAgentError(
                "source-only export requires --skills-root for its assigned native skills"
            )
        supplied_skills = skills_root
        if supplied_skills.is_symlink():
            raise NativeAgentError("external skills root must not be a symlink")
        checkout = supplied_skills.resolve()
        library = checkout / "skills" if (checkout / "skills").is_dir() else checkout
        revision = _skills_revision(definition, checkout)
        result.append((PurePosixPath("workspace/REVISION"), f"{revision}\n".encode()))
        for skill_name in definition.skills:
            source_skill = library / skill_name
            if not (source_skill / "SKILL.md").is_file():
                raise NativeAgentError(f"external skills checkout is missing {skill_name}")
            _append_tree(
                result,
                source_skill,
                PurePosixPath("workspace", "skills", skill_name),
            )

    runtime_source = root / "src"
    if runtime_source.exists() or runtime_source.is_symlink():
        _append_tree(result, runtime_source, PurePosixPath("src"))

    result.sort(key=lambda item: item[0].as_posix())
    if len(result) > MAX_EXPORT_FILES:
        raise NativeAgentError(f"native export exceeds {MAX_EXPORT_FILES} files")
    total = sum(len(data) for _, data in result)
    if total > MAX_EXPORT_BYTES:
        raise NativeAgentError(f"native export exceeds {MAX_EXPORT_BYTES} uncompressed bytes")
    return result


def export_native_agent(
    agent_root: Path | str,
    destination: Path | str,
    *,
    overwrite: bool = False,
    skills_root: Path | str | None = None,
) -> Path:
    """Write a reproducible, text-only ``tar.gz`` containing native runtime inputs."""

    definition = load_native_agent(agent_root)
    output = Path(destination).resolve()
    if output.suffixes[-2:] != [".tar", ".gz"]:
        raise NativeAgentError("native export must use a .tar.gz destination")
    if output.exists() and not overwrite:
        raise NativeAgentError(f"destination already exists: {output}")
    try:
        output.relative_to(definition.root)
    except ValueError:
        pass
    else:
        raise NativeAgentError("export destination must be outside the agent tree")
    files = _export_files(definition, Path(skills_root) if skills_root is not None else None)
    output.parent.mkdir(parents=True, exist_ok=True)

    descriptor, temporary_name = tempfile.mkstemp(
        dir=output.parent, prefix=f".{output.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(descriptor, "wb") as raw:
            with (
                gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as compressed,
                tarfile.open(
                    fileobj=compressed, mode="w", format=tarfile.PAX_FORMAT
                ) as archive,
            ):
                directories: set[PurePosixPath] = set()
                for relative, _ in files:
                    directories.update(relative.parents)
                directories.discard(PurePosixPath("."))
                for directory in sorted(directories, key=lambda item: item.as_posix()):
                    info = tarfile.TarInfo(f"{directory.as_posix()}/")
                    info.type = tarfile.DIRTYPE
                    info.mode = 0o755
                    info.uid = info.gid = info.mtime = 0
                    info.uname = info.gname = ""
                    archive.addfile(info)
                for relative, data in files:
                    info = tarfile.TarInfo(relative.as_posix())
                    info.size = len(data)
                    info.mode = 0o644
                    info.uid = info.gid = info.mtime = 0
                    info.uname = info.gname = ""
                    archive.addfile(info, io.BytesIO(data))
            raw.flush()
            os.fsync(raw.fileno())
        if output.exists() and not overwrite:
            raise NativeAgentError(f"destination already exists: {output}")
        os.replace(temporary_name, output)
    except BaseException:
        with suppress(FileNotFoundError):
            os.unlink(temporary_name)
        raise
    return output


def new_native_agent(
    destination: Path | str,
    *,
    name: str | None = None,
) -> Path:
    """Create a conservative native DeepAgents definition for a new prototype."""

    root = Path(destination).resolve()
    agent_name = name or root.name.removesuffix("-spec")
    if _NAME.fullmatch(agent_name) is None:
        raise NativeAgentError("agent name must be a bounded portable name")
    if root.exists():
        raise NativeAgentError(f"destination already exists: {root}")
    root.mkdir(parents=True)
    payload = {
        "config_format": CONFIG_FORMAT,
        "name": agent_name,
        "description": "Describe this GeoNemo agent.",
        "instructions": {
            "system": {
                "content": (
                    "You are a scoped GeoNemo agent. Follow the assigned skills and use only "
                    "the geonemo-tools capabilities exposed to you.\n"
                )
            }
        },
        "default_harness": "deepagents",
        "harnesses": {"deepagents": {"kind": "deepagents", "settings": {"deepagents": {}}}},
        "models": {
            "default": {
                "provider": "nvidia",
                "model": "vlm-default",
                "api_key_env": "NVIDIA_API_KEY",
                "temperature": 0.0,
            }
        },
        "skills": {"paths": [f"{NATIVE_SKILLS_ROOT}/geonemo-gkb-research"]},
        "mcp": {
            "servers": {
                "geonemo": {
                    "transport": "stdio",
                    "url": "geonemo-tools",
                    "args": ["--scope-file", NATIVE_SCOPE_PATH],
                    "allowed_tools": ["gkb_search", "gkb_read"],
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
            "output_dir": "./artifacts/relay",
            "project": agent_name,
            "atif": {
                "enabled": True,
                "filename_template": "trajectory-{session_id}.atif.json",
            },
            "atof": {"enabled": True, "filename": "events.atof.jsonl", "mode": "append"},
            "opentelemetry": {
                "enabled": True,
                "endpoints": [
                    {
                        "type": "openinference",
                        "transport": "grpc",
                        "service_name": agent_name,
                        "service_namespace": "geonemo",
                    }
                ],
            },
        },
    }
    (root / "agent.yaml").write_text(
        yaml.safe_dump(payload, sort_keys=False, width=96), encoding="utf-8"
    )
    return root


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="geonemo-agent-tree")
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("new", help="create a native agent.yaml scaffold")
    create.add_argument("directory", type=Path)
    create.add_argument("--name")
    validate = commands.add_parser("validate", help="validate native GeoNemo metadata")
    validate.add_argument("directory", type=Path)
    validate.add_argument("--require-packaged-skills", action="store_true")
    export = commands.add_parser("export", help="create a deterministic native-tree tar.gz")
    export.add_argument("directory", type=Path)
    export.add_argument("destination", type=Path)
    export.add_argument("--overwrite", action="store_true")
    export.add_argument("--skills-root", type=Path)
    inspect = commands.add_parser("inspect", help="print derived native metadata as JSON")
    inspect.add_argument("directory", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "new":
        print(new_native_agent(args.directory, name=args.name))
        return 0
    if args.command == "validate":
        definition = load_native_agent(
            args.directory, require_packaged_skills=args.require_packaged_skills
        )
        print(f"valid native agent: {definition.name}")
        return 0
    if args.command == "export":
        print(
            export_native_agent(
                args.directory,
                args.destination,
                overwrite=args.overwrite,
                skills_root=args.skills_root,
            )
        )
        return 0
    if args.command == "inspect":
        definition = load_native_agent(args.directory)
        print(
            json.dumps(
                {
                    "name": definition.name,
                    "skills": definition.skills,
                    "allowed_tools": definition.allowed_tools,
                },
                sort_keys=True,
            )
        )
        return 0
    raise AssertionError("unreachable")


if __name__ == "__main__":
    raise SystemExit(main())

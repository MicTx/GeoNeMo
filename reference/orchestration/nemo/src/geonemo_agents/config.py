# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Creation-time configuration for one immutable local GeoNemo MCP scope."""

from __future__ import annotations

import json
import os
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from geonemo_services_client import AgentScopeV1, AgentScopeV2, AgentScopeV3

from . import __version__
from .bridge import BridgeScope
from .native import COLLECTION_TOOLS

_FULL_SHA = re.compile(r"^[0-9a-f]{40}$")
APPROVED_SKILLS_COMMIT = "442bab2cf6ab65c0d29cf70145d08df6118085de"


def _bounded_int(env: dict[str, str], name: str, default: int, low: int, high: int) -> int:
    try:
        value = int(env.get(name, str(default)))
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if not low <= value <= high:
        raise ValueError(f"{name} must be between {low} and {high}")
    return value


def _http_url(value: str, name: str) -> str:
    parsed = urlsplit(value)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError(f"{name} must be a credential-free HTTP(S) URL")
    return value.rstrip("/")


def _secret(env: dict[str, str], name: str, *, required: bool) -> str | None:
    direct = env.get(name)
    file_name = env.get(f"{name}_FILE")
    if direct and file_name:
        raise ValueError(f"set only one of {name} and {name}_FILE")
    value = direct
    if file_name:
        path = Path(file_name)
        if not path.is_absolute():
            raise ValueError(f"{name}_FILE must be an absolute path")
        try:
            value = path.read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise ValueError(f"could not read {name}_FILE") from exc
    if value is not None:
        value = value.strip()
        if not value or any(marker in value for marker in ("\x00", "\n", "\r")):
            raise ValueError(f"{name} must be a non-empty single-line secret")
    if required and not value:
        raise ValueError(f"{name} or {name}_FILE is required")
    return value


def _collections(
    raw: str, *, required: bool, name="GEONEMO_ALLOWED_COLLECTIONS"
) -> tuple[str, ...]:
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{name} must be valid JSON") from exc
    if (
        not isinstance(value, list)
        or len(value) > 32
        or any(not isinstance(item, str) or not item or len(item) > 128 for item in value)
        or len(set(value)) != len(value)
        or (required and not value)
    ):
        raise ValueError(f"{name} must contain a valid bounded JSON name array")
    return tuple(value)


def _names(raw: str, name: str, *, maximum: int = 64) -> tuple[str, ...]:
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{name} must be valid JSON") from exc
    if (
        not isinstance(value, list)
        or not value
        or len(value) > maximum
        or any(not isinstance(item, str) or not item or len(item) > 128 for item in value)
        or len(set(value)) != len(value)
    ):
        raise ValueError(f"{name} must contain a unique bounded JSON name array")
    return tuple(value)


@dataclass(frozen=True, slots=True)
class Settings:
    services_url: str
    skills_root: Path
    skills_commit: str
    scope: BridgeScope
    vision_base_url: str | None = None
    vision_model: str | None = None
    vision_token: str | None = None
    model_timeout_seconds: int = 45
    service_timeout_seconds: int = 20
    max_media_bytes: int = 8_388_608
    script_timeout_seconds: int = 60
    script_memory_bytes: int = 1_073_741_824
    script_stdin_bytes: int = 67_108_864
    script_stdout_bytes: int = 67_108_864
    script_stderr_bytes: int = 1_048_576
    script_staged_file_bytes: int = 268_435_456
    script_staged_total_bytes: int = 536_870_912
    script_artifact_bytes: int = 268_435_456
    script_artifact_count: int = 64

    @classmethod
    def from_scope_file(cls, path: Path) -> Settings:
        if (
            not path.is_absolute()
            or path.is_symlink()
            or not path.is_file()
            or path.stat().st_size > 65_536
        ):
            raise ValueError("scope file must be an absolute bounded regular file")
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("scope file must contain an object")
        if payload.get("schema_version") == "geonemo-agent-scope/v3":
            scope = AgentScopeV3.from_file(path)
        elif payload.get("schema_version") == "geonemo-agent-scope/v2":
            scope = AgentScopeV2.from_file(path)
        else:
            scope = AgentScopeV1.from_file(path)
        environment = dict(os.environ)
        environment.update(
            {
                "GEONEMO_AGENT_NAME": scope.agent_name,
                "GEONEMO_AGENT_REVISION": scope.agent_revision,
                "GEONEMO_ALLOWED_TOOLS": json.dumps(scope.allowed_tools),
                "GEONEMO_SKILLS": json.dumps(scope.skills),
                "GEONEMO_SERVICES_URL": scope.services_url,
                "GEONEMO_GKB_PROJECT_ID": scope.project_id,
                "GEONEMO_ALLOWED_COLLECTIONS": json.dumps(scope.allowed_collections),
                "GEONEMO_ALLOWED_DATASETS": json.dumps(scope.allowed_datasets),
                "GEONEMO_SKILLS_COMMIT": scope.skills_revision,
                "GEONEMO_SKILLS_ROOT": scope.skills_root,
            }
        )
        for name in (
            "GEONEMO_INSTANCE_ID",
            "GEONEMO_WORKFLOW_ID",
            "GEONEMO_CAPABILITIES",
            "GEONEMO_EXECUTION_CONTRACT",
        ):
            environment.pop(name, None)
        if isinstance(scope, AgentScopeV3):
            environment["GEONEMO_INSTANCE_ID"] = scope.instance_id
            environment["GEONEMO_CAPABILITIES"] = json.dumps(scope.capabilities)
            environment["GEONEMO_EXECUTION_CONTRACT"] = scope.execution_contract
        elif isinstance(scope, AgentScopeV2):
            environment["GEONEMO_INSTANCE_ID"] = scope.instance_id
            environment["GEONEMO_WORKFLOW_ID"] = scope.workflow_id
            environment["GEONEMO_CAPABILITIES"] = json.dumps(scope.capabilities)
        if scope.vision_base_url is not None and scope.vision_model is not None:
            environment["GEONEMO_VISION_BASE_URL"] = scope.vision_base_url
            environment["GEONEMO_VISION_MODEL"] = scope.vision_model
        else:
            environment.pop("GEONEMO_VISION_BASE_URL", None)
            environment.pop("GEONEMO_VISION_MODEL", None)
        return cls.from_env(environment)

    @classmethod
    def from_env(cls, environment: dict[str, str] | None = None) -> Settings:
        env = dict(os.environ if environment is None else environment)
        agent_name = env.get("GEONEMO_AGENT_NAME", "").strip()
        agent_revision = env.get("GEONEMO_AGENT_REVISION", "").strip() or __version__
        allowed_tools = _names(env.get("GEONEMO_ALLOWED_TOOLS", "[]"), "GEONEMO_ALLOWED_TOOLS")
        skills = _names(env.get("GEONEMO_SKILLS", "[]"), "GEONEMO_SKILLS")
        project_id = env.get("GEONEMO_GKB_PROJECT_ID", "").strip()
        run_id = env.get("GEONEMO_RUN_ID", "").strip() or str(uuid.uuid4())
        needs_collections = bool(set(allowed_tools).intersection(COLLECTION_TOOLS))
        commit = env.get("GEONEMO_SKILLS_COMMIT", "").strip()
        if not _FULL_SHA.fullmatch(commit):
            raise ValueError("GEONEMO_SKILLS_COMMIT must be a lowercase full commit SHA")
        scope = BridgeScope(
            project_id=project_id,
            collections=_collections(
                env.get("GEONEMO_ALLOWED_COLLECTIONS", "[]"), required=needs_collections
            ),
            allowed_tools=allowed_tools,
            skills=skills,
            run_id=run_id,
            skills_commit=commit,
            agent_name=agent_name,
            agent_revision=agent_revision,
            instance_id=env.get("GEONEMO_INSTANCE_ID") or None,
            workflow_id=env.get("GEONEMO_WORKFLOW_ID") or None,
            execution_contract=env.get("GEONEMO_EXECUTION_CONTRACT") or None,
            capabilities=tuple(json.loads(env.get("GEONEMO_CAPABILITIES", "[]"))),
            datasets=_collections(
                env.get("GEONEMO_ALLOWED_DATASETS", "[]"),
                required=False,
                name="GEONEMO_ALLOWED_DATASETS",
            ),
        )
        root = Path(env.get("GEONEMO_SKILLS_ROOT", "/tmp/nemo/workspace/skills"))
        if not root.is_absolute():
            raise ValueError("GEONEMO_SKILLS_ROOT must be absolute")
        vision_model = env.get("GEONEMO_VISION_MODEL", "").strip() or None
        vision_base_url_raw = env.get("GEONEMO_VISION_BASE_URL", "").strip()
        vision_base_url = (
            _http_url(vision_base_url_raw, "GEONEMO_VISION_BASE_URL")
            if vision_base_url_raw
            else None
        )
        if bool(vision_model) != bool(vision_base_url):
            raise ValueError(
                "GEONEMO_VISION_MODEL and GEONEMO_VISION_BASE_URL must be configured together"
            )
        vision_token = (
            _secret(env, "NVIDIA_API_KEY", required=True) if vision_model is not None else None
        )
        return cls(
            services_url=_http_url(
                env.get("GEONEMO_SERVICES_URL", ""),
                "GEONEMO_SERVICES_URL",
            ),
            skills_root=root,
            skills_commit=commit,
            scope=scope,
            vision_base_url=vision_base_url,
            vision_model=vision_model,
            vision_token=vision_token,
            model_timeout_seconds=_bounded_int(
                env, "GEONEMO_MODEL_TIMEOUT_SECONDS", 45, 5, 120
            ),
            service_timeout_seconds=_bounded_int(
                env, "GEONEMO_SERVICE_TIMEOUT_SECONDS", 20, 2, 120
            ),
            max_media_bytes=_bounded_int(
                env, "GEONEMO_MAX_MEDIA_BYTES", 8_388_608, 65_536, 33_554_432
            ),
            script_timeout_seconds=_bounded_int(
                env, "GEONEMO_SCRIPT_TIMEOUT_SECONDS", 60, 1, 180
            ),
            script_memory_bytes=_bounded_int(
                env,
                "GEONEMO_SCRIPT_MEMORY_BYTES",
                1_073_741_824,
                134_217_728,
                4_294_967_296,
            ),
            script_stdin_bytes=_bounded_int(
                env, "GEONEMO_SCRIPT_STDIN_BYTES", 67_108_864, 65_536, 67_108_864
            ),
            script_stdout_bytes=_bounded_int(
                env, "GEONEMO_SCRIPT_STDOUT_BYTES", 67_108_864, 65_536, 67_108_864
            ),
            script_stderr_bytes=_bounded_int(
                env, "GEONEMO_SCRIPT_STDERR_BYTES", 1_048_576, 4_096, 4_194_304
            ),
            script_staged_file_bytes=_bounded_int(
                env,
                "GEONEMO_SCRIPT_STAGED_FILE_BYTES",
                268_435_456,
                8_388_608,
                268_435_456,
            ),
            script_staged_total_bytes=_bounded_int(
                env,
                "GEONEMO_SCRIPT_STAGED_TOTAL_BYTES",
                536_870_912,
                16_777_216,
                1_073_741_824,
            ),
            script_artifact_bytes=_bounded_int(
                env,
                "GEONEMO_SCRIPT_ARTIFACT_BYTES",
                268_435_456,
                8_388_608,
                536_870_912,
            ),
            script_artifact_count=_bounded_int(
                env, "GEONEMO_SCRIPT_ARTIFACT_COUNT", 64, 64, 256
            ),
        )

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reusable native-agent and GeoNemo Services publication CLI."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import httpx

from .native import (
    NativeAgentError,
    export_native_agent,
    load_native_agent,
    new_native_agent,
)
from .packaging import PackageResult, package_agent, parse_collections
from .remote import ServicesError, invoke_remote

IMAGE_DIGEST = re.compile(r"[^\s@]+@sha256:[0-9a-f]{64}")


def _required(value: str | None, label: str) -> str:
    if not value:
        raise NativeAgentError(f"{label} is required")
    return value


def _headers(token: str | None) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"} if token else {}


def _raise_for_status(response: httpx.Response, operation: str) -> None:
    """Raise an actionable error without discarding a Services validation detail."""

    try:
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        detail: Any = None
        try:
            payload = response.json()
            if isinstance(payload, dict):
                detail = payload.get("detail")
        except (json.JSONDecodeError, UnicodeDecodeError):
            detail = None
        suffix = f": {detail}" if isinstance(detail, str) and detail else ""
        raise NativeAgentError(
            f"GeoNemo Services {operation} failed with HTTP {response.status_code}{suffix}"
        ) from exc


def import_and_commit_archive(
    archive: Path,
    image_ref: str,
    *,
    services_url: str,
    token: str | None = None,
    source_repository: str | None = None,
    source_revision: str | None = None,
    ci_provenance: str | None = None,
    timeout_seconds: float = 60,
) -> dict[str, Any]:
    """Import one canonical archive and atomically commit it as a release."""

    if IMAGE_DIGEST.fullmatch(image_ref) is None:
        raise NativeAgentError("image-ref must be an immutable repository@sha256 reference")
    data = {"image_ref": image_ref}
    for field, value in (
        ("source_repository", source_repository),
        ("source_revision", source_revision),
        ("ci_provenance", ci_provenance),
    ):
        if value:
            data[field] = value
    with (
        httpx.Client(
            base_url=services_url.rstrip("/"),
            headers=_headers(token),
            timeout=timeout_seconds,
        ) as client,
        archive.open("rb") as stream,
    ):
        imported = client.post(
            "/v1/agent-imports",
            data=data,
            files={"agent_root": (archive.name, stream, "application/gzip")},
        )
        _raise_for_status(imported, "agent import")
        import_value = imported.json()
        if not isinstance(import_value, dict):
            raise NativeAgentError("Services import returned a non-object response")
        import_id = import_value.get("id")
        if not isinstance(import_id, str) and isinstance(import_value.get("import"), dict):
            import_id = import_value["import"].get("id")
        if not isinstance(import_id, str) or not import_id:
            raise NativeAgentError("Services import response has no import id")
        committed = client.post(f"/v1/agent-imports/{import_id}/commit")
        _raise_for_status(committed, "agent import commit")
        release = committed.json()
    if not isinstance(release, dict):
        raise NativeAgentError("Services commit returned a non-object response")
    return release


def publish_agent(
    agent_root: Path,
    image_ref: str,
    *,
    services_url: str,
    skills_root: Path | None = None,
    token: str | None = None,
    source_repository: str | None = None,
    source_revision: str | None = None,
    ci_provenance: str | None = None,
    timeout_seconds: float = 60,
) -> dict[str, Any]:
    """Export, import, and commit a native agent release."""

    provenance = json.loads(ci_provenance) if ci_provenance else {}
    if not isinstance(provenance, dict):
        raise NativeAgentError("ci-provenance must contain an object")
    spec = load_native_agent(agent_root)
    lifecycle = {"agent_task_get", "agent_task_commit"}.issubset(spec.allowed_tools)
    provenance.update(
        scope_contract="geonemo-agent-scope/v3" if lifecycle else "geonemo-agent-scope/v2",
        image_ref=image_ref,
    )
    if lifecycle:
        provenance["execution_contract"] = "geonemo-agent-execution/v1"
    ci_provenance = json.dumps(provenance, sort_keys=True, separators=(",", ":"))
    with tempfile.TemporaryDirectory(prefix="geonemo-agent-publish-") as temporary:
        archive = Path(temporary) / "agent.tar.gz"
        export_native_agent(
            agent_root,
            archive,
            skills_root=skills_root,
        )
        return import_and_commit_archive(
            archive,
            image_ref,
            services_url=services_url,
            token=token,
            source_repository=source_repository,
            source_revision=source_revision,
            ci_provenance=ci_provenance,
            timeout_seconds=timeout_seconds,
        )


def _value_id(value: dict[str, Any], *paths: tuple[str, ...]) -> str:
    for path in paths:
        current: Any = value
        for key in path:
            current = current.get(key) if isinstance(current, dict) else None
        if isinstance(current, str) and current:
            return current
    raise NativeAgentError("Services response did not contain the expected identifier")


def deploy_candidate(
    release: dict[str, Any],
    *,
    services_url: str,
    project_id: str,
    connection_id: str,
    model_id: str,
    collections: list[str],
    ttl_seconds: int,
    token: str | None,
    wait: bool,
    timeout_seconds: int,
    datasets: list[str] | None = None,
) -> dict[str, Any]:
    """Create an optional candidate deployment and, when requested, wait for readiness."""

    if ttl_seconds < 60 or ttl_seconds > 86400:
        raise NativeAgentError("--ttl-seconds must be between 60 and 86400")
    release_id = _value_id(release, ("id",), ("release_id",), ("release", "id"))
    agent_id = _value_id(release, ("agent_id",), ("agent", "id"))
    headers = _headers(token)
    with httpx.Client(base_url=services_url.rstrip("/"), headers=headers, timeout=60) as client:
        response = client.post(
            f"/v1/agents/{agent_id}/deployments",
            json={
                "release_id": release_id,
                "channel": "candidate",
                "project_id": project_id,
                "connection_id": connection_id,
                "model_id": model_id,
                "collections": collections,
                "datasets": datasets or [],
                "ttl_seconds": ttl_seconds,
            },
        )
        response.raise_for_status()
        deployment = response.json()
        if not isinstance(deployment, dict):
            raise NativeAgentError("Services deployment returned a non-object response")
        if not wait:
            return deployment
        deployment_id = _value_id(deployment, ("id",), ("deployment", "id"))
        deadline = time.monotonic() + timeout_seconds
        while time.monotonic() < deadline:
            response = client.get(f"/v1/deployments/{deployment_id}")
            response.raise_for_status()
            status_value = response.json()
            if not isinstance(status_value, dict):
                raise NativeAgentError("Services deployment status is not an object")
            current = (
                status_value.get("deployment")
                if isinstance(status_value.get("deployment"), dict)
                else status_value
            )
            status = str(current.get("status", "unknown")).lower()
            if status in {"running", "healthy", "ready"}:
                return status_value
            if status in {"failed", "error", "expired", "cancelled"}:
                raise NativeAgentError(f"candidate deployment entered {status}")
            time.sleep(2)
    raise NativeAgentError(
        f"candidate deployment did not become ready within {timeout_seconds}s"
    )


def _package_options(command: argparse.ArgumentParser) -> None:
    command.add_argument("agent_dir", type=Path)
    command.add_argument("--pyproject", type=Path, required=True)
    command.add_argument("--registry", required=True)
    command.add_argument("--revision")
    command.add_argument("--output-root", type=Path)
    command.add_argument("--skills-root", type=Path, default=os.getenv("GEONEMO_SKILLS_ROOT"))
    command.add_argument(
        "--services-client-wheel",
        type=Path,
        default=os.getenv("GEONEMO_SERVICES_CLIENT_WHEEL"),
    )
    command.add_argument("--platform-image", default=os.getenv("GEONEMO_PLATFORM_IMAGE"))
    command.add_argument("--platform")
    command.add_argument(
        "--platform-wheel", type=Path, default=os.getenv("GEONEMO_PLATFORM_WHEEL")
    )
    command.add_argument("--docker-bin", default=os.getenv("GEONEMO_DOCKER_BIN", "docker"))
    command.add_argument(
        "--docker-socket",
        type=Path,
        default=os.getenv("GEONEMO_DOCKER_SOCKET", "/var/run/docker.sock"),
    )
    command.add_argument("--docker-libexec", type=Path)
    command.add_argument("--docker-config", type=Path, default=os.getenv("DOCKER_CONFIG"))


def _run_package(args: argparse.Namespace) -> PackageResult:
    return package_agent(
        args.agent_dir,
        args.pyproject,
        registry=args.registry,
        revision=args.revision,
        output_root=args.output_root,
        skills_root=args.skills_root,
        services_client_wheel=args.services_client_wheel,
        platform_image=args.platform_image,
        platform=args.platform,
        platform_wheel=args.platform_wheel,
        docker_bin=args.docker_bin,
        docker_socket=args.docker_socket,
        docker_libexec=args.docker_libexec,
        docker_config=args.docker_config,
    )


def _package_json(result: PackageResult) -> dict[str, str]:
    return {
        "agent_name": result.agent_name,
        "revision": result.revision,
        "image_tag": result.image_tag,
        "image_ref": result.image_ref,
        "context_root": str(result.context_root),
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="geonemo-agent")
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("new", help="create a native agent definition")
    create.add_argument("directory", type=Path)
    create.add_argument("--name")
    validate = commands.add_parser("validate", help="validate a native agent definition")
    validate.add_argument("agent_dir", type=Path)
    validate.add_argument("--require-packaged-skills", action="store_true")
    inspect = commands.add_parser("inspect", help="print native assignments as JSON")
    inspect.add_argument("agent_dir", type=Path)
    export = commands.add_parser("export", help="write a deterministic native release archive")
    export.add_argument("agent_dir", type=Path)
    export.add_argument("--output", type=Path, required=True)
    export.add_argument("--skills-root", type=Path)
    export.add_argument("--overwrite", action="store_true")
    publish = commands.add_parser("publish", help="import and commit an existing image release")
    publish.add_argument("agent_dir", type=Path)
    publish.add_argument("image_ref")
    publish.add_argument("--services-url", default=os.getenv("GEONEMO_SERVICES_URL"))
    publish.add_argument("--token", default=os.getenv("GEONEMO_SERVICES_TOKEN"))
    publish.add_argument("--skills-root", default=os.getenv("GEONEMO_SKILLS_ROOT"))
    publish.add_argument("--source-repository")
    publish.add_argument("--source-revision")
    publish.add_argument("--ci-provenance")
    publish.add_argument("--timeout-seconds", type=float, default=60)
    package = commands.add_parser("package", help="build and push a native NeMo image")
    _package_options(package)
    release = commands.add_parser(
        "release", help="package, push, import, and optionally deploy an agent"
    )
    _package_options(release)
    release.add_argument("--services-url", default=os.getenv("GEONEMO_SERVICES_URL"))
    release.add_argument("--token", default=os.getenv("GEONEMO_SERVICES_TOKEN"))
    release.add_argument("--source-repository")
    release.add_argument("--source-revision")
    release.add_argument("--ci-provenance")
    release.add_argument("--archive-output", type=Path)
    release.add_argument("--connection-id", default=os.getenv("GEONEMO_CONNECTION_ID"))
    release.add_argument("--model-id", default=os.getenv("GEONEMO_MODEL_ID"))
    release.add_argument("--deploy", action="store_true")
    release.add_argument("--wait", action="store_true")
    release.add_argument("--project-id", default=os.getenv("GEONEMO_GKB_PROJECT_ID"))
    release.add_argument(
        "--collections", default=os.getenv("GEONEMO_OBSERVER_COLLECTIONS", "[]")
    )
    release.add_argument("--datasets", default="[]")
    release.add_argument("--ttl-seconds", type=int, default=28800)
    release.add_argument("--timeout-seconds", type=int, default=300)
    invoke = commands.add_parser("invoke", help="run a hosted agent through GeoNemo Services")
    invoke.add_argument("agent")
    invoke.add_argument("message")
    invoke.add_argument("--services-url", default=os.getenv("GEONEMO_SERVICES_URL"))
    invoke.add_argument("--project-id", default=os.getenv("GEONEMO_GKB_PROJECT_ID"))
    invoke.add_argument("--deployment-id", default=os.getenv("GEONEMO_DEPLOYMENT_ID"))
    invoke.add_argument("--conversation-id", default=os.getenv("GEONEMO_CONVERSATION_ID"))
    invoke.add_argument("--token", default=os.getenv("GEONEMO_SERVICES_TOKEN"))
    invoke.add_argument("--timeout-seconds", type=int, default=300)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "new":
            print(new_native_agent(args.directory, name=args.name))
        elif args.command == "validate":
            definition = load_native_agent(
                args.agent_dir,
                require_packaged_skills=args.require_packaged_skills,
            )
            print(f"valid native agent: {definition.name}")
        elif args.command == "inspect":
            definition = load_native_agent(args.agent_dir)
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
        elif args.command == "export":
            print(
                export_native_agent(
                    args.agent_dir,
                    args.output,
                    overwrite=args.overwrite,
                    skills_root=args.skills_root,
                )
            )
        elif args.command == "publish":
            release = publish_agent(
                args.agent_dir,
                args.image_ref,
                services_url=_required(args.services_url, "--services-url"),
                skills_root=Path(args.skills_root) if args.skills_root else None,
                token=args.token,
                source_repository=args.source_repository,
                source_revision=args.source_revision,
                ci_provenance=args.ci_provenance,
                timeout_seconds=args.timeout_seconds,
            )
            print(json.dumps(release, indent=2, sort_keys=True))
        elif args.command == "package":
            print(json.dumps(_package_json(_run_package(args)), indent=2, sort_keys=True))
        elif args.command == "release":
            if args.deploy or args.wait:
                _required(args.connection_id, "--connection-id")
                _required(args.model_id, "--model-id")
            packaged = _run_package(args)
            archive = args.archive_output or (
                args.pyproject.resolve().parent
                / ".build"
                / "exports"
                / f"{packaged.agent_name}-{packaged.revision}.tar.gz"
            )
            export_native_agent(
                args.agent_dir,
                archive,
                overwrite=True,
                skills_root=args.skills_root,
            )
            committed = import_and_commit_archive(
                archive,
                packaged.image_ref,
                services_url=_required(args.services_url, "--services-url"),
                token=args.token,
                source_repository=args.source_repository,
                source_revision=args.source_revision or packaged.revision,
                ci_provenance=args.ci_provenance,
                timeout_seconds=args.timeout_seconds,
            )
            output: dict[str, Any] = {
                **_package_json(packaged),
                "archive": str(archive.resolve()),
                "release": committed,
            }
            if args.deploy or args.wait:
                output["deployment"] = deploy_candidate(
                    committed,
                    services_url=_required(args.services_url, "--services-url"),
                    project_id=_required(args.project_id, "--project-id"),
                    connection_id=args.connection_id,
                    model_id=args.model_id,
                    collections=parse_collections(args.collections),
                    datasets=parse_collections(args.datasets, name="datasets", maximum=32),
                    ttl_seconds=args.ttl_seconds,
                    token=args.token,
                    wait=args.wait,
                    timeout_seconds=args.timeout_seconds,
                )
            print(json.dumps(output, indent=2, sort_keys=True))
        elif args.command == "invoke":
            invoke_remote(
                services_url=_required(args.services_url, "--services-url"),
                agent_name=args.agent,
                message=args.message,
                project_id=_required(args.project_id, "--project-id"),
                conversation_id=args.conversation_id,
                deployment_id=args.deployment_id,
                token=args.token,
                timeout_seconds=args.timeout_seconds,
            )
        else:
            raise AssertionError("unreachable")
    except (NativeAgentError, ServicesError, httpx.HTTPError) as error:
        print(f"geonemo-agent: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

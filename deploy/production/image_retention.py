#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-local Docker image retention. No service API, pulls, or global prune."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import http.client
import json
import os
import re
import socket
import sys
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import quote

IMAGE_ID = re.compile(r"sha256:[0-9a-f]{64}\Z")
REPOSITORY = re.compile(r"[a-z0-9][a-z0-9.:-]*/[a-z0-9][a-z0-9_./-]*\Z")
SUBMITTER_SERVICES = {
    "agent-controller",
    "vessel-controller",
    "nemo-platform",
    "services-api",
    "services-mcp",
}
MAX_AGE = timedelta(hours=1)


class RetentionError(ValueError):
    """Incomplete evidence or an unsafe operation; fail before deletion."""


def ci_job_running(container):
    """Whether a container is a running GitLab Runner job container, of any project.

    The deployment host runs shared runners, so another project's job may use
    any local image. Never narrow this to one project's jobs.
    """
    labels = container.get("Labels") or {}
    return container.get("State") == "running" and (
        labels.get("com.gitlab.gitlab-runner.managed") == "true"
        or any(name.lstrip("/").startswith("runner-") for name in container.get("Names", []))
    )


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def timestamp(value):
    try:
        result = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if result.tzinfo is None:
            raise ValueError("timezone required")
        return result.astimezone(UTC)
    except (AttributeError, TypeError, ValueError) as exc:
        raise RetentionError("evidence timestamps must include a timezone") from exc


def fresh(document, now):
    created, expires = (
        timestamp(document.get("generated_at")),
        timestamp(document.get("expires_at")),
    )
    if not now - MAX_AGE <= created <= now or not now < expires <= created + MAX_AGE:
        raise RetentionError("protection evidence must be current and expire within one hour")


def repository(reference):
    if not isinstance(reference, str) or reference in {"<none>:<none>", "<none>@<none>"}:
        return None
    if "@" in reference:
        return reference.split("@", 1)[0]
    prefix, separator, suffix = reference.rpartition(":")
    return prefix if separator and "/" not in suffix else reference


def immutable(reference):
    if not isinstance(reference, str) or "@" not in reference:
        raise RetentionError("protected release/configuration/job references must be digest-pinned")
    repo, image_digest = reference.split("@", 1)
    if not REPOSITORY.fullmatch(repo) or not IMAGE_ID.fullmatch(image_digest):
        raise RetentionError("invalid immutable image reference")
    return reference


def validate_policy(policy, now):
    if not isinstance(policy, dict) or policy.get("schema_version") != 1:
        raise RetentionError("protection manifest schema_version must be 1")
    fresh(policy, now)
    for key in ("host", "daemon_id"):
        if not isinstance(policy.get(key), str) or not policy[key]:
            raise RetentionError(f"protection manifest requires {key}")
    scopes = policy.get("repositories")
    if not isinstance(scopes, dict) or not scopes:
        raise RetentionError("explicit owned repositories are required")
    protections = []
    for repo, releases in scopes.items():
        if not REPOSITORY.fullmatch(repo) or ".." in repo or "//" in repo:
            raise RetentionError("ownership must name exact repositories, without patterns")
        if not isinstance(releases, dict):
            raise RetentionError("each repository requires its release protection metadata")
        deployed = immutable(releases.get("deployed"))
        if repository(deployed) != repo:
            raise RetentionError("deployed image must belong to its repository")
        protections.append((deployed, "deployed release"))
        rollback = releases.get("rollback")
        if not isinstance(rollback, list) or len(rollback) != 2:
            raise RetentionError(
                "exactly two validated rollback releases are required per repository"
            )
        for release in rollback:
            if not isinstance(release, dict):
                raise RetentionError("rollback metadata is incomplete")
            ref = immutable(release.get("image"))
            if (
                repository(ref) != repo
                or release.get("validated") is not True
                or not isinstance(release.get("evidence"), str)
                or not release["evidence"].strip()
            ):
                raise RetentionError(
                    "rollback images require validation evidence in their repository"
                )
            protections.append((ref, "validated rollback release"))
    for key in ("configured_images", "pending_jobs"):
        section = policy.get(key)
        if not isinstance(section, dict) or section.get("complete") is not True:
            raise RetentionError(f"{key} requires an explicitly complete inventory")
        if not isinstance(section.get("images"), list):
            raise RetentionError(f"{key}.images must be an explicit list, even when empty")
        for ref in section["images"]:
            protections.append((immutable(ref), key.replace("_", " ")))
    return protections


class UnixConnection(http.client.HTTPConnection):
    def __init__(self, path):
        super().__init__("localhost", timeout=30)
        self.path = path

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.path)


class Docker:
    def __init__(self, path="/var/run/docker.sock"):
        if not os.path.isabs(path) or "://" in path:
            raise RetentionError("Docker access requires an absolute local Unix socket path")
        self.path = path

    def request(self, method, path):
        connection = UnixConnection(self.path)
        try:
            connection.request(method, path)
            response = connection.getresponse()
            body = response.read(16 * 1024 * 1024 + 1)
            if len(body) > 16 * 1024 * 1024:
                raise RetentionError("Docker response exceeds the metadata limit")
            if response.status != 200:
                # Do not echo Docker error bodies, environment, or credentials.
                raise RetentionError(
                    f"Docker {method} {path.split('?')[0]} failed ({response.status})"
                )
            return json.loads(body)
        except (OSError, http.client.HTTPException, json.JSONDecodeError) as exc:
            raise RetentionError(
                "could not read complete metadata from the local Docker daemon"
            ) from exc
        finally:
            connection.close()

    def inventory(self):
        version_document = self.request("GET", "/version")
        if not isinstance(version_document, dict):
            raise RetentionError("local Docker API version is unavailable")
        version = version_document.get("ApiVersion", "")
        if not re.fullmatch(r"1\.[0-9]+", version):
            raise RetentionError("local Docker API version is unavailable")
        prefix = "/v" + version
        info = self.request("GET", prefix + "/info")
        if (
            not isinstance(info, dict)
            or not isinstance(info.get("ID"), str)
            or not info["ID"]
            or not isinstance(info.get("Name"), str)
            or not info["Name"]
            or info["Name"].split(".")[0] != socket.gethostname().split(".")[0]
        ):
            raise RetentionError("Docker daemon must belong to this host")
        usage = self.request("GET", prefix + "/system/df")
        if not isinstance(usage, dict):
            raise RetentionError("Docker image accounting is incomplete")
        images = usage.get("Images")
        if not isinstance(images, list):
            raise RetentionError("Docker image accounting is incomplete")
        containers = self.request("GET", prefix + "/containers/json?all=1")
        if not isinstance(containers, list):
            raise RetentionError("Docker container inventory is incomplete")
        configured = []
        admission = []
        for container in containers:
            if (
                not isinstance(container, dict)
                or not isinstance(container.get("Id"), str)
                or not re.fullmatch(r"[0-9a-f]{64}", container["Id"])
            ):
                raise RetentionError("Docker container identity is incomplete")
            detail = self.request(
                "GET", prefix + "/containers/" + quote(container["Id"], safe="") + "/json"
            )
            if (
                not isinstance(detail, dict)
                or detail.get("Id") != container["Id"]
                or detail.get("Image") != container.get("ImageID")
            ):
                raise RetentionError("container image changed during inventory")
            config = detail.get("Config")
            if not isinstance(config, dict) or "Env" not in config:
                raise RetentionError("container configuration inventory is incomplete")
            environment = config["Env"] or []
            if not isinstance(environment, list):
                raise RetentionError("container configuration inventory is incomplete")
            seen_environment = set()
            for entry in environment:
                if not isinstance(entry, str):
                    raise RetentionError("container configuration inventory is incomplete")
                key, assigned, value = entry.partition("=")
                protects_images_or_admission = key == "GEONEMO_AGENT_ALLOWED_IMAGE_PREFIXES" or (
                    key.startswith(("GEONEMO_", "VESSEL_")) and key.endswith("_IMAGE")
                )
                if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key) or (
                    protects_images_or_admission and key in seen_environment
                ):
                    raise RetentionError("container configuration inventory is incomplete")
                seen_environment.add(key)
                # Docker accepts a bare name to explicitly leave the variable unset.
                if not assigned:
                    continue
                if key.startswith(("GEONEMO_", "VESSEL_")) and key.endswith("_IMAGE") and value:
                    configured.append((value, "container configuration: " + container["Id"]))
            labels = container.get("Labels") or {}
            service = labels.get(
                "com.geonemo.rollout.role", labels.get("com.docker.compose.service")
            )
            if service in SUBMITTER_SERVICES:
                # Only non-secret admission settings are retained. The automatic
                # post-deploy profile must prove its repositories cannot be jobs.
                selected = {}
                for entry in environment:
                    key, assigned, value = entry.partition("=")
                    if not assigned:
                        continue
                    if key == "GEONEMO_AGENT_ALLOWED_IMAGE_PREFIXES" or (
                        key.startswith(("GEONEMO_", "VESSEL_")) and key.endswith("_IMAGE")
                    ):
                        selected[key] = value
                admission.append(
                    {"container_id": container["Id"], "service": service, "environment": selected}
                )
        builds = usage.get("BuildCache")
        if (
            "BuildCache" not in usage
            or (builds is not None and not isinstance(builds, list))
            or any(
                not isinstance(cache, dict) or type(cache.get("InUse")) is not bool
                for cache in builds or []
            )
        ):
            raise RetentionError("Docker build activity inventory is incomplete")
        return {
            "host": info["Name"],
            "daemon_id": info["ID"],
            "images": images,
            "containers": containers,
            "configured": configured,
            "admission": admission,
            "builds_active": any(cache["InUse"] for cache in builds or []),
            "api_prefix": prefix,
        }

    def remove(self, image_id, api_prefix):
        if not IMAGE_ID.fullmatch(image_id):
            raise RetentionError("only full immutable image IDs may be removed")
        return self.request(
            "DELETE",
            api_prefix + "/images/" + quote(image_id, safe="") + "?force=false&noprune=true",
        )


def plan(policy, inventory, now=None):
    now = now or datetime.now(UTC)
    protections = validate_policy(policy, now)
    if inventory.get("host") != policy["host"] or inventory.get("daemon_id") != policy["daemon_id"]:
        raise RetentionError("protection manifest belongs to a different host or Docker daemon")
    images = inventory.get("images")
    containers = inventory.get("containers")
    if not isinstance(images, list) or not isinstance(containers, list):
        raise RetentionError("image/container inventory is incomplete")
    indexed, aliases = {}, {}
    reasons = {}
    for image in images:
        if not isinstance(image, dict):
            raise RetentionError("invalid image metadata")
        image_id = image.get("Id")
        if not isinstance(image_id, str) or not IMAGE_ID.fullmatch(image_id) or image_id in indexed:
            raise RetentionError("invalid or duplicate image ID in Docker inventory")
        if type(image.get("Size")) is not int or image["Size"] < 0:
            raise RetentionError("image size accounting is incomplete")
        tags, digests = image.get("RepoTags"), image.get("RepoDigests")
        if tags is not None and not isinstance(tags, list):
            raise RetentionError("image tag inventory is incomplete")
        if digests is not None and not isinstance(digests, list):
            raise RetentionError("image digest inventory is incomplete")
        refs = [r for r in (tags or []) + (digests or []) if repository(r)]
        if any(not isinstance(ref, str) for ref in (tags or []) + (digests or [])):
            raise RetentionError("invalid image reference inventory")
        indexed[image_id] = {**image, "references": sorted(set(refs))}
        aliases[image_id] = image_id
        for ref in refs:
            if ref in aliases and aliases[ref] != image_id:
                raise RetentionError("ambiguous image alias during inventory")
            aliases[ref] = image_id
        reasons[image_id] = []
        if not refs:
            reasons[image_id].append("unowned: no repository references")
        elif any(repository(ref) not in policy["repositories"] for ref in refs):
            reasons[image_id].append("unowned repository reference or alias")

    def protect(ref, reason):
        image_id = aliases.get(ref)
        if image_id is None:
            raise RetentionError(
                "a protected image reference is missing from local inventory: " + ref
            )
        reasons[image_id].append(reason)

    for ref, reason in protections:
        protect(ref, reason)
    for container in containers:
        if (
            not isinstance(container, dict)
            or not container.get("Id")
            or container.get("ImageID") not in indexed
        ):
            raise RetentionError("container image protection metadata is incomplete")
        protect(container["ImageID"], "existing container: " + container["Id"])
    for ref, reason in inventory.get("configured", []):
        # Only scoped configuration references affect this retention operation.
        if repository(ref) in policy["repositories"]:
            protect(ref, reason)
    protected, candidates = [], []
    for image_id, image in sorted(indexed.items()):
        row = {"image_id": image_id, "references": image["references"], "size_bytes": image["Size"]}
        shared = image.get("SharedSize")
        row["estimated_unique_bytes"] = (
            image["Size"] - shared if type(shared) is int and 0 <= shared <= image["Size"] else None
        )
        if reasons[image_id]:
            protected.append({**row, "reasons": sorted(set(reasons[image_id]))})
        else:
            candidates.append({**row, "reasons": ["owned image outside protected release/job set"]})
    estimates = [row["estimated_unique_bytes"] for row in candidates]
    return {
        "schema_version": 1,
        "mode": "dry-run",
        "host": policy["host"],
        "daemon_id": policy["daemon_id"],
        "manifest_sha256": digest(policy),
        "generated_at": now.isoformat(),
        "protected": protected,
        "candidates": candidates,
        "estimated_unique_bytes": sum(estimates) if all(n is not None for n in estimates) else None,
        "estimate_note": (
            "Unique-layer estimate, not guaranteed filesystem savings; build cache and "
            "other references can retain layers, and candidate-shared layers are excluded."
        ),
    }


def check_maintenance(policy, inventory, now):
    maintenance = policy.get("maintenance")
    if not isinstance(maintenance, dict):
        raise RetentionError("apply requires a coordinated maintenance receipt")
    fresh(maintenance, now)
    for key in ("deployments_paused", "job_submission_paused", "image_writers_paused"):
        if maintenance.get(key) is not True:
            raise RetentionError("apply requires paused deployments, admission, and image writers")
    for key in ("operator", "change_reference"):
        if not isinstance(maintenance.get(key), str) or not maintenance[key].strip():
            raise RetentionError("maintenance receipt requires operator and change reference")
    submitters = maintenance.get("submitter_container_ids")
    if (
        not isinstance(submitters, list)
        or not submitters
        or any(
            not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value)
            for value in submitters
        )
    ):
        raise RetentionError("maintenance must identify stopped submitter container IDs")
    containers = {c["Id"]: c for c in inventory["containers"]}
    for container_id in submitters:
        if container_id not in containers or containers[container_id].get("State") not in {
            "exited",
            "created",
        }:
            raise RetentionError("a maintenance submitter is absent or still running")
    for container in containers.values():
        labels = container.get("Labels") or {}
        service = labels.get("com.geonemo.rollout.role", labels.get("com.docker.compose.service"))
        if service in SUBMITTER_SERVICES and container["Id"] not in submitters:
            raise RetentionError("maintenance receipt omits a service admission/launch container")
        if ci_job_running(container):
            raise RetentionError("CI containers are still running on the maintenance host")
    if inventory.get("builds_active") is not False:
        raise RetentionError("build-cache inventory is incomplete or a build is active")


@contextmanager
def exclusive_lock(path):
    try:
        fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "r+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            yield
    except (OSError, BlockingIOError) as exc:
        raise RetentionError("retention lock is unavailable or another operation owns it") from exc


def apply(policy, reviewed, docker, *, now=None, report=None):
    now = now or (lambda: datetime.now(UTC))
    result = report if report is not None else {}
    result.update({"schema_version": 1, "mode": "apply", "removed": [], "status": "blocked"})
    if (
        not isinstance(reviewed, dict)
        or reviewed.get("schema_version") != 1
        or reviewed.get("mode") != "dry-run"
        or reviewed.get("manifest_sha256") != digest(policy)
        or reviewed.get("host") != policy.get("host")
        or reviewed.get("daemon_id") != policy.get("daemon_id")
    ):
        raise RetentionError(
            "apply requires a reviewed dry-run from this exact protection manifest"
        )
    rows = reviewed.get("candidates")
    if not isinstance(rows, list):
        raise RetentionError("reviewed candidate list is incomplete")
    selected = []
    for row in rows:
        image_id = row.get("image_id") if isinstance(row, dict) else None
        if (
            not isinstance(image_id, str)
            or not IMAGE_ID.fullmatch(image_id)
            or image_id in selected
        ):
            raise RetentionError("reviewed plan contains invalid or duplicate candidate IDs")
        selected.append(image_id)
    # Preflight the entire approved list before any deletion, then recheck before
    # each individual ID. New candidates never expand the reviewed deletion set.
    for image_id in [None, *selected]:
        inventory = docker.inventory()
        instant = now()
        current = plan(policy, inventory, instant)
        check_maintenance(policy, inventory, instant)
        eligible = {row["image_id"]: row for row in current["candidates"]}
        remaining = set(selected) - set(result["removed"])
        if not remaining <= eligible.keys():
            raise RetentionError("a reviewed candidate is absent or has become protected")
        for row in rows:
            if (
                row["image_id"] in remaining
                and row.get("references") != eligible[row["image_id"]]["references"]
            ):
                raise RetentionError("reviewed image aliases changed; create a new dry-run")
        if image_id is not None:
            docker.remove(image_id, inventory["api_prefix"])
            result["removed"].append(image_id)
    result["status"] = "complete"
    return result


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RetentionError("could not read a complete JSON document: " + str(path)) from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--socket", default="/var/run/docker.sock", help="local Unix socket only")
    parser.add_argument("--output", type=Path, help="JSON plan or apply receipt (also printed)")
    parser.add_argument(
        "--apply", action="store_true", help="remove only reviewed eligible image IDs"
    )
    parser.add_argument("--reviewed-plan", type=Path)
    parser.add_argument(
        "--lock-file", type=Path, default=Path("/var/lock/geonemo-image-retention.lock")
    )
    args = parser.parse_args(argv)
    result = {}
    status = 0
    output = None
    try:
        if args.output is not None:
            try:
                # Reserve a new receipt before mutation; never overwrite evidence
                # and fail before deletion if the receipt cannot be persisted.
                fd = os.open(
                    args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600
                )
                output = os.fdopen(fd, "w", encoding="utf-8")
            except OSError as exc:
                raise RetentionError("--output must be a new writable receipt file") from exc
        policy = read_json(args.manifest)
        validate_policy(policy, datetime.now(UTC))
        docker = Docker(args.socket)
        if args.apply:
            if args.reviewed_plan is None:
                raise RetentionError("--apply requires --reviewed-plan")
            with exclusive_lock(args.lock_file):
                apply(policy, read_json(args.reviewed_plan), docker, report=result)
        else:
            if args.reviewed_plan is not None:
                raise RetentionError("--reviewed-plan is only used with --apply")
            result = plan(policy, docker.inventory())
    except RetentionError as exc:
        result.update({"status": "blocked", "error": str(exc)})
        status = 2
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    print(rendered, end="")
    if output is not None:
        try:
            output.write(rendered)
            output.close()
        except OSError:
            print("could not write the retention receipt", file=sys.stderr)
            status = 2
    return status


if __name__ == "__main__":
    raise SystemExit(main())

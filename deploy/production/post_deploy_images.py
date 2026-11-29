#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-local, bounded retention of recorded successful service deployments."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import UTC, datetime
from pathlib import Path

from image_retention import (
    IMAGE_ID,
    MAX_AGE,
    REPOSITORY,
    Docker,
    RetentionError,
    ci_job_running,
    digest,
    exclusive_lock,
    read_json,
    repository,
    timestamp,
)

PROJECT = "geonemo-services-production"
# Stateful images and images used to launch workloads stay on the maintenance
# path. Never widen this set to agent/worker/Platform repositories.
SERVICES = {"services-api": "services", "console": "console"}
# Old receipts included the retired proxy. Read that history without expanding
# the repositories eligible for automatic deletion.
LEGACY_ROLES = frozenset({"services", "console", "litellm"})
KEEP = 3
HISTORY_ROOT = Path("/history")
# The registry this project releases to, from the deployment. Its history has its own
# ledger; an unset or malformed value is refused rather than read as the legacy registry.
RELEASE_REGISTRY_ENV = "GEONEMO_RELEASE_REGISTRY"
# The only refusal post-deploy-images.sh waits out and retries; keep the two in step.
CI_BUSY = "another CI job is running on the deployment host"


def release_registry(environ=None):
    value = (os.environ if environ is None else environ).get(RELEASE_REGISTRY_ENV, "")
    if not REPOSITORY.fullmatch(value):
        raise RetentionError(RELEASE_REGISTRY_ENV + " must name the release registry")
    return value


def history_path_for_registry(registry):
    """Keep legacy deployment evidence intact while starting the new namespace ledger."""
    name = "geonemo-629224-releases.json" if registry == release_registry() else "releases.json"
    return HISTORY_ROOT / name


def validate_history(history, inventory, registry):
    if (
        history.get("schema_version") != 1
        or history.get("host") != inventory["host"]
        or history.get("daemon_id") != inventory["daemon_id"]
        or history.get("registry") != registry
        or not isinstance(history.get("releases"), list)
        or type(history.get("blocked")) is not bool
    ):
        raise RetentionError("deployment history is incomplete or belongs to another daemon")
    timestamp(history["eligible_since"])
    for release in history["releases"]:
        if (
            not isinstance(release, dict)
            or not re.fullmatch(r"[0-9a-f]{40}", release.get("commit", ""))
            or not isinstance(release.get("job_id"), str)
            or not release["job_id"].isdigit()
            or not isinstance(release.get("images"), dict)
            or set(release["images"]) not in (set(SERVICES.values()), LEGACY_ROLES)
        ):
            raise RetentionError("deployment history contains an invalid release")
        timestamp(release["verified_at"])
        for image_id in release["images"].values():
            if not isinstance(image_id, str) or not IMAGE_ID.fullmatch(image_id):
                raise RetentionError("deployment history contains an invalid image ID")


def admission_safe(inventory, repositories):
    admissions = inventory.get("admission")
    if not isinstance(admissions, list) or not admissions:
        raise RetentionError("live job admission configuration is unavailable")
    seen = set()
    for item in admissions:
        environment, service = item["environment"], item["service"]
        seen.add(service)
        # MCP forwards to the versioned API and has no local agent admission
        # policy. Only the API and controller enforce these image prefixes.
        if service in {"services-api", "agent-controller"}:
            try:
                prefixes = json.loads(environment["GEONEMO_AGENT_ALLOWED_IMAGE_PREFIXES"])
            except (KeyError, TypeError, json.JSONDecodeError) as exc:
                raise RetentionError(
                    f"{service} agent admission requires explicit repository prefixes"
                ) from exc
            if not isinstance(prefixes, list) or not prefixes:
                raise RetentionError("unrestricted agent admission prevents automatic cleanup")
            for prefix in prefixes:
                if not isinstance(prefix, str) or not REPOSITORY.fullmatch(prefix.rstrip("/")):
                    raise RetentionError("agent admission repository prefixes are invalid")
                if any(
                    repo == prefix.rstrip("/") or repo.startswith(prefix.rstrip("/") + "/")
                    for repo in repositories
                ):
                    raise RetentionError("a service repository is allowed for agent jobs")
        if service == "nemo-platform":
            for key in ("GEONEMO_NEMO_JOBS_TASK_IMAGE", "GEONEMO_NEMO_JOBS_HELPER_IMAGE"):
                if not environment.get(key):
                    raise RetentionError("Platform job image policy is incomplete")
        for key, value in environment.items():
            if key.endswith("_IMAGE") and value and repository(value.strip()) in repositories:
                raise RetentionError("a service repository is configured as a workload image")
    if not {"services-api", "services-mcp", "agent-controller", "nemo-platform"} <= seen:
        raise RetentionError("production admission containers are missing")


def deployment_images(inventory, registry, commit):
    images = {}
    by_id = {image["Id"]: image for image in inventory["images"]}
    live = any(
        (container.get("Labels") or {}).get("com.geonemo.rollout") == commit
        for container in inventory["containers"]
    )
    for container in inventory["containers"]:
        labels = container.get("Labels") or {}
        if labels.get("com.docker.compose.project") != PROJECT:
            continue
        if live and labels.get("com.geonemo.rollout") != commit:
            continue
        role = SERVICES.get(
            labels.get("com.geonemo.rollout.role", labels.get("com.docker.compose.service"))
        )
        if role is None:
            continue
        image_id = container["ImageID"]
        if (
            role in images
            or container.get("State") != "running"
            or image_id not in by_id
            or f"{registry}/{role}:{commit}" not in (by_id[image_id].get("RepoTags") or [])
        ):
            raise RetentionError("current production images do not match the successful deployment")
        images[role] = image_id
    if set(images) != set(SERVICES.values()):
        raise RetentionError("current production service images are incomplete")
    return images


def store(path, document):
    temporary = path.with_suffix(".pending")
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as output:
        json.dump(document, output, sort_keys=True)
        output.flush()
        os.fsync(output.fileno())
    os.replace(temporary, path)
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def record(path, docker, registry, commit, job_id, now):
    if path.exists():
        history = read_json(path)
        was_blocked = history["blocked"]
        history["blocked"] = True
        store(path, history)
        inventory = docker.inventory()
        validate_history(history, inventory, registry)
    else:
        inventory = docker.inventory()
        history = {
            "schema_version": 1,
            "host": inventory["host"],
            "daemon_id": inventory["daemon_id"],
            "registry": registry,
            "eligible_since": now.isoformat(),
            "blocked": True,
            "releases": [],
        }
        was_blocked = True
    # Persist a barrier before verification. A failed/interrupted recording or
    # an unsafe admission policy resets the eligibility epoch on the next success.
    history["blocked"] = True
    store(path, history)
    repositories = {f"{registry}/{role}" for role in SERVICES.values()}
    admission_safe(inventory, repositories)
    release = {
        "commit": commit,
        "job_id": job_id,
        "verified_at": now.isoformat(),
        "images": deployment_images(inventory, registry, commit),
    }
    if was_blocked:
        history["eligible_since"] = now.isoformat()
    # Retrying the same commit must not consume the two previous release slots.
    history["releases"] = [old for old in history["releases"] if old["commit"] != commit]
    history["releases"].append(release)
    history["blocked"] = False
    store(path, history)
    return {
        "schema_version": 1,
        "host": history["host"],
        "daemon_id": history["daemon_id"],
        "registry": registry,
        "release": release,
        "status": "recorded",
    }


def plan(
    history,
    receipt,
    inventory,
    ci_container_id,
    job_id,
    now,
    *,
    periodic=False,
    retired_releases=(),
):
    registry = receipt.get("registry")
    validate_history(history, inventory, registry)
    release = receipt.get("release")
    if (
        history["blocked"]
        or not history["releases"]
        or receipt.get("schema_version") != 1
        or receipt.get("status") != "recorded"
        or receipt.get("host") != inventory["host"]
        or receipt.get("daemon_id") != inventory["daemon_id"]
        or release != history["releases"][-1]
        or (not periodic and not now - MAX_AGE <= timestamp(release["verified_at"]) <= now)
        or timestamp(release["verified_at"]) > now
        or deployment_images(inventory, registry, release["commit"]) != release["images"]
    ):
        raise RetentionError("successful deployment receipt is stale, superseded, or incomplete")
    repositories = {f"{registry}/{role}" for role in SERVICES.values()}
    admission_safe(inventory, repositories)
    if inventory.get("builds_active") is not False:
        raise RetentionError("an image build is active or build accounting is incomplete")
    for container in inventory["containers"]:
        if ci_job_running(container) and container["Id"] != ci_container_id:
            raise RetentionError(CI_BUSY)
    if ci_container_id not in {c["Id"] for c in inventory["containers"]}:
        raise RetentionError("cleanup CI container identity is unavailable")
    protected = {c["ImageID"] for c in inventory["containers"]}
    for kept in history["releases"][-KEEP:]:
        protected.update(kept["images"].values())
    known = {}
    for old in history["releases"]:
        for role, image_id in old["images"].items():
            known.setdefault(image_id, set()).add(f"{registry}/{role}:{old['commit']}")
    for old in retired_releases:
        if not re.fullmatch(r"[0-9a-f]{40}", old.get("commit", "")) or not set(
            old.get("images", {})
        ) <= set(SERVICES.values()):
            raise RetentionError("retired generation evidence is invalid")
        for role, image_id in old["images"].items():
            if not IMAGE_ID.fullmatch(image_id):
                raise RetentionError("retired generation image identity is invalid")
            known.setdefault(image_id, set()).add(f"{registry}/{role}:{old['commit']}")
    configured = {ref.strip() for ref, _ in inventory["configured"]}
    local_references = {
        ref
        for image in inventory["images"]
        for ref in (image.get("RepoTags") or []) + (image.get("RepoDigests") or [])
    }
    if any(repository(ref) in repositories and ref not in local_references for ref in configured):
        raise RetentionError("a scoped configured image is missing from local inventory")
    candidates = []
    epoch = timestamp(history["eligible_since"]).timestamp()
    for image in inventory["images"]:
        image_id = image["Id"]
        tags = image.get("RepoTags") or []
        digests = image.get("RepoDigests") or []
        refs = sorted(set(tags + digests))
        if (
            image_id in protected
            or image_id not in known
            or len(tags) != 1
            or type(image.get("Created")) is not int
            or image["Created"] < epoch
            or any(tag not in known[image_id] for tag in tags)
            or any(repository(ref) not in repositories for ref in refs)
            or configured.intersection(refs)
            or image_id in configured
        ):
            continue
        candidates.append({"image_id": image_id, "references": refs})
    return sorted(candidates, key=lambda row: row["image_id"])


def clean(
    path,
    receipt,
    docker,
    ci_container_id,
    job_id,
    report,
    now=None,
    *,
    periodic=False,
    retired_releases=(),
):
    now = now or (lambda: datetime.now(UTC))
    history = read_json(path)
    history_hash = digest(history)
    selected = plan(
        history,
        receipt,
        docker.inventory(),
        ci_container_id,
        job_id,
        now(),
        periodic=periodic,
        retired_releases=retired_releases,
    )
    report["candidates"] = selected
    report["retained_deployments"] = min(KEEP, len(history["releases"]))
    for row in selected:
        if digest(read_json(path)) != history_hash:
            raise RetentionError("deployment history changed during cleanup")
        inventory = docker.inventory()
        current = plan(
            history,
            receipt,
            inventory,
            ci_container_id,
            job_id,
            now(),
            periodic=periodic,
            retired_releases=retired_releases,
        )
        if any(
            candidate not in current
            for candidate in selected
            if candidate["image_id"] not in report["removed"]
        ):
            raise RetentionError("a candidate became protected or its aliases changed")
        docker.remove(row["image_id"], inventory["api_prefix"])
        report["removed"].append(row["image_id"])
    report["status"] = "complete"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("record", "clean"))
    parser.add_argument("--history", type=Path)
    parser.add_argument("--registry", required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--ci-container-id")
    args = parser.parse_args(argv)
    report = {"schema_version": 1, "status": "skipped", "removed": []}
    try:
        if args.history is None:
            args.history = history_path_for_registry(args.registry)
        if not REPOSITORY.fullmatch(args.registry) or not re.fullmatch(
            r"[0-9a-f]{40}", args.commit
        ):
            raise RetentionError("cleanup requires an exact registry namespace and commit")
        if not args.job_id.isdigit():
            raise RetentionError("cleanup requires a CI job identity")
        with exclusive_lock(args.history.parent / "retention.lock"):
            docker = Docker()
            if args.mode == "record":
                report = record(
                    args.history, docker, args.registry, args.commit, args.job_id, datetime.now(UTC)
                )
            else:
                receipt = json.load(sys.stdin)
                if (
                    receipt.get("registry") != args.registry
                    or receipt.get("release", {}).get("commit") != args.commit
                ):
                    raise RetentionError("receipt does not belong to this pipeline")
                clean(args.history, receipt, docker, args.ci_container_id, args.job_id, report)
    except (RetentionError, OSError, ValueError, KeyError, TypeError) as exc:
        # Docker errors are redacted by Docker.request; never print raw config.
        report["status"] = "partial" if report["removed"] else "skipped"
        report["reason"] = (
            str(exc) if isinstance(exc, RetentionError) else "incomplete cleanup evidence"
        )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["status"] in {"complete", "recorded"} else 2


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Disposable CI image leases. Run control commands in the daemon-local state volume.

Vendored identically in Services and Agents. No production/release repository prune.
"""

from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import http.client
import json
import os
import re
import socket
import sys
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import quote

SCHEMA = 1
STATE_SCHEMA = 2
PREFIX = "com.geonemo.ci."
HEX = re.compile(r"[0-9a-f]{64}\Z")
ID = re.compile(r"sha256:[0-9a-f]{64}\Z")
REF = re.compile(
    r"[a-z0-9][a-z0-9.:/-]*/(?:ci-cache-(?:review|protected)|ci-cache/(?:review|protected))/"
    r"[a-z0-9-]+:content-[0-9a-f]{64}\Z"
)
TERMINAL = {"success", "failed", "canceled", "skipped"}


class Refusal(ValueError):
    """Missing ownership or protection evidence."""


class UnixConnection(http.client.HTTPConnection):
    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(30)
        self.sock.connect("/var/run/docker.sock")


class Docker:
    def request(self, method, path, *, missing=False):
        connection = UnixConnection("localhost", timeout=30)
        try:
            connection.request(method, path)
            response = connection.getresponse()
            data = response.read(32 * 1024 * 1024 + 1)
            if missing and response.status == 404:
                return None
            if response.status not in {200, 201, 204} or len(data) > 32 * 1024 * 1024:
                raise Refusal(f"Docker metadata/mutation failed ({response.status})")
            return json.loads(data) if data else None
        finally:
            connection.close()

    def inspect_image(self, ref):
        return self.request("GET", f"/images/{quote(ref, safe='')}/json", missing=True)

    def containers(self):
        return self.request("GET", "/containers/json?all=1")

    def image_ids(self):
        return self.request("GET", "/images/json?all=1")

    def remove_image(self, image_id):
        return self.request("DELETE", f"/images/{quote(image_id, safe='')}?force=0&noprune=1")

    def info(self):
        return self.request("GET", "/info")


def image_matches(image, key):
    labels = (image.get("Config") or {}).get("Labels") or {}
    return labels.get(PREFIX + "input") == key and labels.get(PREFIX + "schema") == str(SCHEMA)


def published(image, ref):
    repository = ref.rsplit(":", 1)[0]
    return any(
        r.startswith(repository + "@sha256:") and ID.fullmatch(r.split("@", 1)[1])
        for r in image.get("RepoDigests") or []
    )


def fingerprint(root, paths, arguments):
    """Hash bytes, names, modes, links and all explicit build arguments.

    Missing inputs and external symlinks are rejected, never silently omitted.
    The caller's input list must include every COPY/ADD input and build recipe.
    """
    root = root.resolve()
    records = {}
    for item in paths:
        candidate = root / item
        if not candidate.exists() and not candidate.is_symlink():
            raise Refusal(f"missing build input: {item}")
        files = (
            [candidate, *sorted(candidate.rglob("*"))] if candidate.is_dir() else [candidate]
        )
        for path in files:
            relative = path.relative_to(root).as_posix()
            if path.is_symlink():
                raise Refusal("symlink build inputs require an explicit materialized context")
            elif path.is_file():
                data, kind = path.read_bytes(), "file"
            elif path.is_dir():
                data, kind = b"", "directory"
            else:
                raise Refusal("unsupported build input type")
            records[relative] = [
                kind,
                path.lstat().st_mode & 0o777,
                hashlib.sha256(data).hexdigest(),
            ]
    value = {"schema": SCHEMA, "files": records, "arguments": arguments}
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def identity(project, job):
    if not str(project).isdigit() or not str(job).isdigit():
        raise Refusal("numeric CI project/job identity is required")
    return f"{project}-{job}"


def validate_ref(ref):
    if not REF.fullmatch(ref) or ".." in ref or "//" in ref:
        raise Refusal("only exact content-addressed CI cache references are eligible")
    return ref


def runner_container(docker, project, job):
    matches = []
    for container in docker.containers():
        labels = container.get("Labels") or {}
        if (
            labels.get("com.gitlab.gitlab-runner.job.id") == str(job)
            and labels.get("com.gitlab.gitlab-runner.project.id") == str(project)
            and labels.get("com.gitlab.gitlab-runner.managed") == "true"
            and labels.get("com.gitlab.gitlab-runner.type") == "build"
            and container.get("State") == "running"
        ):
            matches.append(container["Id"])
    if len(matches) != 1:
        raise Refusal("exact running CI build container is required")
    return matches[0]


def builder_stopped(state, docker, owner):
    """Whether a build reservation's owner can no longer finish its build.

    The Docker executor runs a job's script and after_script in one build container, and
    acquire records that container. Once it has stopped or is gone, the owner's script has
    ended (completed, canceled, timed out or lost). An unknown owner is never stopped.
    """
    record = state["jobs"].get(owner)
    if not record or not record.get("container"):
        return False
    return not any(
        c["Id"] == record["container"] and c.get("State") not in {"exited", "dead"}
        for c in docker.containers()
    )


@contextmanager
def state_file(directory, docker):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        file = directory / "leases.json"
        daemon = docker.info()["ID"]
        state = (
            json.loads(file.read_text())
            if file.exists()
            else {
                "schema": STATE_SCHEMA,
                "daemon": daemon,
                "jobs": {},
                "images": {},
                "builders": {},
            }
        )
        if state.get("daemon") != daemon or state.get("schema") not in {1, STATE_SCHEMA}:
            raise Refusal("state schema or Docker daemon identity differs")
        # Advance the state epoch before recording production pins. Older
        # cleanup implementations reject this epoch instead of ignoring pins.
        state["schema"] = STATE_SCHEMA
        releases = state.setdefault("release_images", {})
        for ref, record in state["images"].items():
            if record.get("release_pins") and record.get("image_id"):
                pinned = releases.setdefault(
                    record["image_id"], {"references": [], "cache_references": []}
                )
                pinned["references"] = sorted(
                    set(pinned["references"] + record["release_pins"])
                )
                if ref not in pinned["cache_references"]:
                    pinned["cache_references"].append(ref)
        try:
            yield state
        finally:
            temporary = directory / "leases.tmp"
            temporary.write_text(json.dumps(state, sort_keys=True))
            temporary.replace(file)


def acquire(state, docker, project, job, ref, now):
    validate_ref(ref)
    owner = identity(project, job)
    container = runner_container(docker, project, job)
    record = state["jobs"].setdefault(
        owner,
        {
            "project": str(project),
            "job": str(job),
            "container": container,
            "created": now,
            "refs": [],
            "compose": None,
        },
    )
    if record["container"] != container:
        raise Refusal("job container identity changed")
    if ref not in record["refs"]:
        record["refs"].append(ref)
    state["images"].setdefault(ref, {"last_used": now})["last_used"] = now
    builder = state["builders"].get(ref)
    replaced = None
    if builder and builder != owner:
        if not builder_stopped(state, docker, builder):
            return {"status": "wait", "reference": ref, "builder": builder}
        # Take over only the build reservation. The stopped job keeps its record, refs
        # and resources for its own after_script cleanup or the orphan sweep.
        replaced = builder
    image = docker.inspect_image(ref)
    if image and not image_matches(image, ref.rsplit("content-", 1)[1]):
        raise Refusal("content key collides with an image of unknown provenance")
    if image and not builder and published(image, ref):
        return {"status": "ready", "reference": ref, "image_id": image["Id"]}
    state["builders"][ref] = owner
    if replaced:
        return {"status": "build", "reference": ref, "replaced_builder": replaced}
    return {"status": "build", "reference": ref}


def complete(state, docker, project, job, ref, now):
    validate_ref(ref)
    owner = identity(project, job)
    runner_container(docker, project, job)
    if state["builders"].get(ref) != owner:
        raise Refusal("build reservation belongs to another job")
    image = docker.inspect_image(ref)
    if (
        not image
        or not image_matches(image, ref.rsplit("content-", 1)[1])
        or not published(image, ref)
    ):
        raise Refusal("built image does not match its complete input hash")
    del state["builders"][ref]
    state["images"][ref] = {"last_used": now, "image_id": image["Id"]}
    return {"status": "ready", "reference": ref, "image_id": image["Id"]}


def pin_release(state, docker, project, job, ref, release_reference):
    validate_ref(ref)
    owner = identity(project, job)
    runner_container(docker, project, job)
    if ref not in state["jobs"].get(owner, {}).get("refs", []):
        raise Refusal("release pin requires this job's active image lease")
    if (
        not os.environ.get("CI_DEFAULT_BRANCH")
        or os.environ.get("CI_COMMIT_BRANCH") != os.environ.get("CI_DEFAULT_BRANCH")
        or os.environ.get("CI_COMMIT_REF_PROTECTED") != "true"
    ):
        raise Refusal("release pins require protected default-branch CI")
    image = docker.inspect_image(ref)
    if not image or not image_matches(image, ref.rsplit("content-", 1)[1]):
        raise Refusal("release image provenance is unavailable")
    repository, digest = release_reference.rsplit("@", 1)
    project_prefix = re.split(r"/ci-cache(?:-|/)", ref, maxsplit=1)[0]
    if (
        not repository.startswith(project_prefix + "/")
        or "/ci-cache" in repository
        or not ID.fullmatch(digest)
        or not any(r.endswith("@" + digest) for r in image.get("RepoDigests") or [])
    ):
        raise Refusal("release reference must match the published image in this project")
    # On a shared/unknown daemon, registry-only production aliases are invisible
    # to Docker inspect. Record the pin BEFORE promotion so cleanup cannot evict
    # future workload/configuration/rollback images during the handoff.
    if "com.geonemo.ci-only=true" in (docker.info().get("Labels") or []):
        return {"status": "not-required", "reason": "explicit CI-only daemon"}
    state["images"][ref]["image_id"] = image["Id"]
    pinned = state.setdefault("release_images", {}).setdefault(
        image["Id"], {"references": [], "cache_references": []}
    )
    if release_reference not in pinned["references"]:
        pinned["references"].append(release_reference)
    if ref not in pinned["cache_references"]:
        pinned["cache_references"].append(ref)
    return {"status": "pinned", "release_reference": release_reference}


def register_compose(state, docker, project, job, *, compose=True):
    owner = identity(project, job)
    container = runner_container(docker, project, job)
    record = state["jobs"].setdefault(
        owner,
        {
            "project": str(project),
            "job": str(job),
            "container": container,
            "created": time.time(),
            "refs": [],
            "compose": None,
        },
    )
    if compose:
        if str(project) not in {"435729", "629224"}:
            raise Refusal("only the Services project owns disposable smoke stacks")
        record["compose"] = f"geonemo-services-ci-{job}"
    return {"status": "registered", "owner": owner}


def owned_container(container, stack):
    labels = container.get("Labels") or {}
    return (
        labels.get("com.docker.compose.project") == stack
        or labels.get(PREFIX + "stack") == stack
        or (
            labels.get("nmp.nvidia.com/managed_by") == "jobs-controller"
            and labels.get("nmp.nvidia.com/jobs_controller_instance_id") == stack
        )
    )


def remove_resources(docker, record, receipt):
    stack = record.get("compose")
    if stack and stack != f"geonemo-services-ci-{record['job']}":
        raise Refusal("invalid disposable Compose scope")
    containers = docker.containers()
    # Stop the controller before managed tasks so it cannot recreate them.
    containers.sort(key=lambda c: not any("nemo-platform" in n for n in c.get("Names", [])))
    for container in containers:
        job_owner = identity(record["project"], record["job"])
        labels = container.get("Labels") or {}
        if labels.get(PREFIX + "job") != job_owner and not (
            stack and owned_container(container, stack)
        ):
            continue
        current = docker.request("GET", f"/containers/{container['Id']}/json", missing=True)
        if current is None:
            continue
        labels = current.get("Config", {}).get("Labels") or {}
        if labels.get(PREFIX + "job") != job_owner and not (
            stack and owned_container({"Labels": labels}, stack)
        ):
            raise Refusal("container ownership changed")
        docker.request("DELETE", f"/containers/{container['Id']}?force=1&v=0", missing=True)
        receipt["resources_removed"].append(container["Id"])
    if not stack:
        return
    for network in docker.request("GET", "/networks"):
        if (network.get("Labels") or {}).get("com.docker.compose.project") != stack:
            continue
        current = docker.request("GET", f"/networks/{network['Id']}", missing=True)
        if current is None:
            continue
        # The runner may still be attached to the CI network. Only disconnect
        # this recorded build container; unknown consumers make deletion fail.
        if record["container"] in (current.get("Containers") or {}):
            disconnect(docker, network["Id"], record["container"])
        docker.request("DELETE", f"/networks/{network['Id']}", missing=True)
        receipt["resources_removed"].append(network["Id"])
    volumes = docker.request("GET", "/volumes").get("Volumes") or []
    for volume in volumes:
        if (volume.get("Labels") or {}).get("com.docker.compose.project") != stack:
            continue
        docker.request("DELETE", f"/volumes/{quote(volume['Name'], safe='')}", missing=True)
        receipt["resources_removed"].append(volume["Name"])


def disconnect(docker, network, container):
    connection = UnixConnection("localhost", timeout=30)
    try:
        connection.request(
            "POST",
            f"/networks/{network}/disconnect",
            json.dumps({"Container": container, "Force": True}),
            {"Content-Type": "application/json"},
        )
        response = connection.getresponse()
        response.read()
        if response.status not in {200, 204, 404}:
            raise Refusal("CI runner network disconnect failed")
    finally:
        connection.close()


def release(state, docker, owner, receipt):
    record = state["jobs"].get(owner)
    if not record:
        return
    remove_resources(docker, record, receipt)
    state["builders"] = {ref: who for ref, who in state["builders"].items() if who != owner}
    del state["jobs"][owner]
    receipt["leases_released"].append(owner)


def registered_image(state, docker, ref):
    image = docker.inspect_image(ref)
    if image is None:
        image_id = state["images"][ref].get("image_id")
        if image_id and ID.fullmatch(image_id):
            image = docker.inspect_image(image_id)
    return image


def image_aliases(state, image, ref):
    tags = image.get("RepoTags") or []
    known = (
        {
            name
            for name, record in state["images"].items()
            if record.get("image_id") == image["Id"]
        }
        | {ref}
        | {tag for tag in tags if tag in state["images"]}
    )
    if any(not REF.fullmatch(tag) or tag not in known for tag in tags):
        return None
    if any(name.rsplit("content-", 1)[1] != ref.rsplit("content-", 1)[1] for name in known):
        return None
    repositories = {name.rsplit(":", 1)[0] for name in known}
    if any(
        digest.split("@", 1)[0] not in repositories for digest in image.get("RepoDigests") or []
    ):
        return None
    return known


def image_candidate(state, docker, ref, now, max_age):
    image = registered_image(state, docker, ref)
    if image is None:
        return None, "absent"
    if not image_matches(image, ref.rsplit("content-", 1)[1]):
        return None, "unknown image provenance"
    aliases = image_aliases(state, image, ref)
    if aliases is None:
        return None, "foreign or protected alias"
    if image["Id"] in state.get("release_images", {}) or any(
        state["images"][name].get("release_pins") for name in aliases
    ):
        return None, "published release; maintenance protection required"
    if any(name in state["builders"] for name in aliases) or any(
        aliases.intersection(j["refs"]) for j in state["jobs"].values()
    ):
        return None, "active or unresolved job lease"
    if any(now - state["images"][name]["last_used"] < max_age for name in aliases):
        return None, "warm cache"
    if any(c.get("ImageID") == image["Id"] for c in docker.containers()):
        return None, "existing container"
    labels = (image.get("Config") or {}).get("Labels") or {}
    if any(
        "backup" in k.lower() or "keep" in k.lower() or "protect" in k.lower() for k in labels
    ):
        return None, "explicit protection label"
    return image["Id"], None


def collect(state, docker, now, max_age, receipt, max_bytes=20 * 1024**3, *, apply=True):
    # Distinct image footprints overlap across layers; this is not a reclaim estimate.
    sizes = {}
    for ref in state["images"]:
        validate_ref(ref)
        image = registered_image(state, docker, ref)
        if image:
            sizes[image["Id"]] = image.get("Size", 0)
    pinned_ids = {
        record.get("image_id")
        for record in state["images"].values()
        if record.get("release_pins")
    }
    pinned_ids.update(state.get("release_images", {}))
    total = sum(size for image_id, size in sizes.items() if image_id not in pinned_ids)
    processed = set()
    for ref in sorted(state["images"], key=lambda r: state["images"][r]["last_used"]):
        if ref not in state["images"]:
            continue
        validate_ref(ref)
        age = 0 if total > max_bytes else max_age
        image_id, reason = image_candidate(state, docker, ref, now, age)
        if reason == "absent":
            # Keep pending keys so a canceled build's late image is found next sweep.
            continue
        if reason:
            receipt["retained"].append({"reference": ref, "reason": reason})
            continue
        if image_id in processed:
            continue
        image = registered_image(state, docker, ref)
        aliases = image_aliases(state, image, ref) if image else None
        if aliases is None or image["Id"] != image_id:
            raise Refusal("image protection changed")
        tags = list(image.get("RepoTags") or [])
        if not apply:
            receipt.setdefault("images_planned", []).append(
                {"reference": ref, "image_id": image_id, "aliases": sorted(aliases)}
            )
        else:
            for name in aliases:
                state["images"][name]["image_id"] = image_id
            # Remove only proven CI aliases, individually without force. A new
            # release/backup alias or lease stops the next mutation. The last
            # alias normally removes the image; verify the ID before reporting it.
            for tag in tags:
                current_id, reason = image_candidate(state, docker, ref, now, age)
                if current_id != image_id or reason:
                    raise Refusal("image protection changed")
                docker.remove_image(tag)
                receipt.setdefault("aliases_removed", []).append(tag)
            remaining = docker.inspect_image(image_id)
            if remaining:
                current_id, reason = image_candidate(state, docker, ref, now, age)
                if current_id != image_id or reason:
                    raise Refusal("image protection changed")
                docker.remove_image(image_id)
            if docker.inspect_image(image_id) is not None:
                raise Refusal("image still exists after non-force removal")
            for name in aliases:
                del state["images"][name]
            receipt["images_removed"].append({"reference": ref, "image_id": image_id})
        total -= sizes.get(image_id, 0)
        processed.add(image_id)


def trusted_server():
    """The one GitLab the sweep token may be sent to: a pipeline's, or the host wrapper's."""
    return os.environ.get("CI_SERVER_URL", "").rstrip("/")


def terminal_job(server, project, job, token, now, grace):
    trusted = trusted_server()
    if (
        not trusted.startswith("https://")
        or not server
        or server.rstrip("/") != trusted
        or not token
    ):
        raise Refusal("authenticated HTTPS GitLab evidence is required")
    request = urllib.request.Request(
        f"{server.rstrip('/')}/api/v4/projects/{project}/jobs/{job}",
        headers={"PRIVATE-TOKEN": token},
    )

    # Never follow a redirect carrying the token to a different origin.
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            return None

    opener = urllib.request.build_opener(NoRedirect)
    try:
        with opener.open(request, timeout=15) as response:
            document = json.load(response)
    except (OSError, urllib.error.URLError, json.JSONDecodeError) as exc:
        raise Refusal("GitLab job status unavailable; lease retained") from exc
    from datetime import datetime

    finished = document.get("finished_at")
    if document.get("id") != int(job) or document.get("status") not in TERMINAL or not finished:
        return False
    ended = datetime.fromisoformat(finished.replace("Z", "+00:00")).timestamp()
    return 0 <= grace <= now - ended


def sweep(state, docker, server, token, now, grace, receipt, projects, *, apply=True):
    for owner, record in list(state["jobs"].items()):
        if record["project"] not in projects or now - record["created"] < grace:
            continue
        running = any(
            c["Id"] == record["container"] and c.get("State") not in {"exited", "dead"}
            for c in docker.containers()
        )
        if running:
            receipt["retained"].append({"owner": owner, "reason": "runner still active"})
            continue
        if terminal_job(server, record["project"], record["job"], token, now, grace):
            if apply:
                release(state, docker, owner, receipt)
            else:
                receipt.setdefault("leases_planned", []).append(owner)
                receipt.setdefault("resources_planned", []).extend(
                    c["Id"]
                    for c in docker.containers()
                    if (c.get("Labels") or {}).get(PREFIX + "job") == owner
                    or (record.get("compose") and owned_container(c, record["compose"]))
                )
                state["builders"] = {
                    ref: who for ref, who in state["builders"].items() if who != owner
                }
                del state["jobs"][owner]


def storage(docker):
    try:
        layers = docker.request("GET", "/system/df").get("LayersSize")
        stat = os.statvfs("/state")
        return {
            "docker_layer_bytes": layers,
            "docker_state_filesystem_free_bytes": stat.f_bavail * stat.f_frsize,
        }
    except (Refusal, OSError, KeyError):
        return None


def control(args):
    docker = Docker()
    receipt = {
        "schema": SCHEMA,
        "status": "complete",
        "images_removed": [],
        "resources_removed": [],
        "leases_released": [],
        "retained": [],
    }
    measure = args.action in {"cleanup", "sweep"}
    if measure:
        receipt["storage_before"] = storage(docker)
    try:
        with state_file(Path(args.state), docker) as state:
            now = time.time()
            if args.action == "export":
                return {
                    "schema": SCHEMA,
                    "status": "exported",
                    "daemon": state["daemon"],
                    "generated_at": now,
                    "expires_at": now + 3600,
                    "published_release_pins": state.get("release_images", {}),
                    "active_references": sorted(
                        {ref for record in state["jobs"].values() for ref in record["refs"]}
                    ),
                }
            if args.action == "sweep" and not args.apply:
                state = copy.deepcopy(state)
                receipt["status"] = "preview"
            if args.action in {
                "acquire",
                "complete",
                "pin-release",
                "begin",
                "register",
                "cleanup",
            }:
                identity(args.project, args.job)
            if args.action == "acquire":
                return acquire(state, docker, args.project, args.job, args.reference, now)
            if args.action == "complete":
                return complete(state, docker, args.project, args.job, args.reference, now)
            if args.action == "pin-release":
                return pin_release(
                    state,
                    docker,
                    args.project,
                    args.job,
                    args.reference,
                    args.release_reference,
                )
            if args.action in {"begin", "register"}:
                return register_compose(
                    state, docker, args.project, args.job, compose=args.action == "register"
                )
            if args.action == "cleanup":
                runner_container(docker, args.project, args.job)
                release(state, docker, identity(args.project, args.job), receipt)
            elif args.action == "sweep":
                sweep(
                    state,
                    docker,
                    args.server,
                    os.environ.get("GEONEMO_CI_SWEEP_TOKEN", ""),
                    now,
                    args.grace,
                    receipt,
                    args.projects.split(","),
                    apply=args.apply,
                )
            collect(
                state,
                docker,
                now,
                args.max_age,
                receipt,
                args.max_bytes,
                apply=args.action != "sweep" or args.apply,
            )
    except (
        ValueError,
        OSError,
        KeyError,
        TypeError,
        AttributeError,
        http.client.HTTPException,
    ) as exc:
        receipt["status"] = (
            "partial"
            if receipt["images_removed"]
            or receipt["resources_removed"]
            or receipt.get("aliases_removed")
            else "skipped"
        )
        receipt["reason"] = (
            str(exc) if isinstance(exc, Refusal) else "incomplete daemon-local evidence"
        )
    if measure:
        receipt["storage_after"] = storage(docker)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=[
            "fingerprint",
            "acquire",
            "complete",
            "pin-release",
            "begin",
            "register",
            "cleanup",
            "export",
            "sweep",
        ],
    )
    parser.add_argument("--root", default=".")
    parser.add_argument("--input", action="append", default=[])
    parser.add_argument("--argument", action="append", default=[])
    parser.add_argument("--state", default="/state")
    parser.add_argument("--project", default=os.environ.get("CI_PROJECT_ID"))
    parser.add_argument("--job", default=os.environ.get("CI_JOB_ID"))
    parser.add_argument("--reference")
    parser.add_argument("--release-reference")
    parser.add_argument("--server", default=os.environ.get("CI_SERVER_URL", ""))
    parser.add_argument("--projects", default="439125,435729,629224")
    parser.add_argument("--grace", type=int, default=3600)
    parser.add_argument(
        "--apply", action="store_true", help="apply orphan sweep; default is preview"
    )
    parser.add_argument("--max-age", type=int, default=86400)
    parser.add_argument("--max-bytes", type=int, default=20 * 1024**3)
    args = parser.parse_args()
    if args.max_age < 0 or args.grace < 3600 or args.max_bytes < 0:
        parser.error("cache limits must be nonnegative; orphan grace must be at least one hour")
    if args.action == "fingerprint":
        if not args.input:
            parser.error("at least one complete build input is required")
        print(fingerprint(Path(args.root), args.input, args.argument))
        return 0
    result = control(args)
    print(json.dumps(result, sort_keys=True))
    return 1 if result["status"] in {"partial", "skipped"} else 0


if __name__ == "__main__":
    sys.exit(main())

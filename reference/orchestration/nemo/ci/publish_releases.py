# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Publish the exact checked archives; keep durable runtime ownership in Services."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tarfile
from pathlib import Path

import httpx
import yaml

from ci.sync_agent_catalog import sync_catalog
from ci.validate_agent_catalog import agent_roots, load_catalogs
from geonemo_agents.cli import IMAGE_DIGEST, import_and_commit_archive
from geonemo_agents.native import _export_files, load_native_agent


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def archive_entry(root: Path, key: str, revision: str) -> dict:
    release = root / ".build/releases" / key
    marker = release / "SOURCE_REVISION"
    if not marker.is_file() or marker.is_symlink() or marker.read_text() != f"{revision}\n":
        raise ValueError("release archive must bind the requested source revision")
    spec = load_native_agent(release, require_packaged_skills=True)
    archive = root / ".build/exports" / f"{key}-runtime.tar.gz"
    expected = {str(name): data for name, data in _export_files(spec, None)}
    with tarfile.open(archive, "r:gz") as bundle:
        actual = {}
        for member in bundle:
            if member.isdir():
                continue
            if not member.isfile() or member.name in actual or member.name not in expected:
                raise ValueError(f"unexpected archive entry for {key}: {member.name}")
            if member.size != len(expected[member.name]):
                raise ValueError(f"archive content differs from release tree: {key}")
            actual[member.name] = bundle.extractfile(member).read()
    if actual != expected or "src/sitecustomize.py" not in actual:
        raise ValueError(f"archive content differs from runtime-bearing release tree: {key}")
    lifecycle = {"agent_task_get", "agent_task_commit"}.issubset(spec.allowed_tools)
    return {
        "key": key,
        "agent_name": spec.name,
        "archive_path": str(archive.relative_to(root)),
        "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "scope_contract": f"geonemo-agent-scope/v{3 if lifecycle else 2}",
        **({"execution_contract": "geonemo-agent-execution/v1"} if lifecycle else {}),
    }


def prepare(root: Path, revision: str) -> dict:
    paths = (root / ".build/agent-paths.txt").read_text().splitlines()
    entries = [archive_entry(root, Path(path).parent.name, revision) for path in paths]
    if not entries or len({e["agent_name"] for e in entries}) != len(entries):
        raise ValueError("release set must contain distinct native agents")
    manifest = {"source_revision": revision, "agents": entries}
    write_json(root / ".build/exports/manifest.json", manifest)
    # The agent roots' catalogs, merged beside the archives for the Services runtime
    # archive check, which reads the complete catalog from one file.
    catalog = load_catalogs(agent_roots(root))
    (root / ".build/exports/catalog.yaml").write_text(
        yaml.safe_dump(
            {"schema_version": 1, "agents": [catalog[name] for name in sorted(catalog)]},
            sort_keys=False,
        )
    )
    return manifest


def checked_inputs(root: Path, revision: str) -> list[dict]:
    manifest = json.loads((root / ".build/exports/manifest.json").read_text())
    if manifest["source_revision"] != revision:
        raise ValueError("release manifest belongs to another source revision")
    paths = (root / ".build/agent-paths.txt").read_text().splitlines()
    expected_keys = {Path(path).parent.name for path in paths}
    images = {}
    for line in (root / ".build/package-results/images.tsv").read_text().splitlines():
        key, name, image = line.split("\t")
        if key in images or IMAGE_DIGEST.fullmatch(image) is None:
            raise ValueError("duplicate agent or invalid immutable image reference")
        images[key] = (name, image)
    entries = manifest["agents"]
    if (
        not expected_keys
        or set(images) != expected_keys
        or {e["key"] for e in entries} != expected_keys
        or len(entries) != len(expected_keys)
    ):
        raise ValueError(
            "release archives and packaged images must cover every discovered agent"
        )
    checked = []
    for entry in entries:
        if entry != archive_entry(root, entry["key"], revision):
            raise ValueError(f"checked archive changed: {entry['key']}")
        name, image = images[entry["key"]]
        if name != entry["agent_name"]:
            raise ValueError("packaged image agent name differs from checked native definition")
        checked.append({**entry, "image_ref": image, "status": "pending"})
    catalog = load_catalogs(agent_roots(root))
    if set(catalog) != {entry["agent_name"] for entry in checked}:
        raise ValueError("catalog must cover the checked release set")
    return checked


def current_revision(environment: dict[str, str]) -> str:
    """Read Git's ref advertisement; GitLab 17 job tokens cannot use branch APIs."""
    response = httpx.get(
        environment["CI_PROJECT_URL"].rstrip("/") + ".git/info/refs",
        params={"service": "git-upload-pack"},
        auth=("gitlab-ci-token", environment["CI_JOB_TOKEN"]),
        timeout=30,
    )
    response.raise_for_status()
    data, offset = response.content, 0
    target = ("refs/heads/" + environment["CI_DEFAULT_BRANCH"]).encode()
    while offset < len(data):
        length = int(data[offset : offset + 4], 16)
        offset += 4
        if length == 0:
            continue
        if length < 4 or offset + length - 4 > len(data):
            raise ValueError("invalid Git ref advertisement")
        packet = data[offset : offset + length - 4]
        offset += length - 4
        fields = packet.split(b"\0", 1)[0].strip().split(b" ", 1)
        if len(fields) == 2 and fields[1] == target:
            revision = fields[0].decode("ascii")
            if len(revision) == 40 and all(c in "0123456789abcdef" for c in revision):
                return revision
    raise ValueError("default branch head could not be established")


def publish(root: Path, environment: dict[str, str]) -> dict:
    output = root / ".build/package-results/releases.json"
    revision = environment["CI_COMMIT_SHA"]
    result = {"source_revision": revision, "status": "preflight", "agents": []}
    write_json(output, result)
    try:
        if (
            environment.get("CI_COMMIT_BRANCH") != environment.get("CI_DEFAULT_BRANCH")
            or not environment.get("CI_DEFAULT_BRANCH")
            or environment.get("CI_COMMIT_REF_PROTECTED") != "true"
        ):
            raise ValueError("publication requires protected default-branch CI")
        if not environment.get("GEONEMO_PROTECTED_CI_TOKEN"):
            raise ValueError("protected catalog CI token is required")
        result["agents"] = checked_inputs(root, revision)
        # Check once while holding the production resource group, before any Services mutation.
        if current_revision(environment) != revision:
            result["status"] = "superseded"
            return result
        result["status"] = "publishing"
        for entry in result["agents"]:
            provenance = {
                "pipeline_url": environment["CI_PIPELINE_URL"],
                "pipeline_id": environment["CI_PIPELINE_ID"],
                "job_url": environment["CI_JOB_URL"],
                "image_ref": entry["image_ref"],
                "scope_contract": entry["scope_contract"],
                **(
                    {"execution_contract": entry["execution_contract"]}
                    if "execution_contract" in entry
                    else {}
                ),
            }
            entry["status"] = "publishing"
            write_json(output, result)
            committed = import_and_commit_archive(
                root / entry["archive_path"],
                entry["image_ref"],
                services_url=environment["GEONEMO_SERVICES_URL"],
                token=environment.get("GEONEMO_SERVICES_TOKEN"),
                source_repository=environment["CI_PROJECT_URL"],
                source_revision=revision,
                ci_provenance=json.dumps(provenance, separators=(",", ":")),
            )
            if (
                not committed.get("id")
                or committed.get("image_ref") != entry["image_ref"]
                or committed.get("source_revision") != revision
            ):
                raise ValueError(
                    "committed release does not match the requested image and revision"
                )
            entry.update(status="committed", release_id=committed["id"])
            write_json(output, result)
        synchronized = sync_catalog(
            services_url=environment["GEONEMO_SERVICES_URL"],
            roots=agent_roots(root),
            source_revision=revision,
            ci_token=environment["GEONEMO_PROTECTED_CI_TOKEN"],
            ci_ref=environment["CI_COMMIT_REF_NAME"],
            ci_protected=environment["CI_COMMIT_REF_PROTECTED"],
        )
        expected = {e["agent_name"] for e in result["agents"]}
        if (
            synchronized.get("source_revision") != revision
            or {e["name"] for e in synchronized.get("items", [])} != expected
        ):
            raise ValueError(
                "catalog synchronization did not acknowledge the complete release set"
            )
        result.update(status="complete", catalog_status="synchronized")
        return result
    except Exception:
        # Persist receipts, not exception text or credentials from a remote response.
        result["status"] = "failed"
        raise
    finally:
        write_json(output, result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", nargs="?", choices=["prepare", "publish", "check-head"], default="publish"
    )
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.root.resolve(), os.environ["CI_COMMIT_SHA"])
    elif args.command == "check-head":
        print(current_revision(dict(os.environ)))
    else:
        result = publish(args.root.resolve(), dict(os.environ))
        print(
            json.dumps(
                {"status": result["status"], "source_revision": result["source_revision"]}
            )
        )


if __name__ == "__main__":
    main()

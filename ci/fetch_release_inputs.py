# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fetch immutable build inputs; never call running GeoNeMo services.

Use --from-checkout to read the locked revisions from this clone's own Git history, which
needs no GitLab access; --glab for a developer's authenticated GitLab CLI; or CI_JOB_TOKEN
in CI. --glab and CI read the GitLab host and project from CI_SERVER_HOST, CI_PROJECT_PATH
and CI_PROJECT_ID, which a pipeline sets; set them yourself for --glab.
Source archives are expanded without Git history and carry an explicit REVISION.
"""

from __future__ import annotations

import argparse
import ast
import base64
import hashlib
import io
import os
import subprocess
import sys
import tarfile
import tempfile
import tomllib
from pathlib import Path
from urllib.request import HTTPRedirectHandler, Request, build_opener

ROOT = Path(__file__).resolve().parents[1]
# The agents component (the reference orchestration's NeMo runtime and agent SDK).
NEMO = ROOT / "reference/orchestration/nemo"
# The GitLab this pipeline runs on, and this project there. A pipeline sets all three; to
# fetch with --glab outside one, set the same variables first.
HOST = os.environ.get("CI_SERVER_HOST", "")
PROJECT_PATH = os.environ.get("CI_PROJECT_PATH", "")
PROJECT_ID = os.environ.get("CI_PROJECT_ID", "")
MAX_BYTES = 64 * 1024 * 1024
# The build front end and backend CI installs for its locked-source client build
# (ci/pipelines/nemo.yml, nemo:download_services_client).
CLIENT_BUILD_REQUIREMENTS = ("build==1.5.0", "hatchling==1.32.4")
CLIENT_SOURCE = "services/client/"


class NoRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _required(name: str, value: str) -> str:
    if not value:
        raise LookupError(f"{name} is not set: it names the GitLab the release inputs are on")
    return value


def fetch(endpoint: str, *, glab: bool) -> bytes:
    _required("CI_SERVER_HOST", HOST)
    if glab:
        data = subprocess.check_output(["glab", "api", "--hostname", HOST, endpoint], timeout=120)
        # Some glab releases print GitLab's JSON error body and still exit 0.
        if data.lstrip().startswith(b'{"message"'):
            raise LookupError(f"GitLab refused {endpoint}: {data[:200].decode(errors='replace')}")
    else:
        token = os.environ["CI_JOB_TOKEN"]
        request = Request(f"https://{HOST}/api/v4/{endpoint}", headers={"JOB-TOKEN": token})
        with build_opener(NoRedirects()).open(request, timeout=60) as response:
            data = response.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError("release input exceeds the download limit")
    return data


def checkout_source(revision: str) -> bytes:
    """Archive a locked revision from this clone's own objects; the commit SHA pins it."""
    found = subprocess.run(
        ["git", "-C", str(ROOT), "cat-file", "-e", f"{revision}^{{commit}}"],
        capture_output=True,
        timeout=60,
    )
    if found.returncode != 0:
        raise LookupError(
            f"revision {revision} is not in this clone; fetch the full history "
            "(git fetch --unshallow) or use --glab"
        )
    data = subprocess.check_output(
        ["git", "-C", str(ROOT), "archive", "--format=tar.gz", "--prefix=source/", revision],
        timeout=120,
    )
    if len(data) > MAX_BYTES:
        raise ValueError("release input exceeds the download limit")
    return data


def fetch_source(revision: str, *, glab: bool, checkout: bool = False) -> bytes:
    if len(revision) != 40 or any(char not in "0123456789abcdef" for char in revision):
        raise ValueError("Skills source must use a full lowercase commit SHA")
    if checkout:
        return checkout_source(revision)
    if glab:
        project = _required("CI_PROJECT_ID", PROJECT_ID)
        return fetch(f"projects/{project}/repository/archive.tar.gz?sha={revision}", glab=True)
    # GitLab 17.7 job tokens support Git fetch, not arbitrary repository API endpoints.
    # Supply authentication in process-local config, never URLs, argv, or a checked-in file.
    token = os.environ["CI_JOB_TOKEN"]
    _required("CI_SERVER_HOST", HOST)
    _required("CI_PROJECT_PATH", PROJECT_PATH)
    authorization = base64.b64encode(f"gitlab-ci-token:{token}".encode()).decode()
    environment = {
        **os.environ,
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_CONFIG_COUNT": "3",
        "GIT_CONFIG_KEY_0": f"http.https://{HOST}/.extraheader",
        "GIT_CONFIG_VALUE_0": f"Authorization: Basic {authorization}",
        "GIT_CONFIG_KEY_1": "http.followRedirects",
        "GIT_CONFIG_VALUE_1": "false",
        "GIT_CONFIG_KEY_2": "credential.helper",
        "GIT_CONFIG_VALUE_2": "",
    }
    with tempfile.TemporaryDirectory(prefix="geonemo-skills-input-") as temporary:

        def git(*arguments: str) -> bytes:
            return subprocess.check_output(
                ["git", "-C", temporary, *arguments], env=environment, timeout=120
            )

        git("init", "--quiet")
        git(
            "remote",
            "add",
            "origin",
            f"https://{HOST}/{PROJECT_PATH}.git",
        )
        git("fetch", "--quiet", "--depth=1", "--no-tags", "origin", revision)
        if git("rev-parse", "FETCH_HEAD").decode().strip() != revision:
            raise ValueError("Skills source differs from the reviewed revision")
        return git("archive", "--format=tar.gz", "--prefix=source/", "FETCH_HEAD")


def source_tree(data: bytes, target: Path, revision: str, *, component: str | None = None) -> None:
    if target.exists():
        raise ValueError(f"refusing to overwrite existing release input: {target}")
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        members = archive.getmembers()
        if not members:
            raise ValueError("release source archive is empty")
        prefix = members[0].name.split("/")[0] + "/"
        if component is not None:
            if component != "skills":
                raise ValueError("only the reviewed Skills component may be selected")
            prefix += "skills/"
        files = []
        size = 0
        for member in members:
            if member.name.rstrip("/") == prefix.rstrip("/"):
                continue
            if not member.name.startswith(prefix):
                if component is not None:
                    continue
                raise ValueError("release source archive has an unexpected entry")
            if not (member.isfile() or member.isdir()):
                raise ValueError("release source archive has an unexpected entry")
            size += member.size
            if size > MAX_BYTES:
                raise ValueError("release source exceeds the expanded size limit")
            member.name = member.name.removeprefix(prefix)
            files.append(member)
        if component is not None and not any(
            member.name.startswith("skills/") and member.isfile() for member in files
        ):
            raise ValueError("release source archive has no Skills component")
        target.mkdir(parents=True)
        archive.extractall(target, members=files, filter="data")
    (target / "REVISION").write_text(revision + "\n")


def client_source(data: bytes, target: Path) -> Path:
    """Expand only the Services client package from a locked source archive."""
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        members = archive.getmembers()
        if not members:
            raise ValueError("client source archive is empty")
        prefix = members[0].name.split("/")[0] + "/" + CLIENT_SOURCE
        files = []
        size = 0
        for member in members:
            if not member.name.startswith(prefix):
                continue
            if not (member.isfile() or member.isdir()):
                raise ValueError("client source archive has an unexpected entry")
            size += member.size
            if size > MAX_BYTES:
                raise ValueError("client source exceeds the expanded size limit")
            member.name = "client/" + member.name.removeprefix(prefix)
            files.append(member)
        if not any(member.name == "client/pyproject.toml" for member in files):
            raise ValueError("client source archive has no Services client package")
        archive.extractall(target, members=files, filter="data")
    return target / "client"


def build_locked_client(
    lock: dict, *, glab: bool, checkout: bool = False, runner=subprocess.run
) -> bytes:
    """Rebuild the client wheel from its locked revision, as CI's review jobs do."""
    revision = lock["services_client_revision"]
    epoch = lock["services_client_source_date_epoch"]
    if type(epoch) is not int or epoch <= 0:
        raise ValueError("locked client build requires the locked reproducible epoch")
    name = f"geonemo_services_client-{lock['services_client_version']}-py3-none-any.whl"
    with tempfile.TemporaryDirectory(prefix="geonemo-client-input-") as temporary:
        work = Path(temporary)
        archive = fetch_source(revision, glab=glab, checkout=checkout)
        source = client_source(archive, work / "source")
        project = tomllib.loads((source / "pyproject.toml").read_text())["project"]
        if project["version"] != lock["services_client_version"]:
            raise ValueError("locked client source differs from the reviewed version")
        environment = work / "build-env"
        python = environment / "bin" / "python"
        runner([sys.executable, "-m", "venv", str(environment)], check=True)
        runner(
            [str(python), "-m", "pip", "install", "--quiet", *CLIENT_BUILD_REQUIREMENTS],
            check=True,
        )
        output = work / "dist"
        runner(
            # Without isolation, so the pinned backend (not the newest) writes the metadata.
            [str(python), "-m", "build", "--no-isolation", "--wheel", "--outdir", str(output)]
            + [str(source)],
            check=True,
            env={**os.environ, "SOURCE_DATE_EPOCH": str(epoch)},
        )
        return (output / name).read_bytes()


def services_client(lock: dict, *, glab: bool, checkout: bool = False) -> bytes:
    """Return the reviewed client bytes: the published artifact, else the locked source build.

    From a checkout, only the locked source build: the artifact is on GitLab.
    """
    # A package path on this pipeline's GitLab; fetch() refuses to run without one named.
    endpoint = lock["services_client_package"]
    if not endpoint.startswith("projects/") or "?" in endpoint or ".." in endpoint:
        raise ValueError("client artifact must be a package path on the pipeline's GitLab")
    if checkout:
        data = build_locked_client(lock, glab=False, checkout=True)
        if hashlib.sha256(data).hexdigest() != lock["services_client_sha256"]:
            raise ValueError("Services client wheel differs from the reviewed lock")
        return data
    try:
        data = fetch(endpoint, glab=glab)
    except (LookupError, OSError, subprocess.CalledProcessError) as exc:
        print(
            f"Published client artifact unavailable ({exc}); building the locked source", flush=True
        )
    else:
        if hashlib.sha256(data).hexdigest() == lock["services_client_sha256"]:
            return data
        print(
            "Published client artifact differs from the lock; building the locked source",
            flush=True,
        )
    data = build_locked_client(lock, glab=glab)
    if hashlib.sha256(data).hexdigest() != lock["services_client_sha256"]:
        raise ValueError("Services client wheel differs from the reviewed lock")
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--glab", action="store_true")
    source.add_argument("--from-checkout", action="store_true")
    args = parser.parse_args()
    lock = tomllib.loads((NEMO / "nvidia-platform.lock.toml").read_text())
    service_check = (ROOT / "ci/server/check_skills_release.py").read_text()
    # Read the existing authority rather than changing a release to match Skills main.
    assignments = {
        node.targets[0].id: ast.literal_eval(node.value)
        for node in ast.parse(service_check).body
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
    }
    inputs = [
        ("artifacts/skills-source", assignments["SOURCE_REVISION"]),
        ("reference/orchestration/nemo/.build/skills-source", lock["skills_revision"]),
    ]
    if (NEMO / "skills.commit").read_text().strip() != lock["skills_revision"]:
        raise ValueError("Agents skill pins disagree")
    for relative, _ in inputs:
        if (ROOT / relative).exists():
            raise ValueError(f"refusing to overwrite existing release input: {relative}")
    # Check the client first, so a failure leaves no partial inputs that block a rerun.
    checkout = args.from_checkout
    client = services_client(lock, glab=args.glab, checkout=checkout)
    for relative, revision in inputs:
        data = fetch_source(revision, glab=args.glab, checkout=checkout)
        source_tree(data, ROOT / relative, revision, component="skills")
        print(f"Prepared {relative} at {revision}")
    wheel = ROOT / (
        "reference/orchestration/nemo/.build/vendor/geonemo_services_client-"
        + lock["services_client_version"]
        + "-py3-none-any.whl"
    )
    wheel.parent.mkdir(parents=True, exist_ok=True)
    wheel.write_bytes(client)
    print("Prepared checksummed Agents client wheel")


if __name__ == "__main__":
    main()

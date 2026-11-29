#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare checked client bytes: locked validation source or published artifact."""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

MAX_WHEEL_BYTES = 16 * 1024 * 1024


class NoRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # A package endpoint may not forward the private CI credential elsewhere.
        return None


def download(lock, wheel: Path, *, token: str, server_host: str, opener=None):
    url = f"https://{server_host}/api/v4/{lock['services_client_package']}"
    parsed = urlsplit(url)
    revision = lock["services_client_revision"]
    name = "geonemo_services_client-0.3.0-py3-none-any.whl"
    digest = lock["services_client_sha256"]
    expected_path = (
        r"/api/v4/projects/[0-9]+/packages/generic/geonemo-services-client/"
        + "(?:"
        + re.escape(revision)
        + "|sha256-"
        + re.escape(digest)
        + ")"
        + "/"
        + re.escape(name)
    )
    if (
        re.fullmatch(r"[0-9a-f]{40}", revision) is None
        or re.fullmatch(r"[0-9a-f]{64}", digest) is None
        or re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9.-]*[A-Za-z0-9])?", server_host) is None
        or parsed.scheme != "https"
        or parsed.hostname != server_host.lower()
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
        or re.fullmatch(expected_path, parsed.path) is None
        or wheel.name != name
        or not token
    ):
        raise ValueError(
            "Services artifact must use the source-addressed or checksum-addressed "
            "CI server package endpoint"
        )
    opener = opener or build_opener(NoRedirects())
    request = Request(url, headers={"JOB-TOKEN": token})
    with opener.open(request, timeout=60) as response:
        data = response.read(MAX_WHEEL_BYTES + 1)
    _write_verified(lock, wheel, data)


def _write_verified(lock, wheel, data):
    if len(data) > MAX_WHEEL_BYTES:
        raise ValueError("Services client wheel exceeds the artifact limit")
    if hashlib.sha256(data).hexdigest() != lock["services_client_sha256"]:
        raise ValueError("Services client artifact digest does not match the reviewed lock")
    wheel.parent.mkdir(parents=True, exist_ok=True)
    temporary = wheel.with_suffix(".download")
    try:
        temporary.write_bytes(data)
        temporary.replace(wheel)
    finally:
        temporary.unlink(missing_ok=True)


def build_locked_source(lock, wheel: Path, source: Path, *, environment, runner=subprocess.run):
    """Build checked dependency bytes for MR or protected default-branch validation."""
    default_branch = environment.get("CI_DEFAULT_BRANCH", "")
    branch = environment.get("CI_COMMIT_BRANCH", "")
    review = (
        environment.get("CI_PIPELINE_SOURCE") == "merge_request_event"
        and re.fullmatch(r"[0-9]+", environment.get("CI_MERGE_REQUEST_IID", "")) is not None
        and (not default_branch or branch != default_branch)
    )
    protected_default = (
        environment.get("CI_PIPELINE_SOURCE") != "merge_request_event"
        and bool(default_branch)
        and branch == default_branch
        and environment.get("CI_COMMIT_REF_PROTECTED") == "true"
        and not environment.get("CI_MERGE_REQUEST_IID")
    )
    if environment.get("CI_COMMIT_TAG") or not (review or protected_default):
        raise ValueError("locked source builds require MR or protected default-branch CI")
    revision = lock["services_client_revision"]
    if (
        re.fullmatch(r"[0-9a-f]{40}", revision) is None
        or (source.parent / "REVISION").read_text().strip() != revision
        or wheel.name != "geonemo_services_client-0.3.0-py3-none-any.whl"
        or tomllib.loads((source / "pyproject.toml").read_text())["project"]["version"]
        != lock["services_client_version"]
    ):
        raise ValueError("locked source differs from the immutable client lock")
    epoch = lock["services_client_source_date_epoch"]
    if type(epoch) is not int or epoch <= 0:
        raise ValueError("locked build requires the locked reproducible epoch")
    with tempfile.TemporaryDirectory(prefix="services-client-locked-") as output:
        runner(
            # CI installs the reviewed build/backend versions. An isolated build
            # would fetch a newer backend and change the locked wheel metadata.
            [
                sys.executable,
                "-m",
                "build",
                "--no-isolation",
                "--wheel",
                "--outdir",
                output,
                str(source),
            ],
            check=True,
            env={**environment, "SOURCE_DATE_EPOCH": str(epoch)},
        )
        _write_verified(lock, wheel, (Path(output) / wheel.name).read_bytes())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--locked-source", type=Path)
    parser.add_argument("--repository-root", type=Path, default=Path(__file__).parents[1])
    args = parser.parse_args()
    lock = tomllib.loads((args.repository_root / "nvidia-platform.lock.toml").read_text())
    if args.locked_source is not None:
        build_locked_source(lock, args.wheel, args.locked_source, environment=os.environ)
        print("Built the checksummed client from its immutable locked source.")
        return
    download(
        lock,
        args.wheel,
        token=os.environ.get("CI_JOB_TOKEN", ""),
        server_host=os.environ.get("CI_SERVER_HOST", ""),
    )
    print("Downloaded the checksummed immutable Services client artifact.")


if __name__ == "__main__":
    main()

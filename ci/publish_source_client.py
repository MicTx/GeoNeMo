# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Publish protected client bytes under immutable source and checksum identities."""

from __future__ import annotations

import hashlib
import os
import re
import sys
import tomllib
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

MAX_BYTES = 16 * 1024 * 1024


class NoRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def publish(wheel, environment, *, opener=None):
    revision = environment.get("CI_COMMIT_SHA", "")
    api = environment.get("CI_API_V4_URL", "")
    parsed = urlsplit(api)
    project = environment.get("CI_PROJECT_ID", "")
    token = environment.get("CI_JOB_TOKEN", "")
    if (
        not environment.get("CI_DEFAULT_BRANCH")
        or environment.get("CI_COMMIT_BRANCH") != environment["CI_DEFAULT_BRANCH"]
        or environment.get("CI_COMMIT_REF_PROTECTED") != "true"
        or re.fullmatch(r"[0-9a-f]{40}", revision) is None
        or re.fullmatch(r"[0-9]+", project) is None
        or parsed.scheme != "https"
        or parsed.netloc != environment.get("CI_SERVER_HOST")
        or parsed.path != "/api/v4"
        or parsed.query
        or parsed.fragment
        or not token
    ):
        raise ValueError("source client publication requires protected default-branch CI")
    client = tomllib.loads(Path("contracts/client/pyproject.toml").read_text())["project"]
    # The wheel filename follows the reviewed distribution name (geonemo-client since phase 3).
    # The generic package path below keeps its published name.
    distribution = re.sub(r"[-_.]+", "_", client["name"]).lower()
    name = f"{distribution}-{client['version']}-py3-none-any.whl"
    if wheel.name != name or wheel.is_symlink() or not wheel.is_file():
        raise ValueError("client wheel differs from the reviewed package version")
    if wheel.stat().st_size > MAX_BYTES:
        raise ValueError("client wheel exceeds the artifact limit")
    data = wheel.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    root = f"{api}/projects/{project}/packages/generic/geonemo-services-client"
    url = f"{root}/{revision}/{name}"
    checksum_url = f"{root}/sha256-{digest}/{name}"
    opener = opener or build_opener(NoRedirects())
    headers = {"JOB-TOKEN": token}
    # A stable checksum address survives merge-commit changes. Both addresses
    # retain the same protected-main admission and exact-byte refusal checks.
    for destination in (url, checksum_url):
        _publish_exact(destination, data, digest, headers, opener)
    return url, digest


def _publish_exact(destination, data, digest, headers, opener):
    try:
        with opener.open(Request(destination, headers=headers), timeout=60) as response:
            previous = response.read(MAX_BYTES + 1)
    except HTTPError as exc:
        if exc.code != 404:
            raise ValueError("cannot verify source-addressed client artifact") from None
    else:
        if hashlib.sha256(previous).hexdigest() != digest:
            raise ValueError("source-addressed client bytes already differ; refusing replacement")
        return
    with opener.open(Request(destination, data=data, headers=headers, method="PUT"), timeout=60):
        pass
    with opener.open(Request(destination, headers=headers), timeout=60) as response:
        if hashlib.sha256(response.read(MAX_BYTES + 1)).hexdigest() != digest:
            raise ValueError("published source client failed exact checksum verification")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("expected exactly one reviewed client wheel")
    try:
        url, digest = publish(Path(sys.argv[1]), os.environ)
    except Exception:
        raise SystemExit(
            "Source client publication failed; existing bytes remain authoritative."
        ) from None
    print(f"Published source client: {url}\nSHA-256: {digest}")

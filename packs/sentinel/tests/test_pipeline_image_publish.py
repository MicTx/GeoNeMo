# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reject untrusted or untested pipeline images before release publication."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "packs/sentinel/ci/publish-pipeline-image.sh"
DIGEST = "sha256:" + "a" * 64


@pytest.mark.parametrize(
    "branch,protected,available,digest,success",
    [
        ("main", "true", "false", DIGEST, True),
        ("main", "true", "false", "sha256:" + "b" * 64, False),
        ("main", "true", "true", DIGEST, False),
        ("main", "false", "false", DIGEST, False),
        ("review", "true", "false", DIGEST, False),
    ],
)
def test_publish_only_tested_protected_image(
    tmp_path, branch, protected, available, digest, success,
):
    # The script sources its helpers relative to the repository root: the runner check
    # beside it in packs/sentinel/ci/ and the image lease helpers in ci/server/.
    sentinel = tmp_path / "packs/sentinel/ci"
    sentinel.mkdir(parents=True)
    shutil.copyfile(SCRIPT.with_name("pipeline-builder.sh"), sentinel / "pipeline-builder.sh")
    ci = tmp_path / "ci/server"
    ci.mkdir(parents=True)
    (ci / "image-control.sh").write_text("exit 0\n")
    (ci / "reuse-image.sh").write_text('''
ci_image_exit() { :; }
ci_image_prepare() {
    ci_reference="$GEONEMO_PIPELINE_CACHE_REF"
    ci_needs_build="$NEEDS_BUILD"
}
ci_image_digest() { ci_digest="registry.test/ci-cache-protected/pipeline@$ACTUAL_DIGEST"; }
ci_image_promote() { echo "$1" > promoted; ci_release_digest="$ACTUAL_DIGEST"; }
''')
    artifacts = tmp_path / "artifacts/ci-images"
    artifacts.mkdir(parents=True)
    (artifacts / "pipeline.env").write_text(
        f"GEONEMO_PIPELINE_IMAGE=registry.test/ci-cache-protected/pipeline@{DIGEST}\n"
        f"GEONEMO_PIPELINE_CACHE_REF=registry.test/ci-cache-protected/pipeline:content-{'c' * 64}\n"
    )
    result = subprocess.run(
        ["sh", str(SCRIPT)], cwd=tmp_path, capture_output=True, text=True, check=False,
        env={
            **os.environ,
            "CI_COMMIT_BRANCH": branch, "CI_DEFAULT_BRANCH": "main",
            "CI_COMMIT_REF_PROTECTED": protected, "CI_COMMIT_SHA": "commit",
            "CI_REGISTRY_IMAGE": "registry.test", "ACTUAL_DIGEST": digest,
            "NEEDS_BUILD": available,
            "CI_RUNNER_ID": "1382092",
        },
    )
    assert (result.returncode == 0) is success
    assert (tmp_path / "promoted").exists() is success
    if success:
        expected = f"pipeline=registry.test/pipeline@{DIGEST}\n"
        assert (artifacts / "pipeline-release.txt").read_text() == expected


@pytest.mark.parametrize("runner", ["", "1382080", "1382079"])
def test_unadmitted_runner_cannot_contact_docker(tmp_path, runner):
    result = subprocess.run(
        ["sh", "-c", '. "$1"; touch contacted', "fixture",
         str(SCRIPT.with_name("pipeline-builder.sh"))],
        cwd=tmp_path, capture_output=True, text=True, check=False,
        env={**os.environ, "CI_RUNNER_ID": runner},
    )
    assert result.returncode != 0
    assert not (tmp_path / "contacted").exists()


def test_admitted_runner_uses_only_its_local_socket():
    result = subprocess.run(
        ["sh", "-c", '. "$1"; printf "%s|%s" "$DOCKER_HOST" "${DOCKER_CONTEXT-unset}"',
         "fixture", str(SCRIPT.with_name("pipeline-builder.sh"))],
        capture_output=True, text=True, check=True,
        env={
            **os.environ, "CI_RUNNER_ID": "1382093",
            "DOCKER_HOST": "tcp://other.invalid:2375", "DOCKER_CONTEXT": "other",
        },
    )
    assert result.stdout == "unix:///var/run/docker.sock|unset"

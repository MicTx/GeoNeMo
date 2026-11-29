# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise shell cleanup status and registry-only release promotion offline."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DIGEST = "sha256:" + "a" * 64
REPO = "registry.test/team/project/ci-cache-protected/console"


def test_cleanup_failure_preserves_original_job_exit_status(tmp_path):
    marker = tmp_path / "cleanup"
    script = "\n".join(
        [
            '. "$1"',
            # Functions have their own positional parameters, so use a named value.
            "cleanup_marker=$2",
            'ci_image_cleanup() { echo attempted > "$cleanup_marker"; return 1; }',
            "trap ci_image_exit EXIT",
            "exit 7",
        ]
    )
    result = subprocess.run(
        ["sh", "-c", script, "fixture", str(ROOT / "ci/reuse-image.sh"), str(marker)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 7
    assert marker.read_text().strip() == "attempted"


@pytest.mark.parametrize("protected,branch", [("false", "main"), ("true", "review")])
def test_review_jobs_cannot_promote_releases(tmp_path, protected, branch):
    marker = tmp_path / "docker-called"
    docker = tmp_path / "docker"
    docker.write_text('#!/bin/sh\necho called > "$DOCKER_MARKER"\nexit 0\n')
    docker.chmod(0o755)
    environment = {
        **os.environ,
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "DOCKER_MARKER": str(marker),
        "CI_COMMIT_BRANCH": branch,
        "CI_DEFAULT_BRANCH": "main",
        "CI_COMMIT_REF_PROTECTED": protected,
    }
    result = subprocess.run(
        [
            "sh",
            "-c",
            '. "$1"; ci_image_promote registry.test/team/project/console:commit',
            "fixture",
            str(ROOT / "ci/reuse-image.sh"),
        ],
        check=False,
        env=environment,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert not marker.exists()


@pytest.mark.parametrize("actual,success", [(DIGEST, True), ("sha256:" + "b" * 64, False)])
def test_promotion_checks_exact_registry_digest_without_local_retag(tmp_path, actual, success):
    log = tmp_path / "docker.log"
    docker = tmp_path / "docker"
    docker.write_text("""#!/bin/sh
printf '%s\\n' "$*" >> "$DOCKER_LOG"
case "$1 $2 $3" in
  "image inspect --format") printf '%s\\n' "$CACHE_REPO@$CACHE_DIGEST" ;;
  "buildx imagetools create") exit 0 ;;
  "buildx imagetools inspect") printf '{"digest":"%s"}\\n' "$ACTUAL_DIGEST" ;;
  *) exit 2 ;;
esac
""")
    docker.chmod(0o755)
    environment = {
        **os.environ,
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "DOCKER_LOG": str(log),
        "CACHE_REPO": REPO,
        "CACHE_DIGEST": DIGEST,
        "ACTUAL_DIGEST": actual,
        "CI_COMMIT_BRANCH": "main",
        "CI_DEFAULT_BRANCH": "main",
        "CI_COMMIT_REF_PROTECTED": "true",
    }
    script = (
        '. "$1"; ci_image_control() { echo "{\\"status\\":\\"pinned\\"}"; }; '
        'ci_reference="$CACHE_REPO:content-fixture"; '
        "ci_image_promote registry.test/team/project/console:commit"
    )
    result = subprocess.run(
        ["sh", "-c", script, "fixture", str(ROOT / "ci/reuse-image.sh")],
        check=False,
        env=environment,
        capture_output=True,
        text=True,
    )
    assert (result.returncode == 0) is success
    commands = log.read_text().splitlines()
    assert any("imagetools create --prefer-index=false --tag" in c for c in commands)
    assert not any(c.startswith("tag ") or c.startswith("build ") for c in commands)

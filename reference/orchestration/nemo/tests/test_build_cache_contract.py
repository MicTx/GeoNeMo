# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Execute the build wrapper to prove cache keys track content rather than commits."""

import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).parents[1]


def test_toolchain_reuses_identical_inputs_and_invalidates_changed_inputs(tmp_path):
    for name in ("ci/build-agent-images.sh", "ci/image_lifecycle.py"):
        destination = tmp_path / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, destination)
    for name in (
        "platform/Dockerfile",
        "pyproject.toml",
        "README.md",
        "LICENSE",
        "NOTICE",
        "src/bridge.py",
        ".build/platform.whl",
        ".build/vendor/geonemo_services_client-0.3.0-py3-none-any.whl",
    ):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture input\n")
    (tmp_path / "ci/reuse-image.sh").write_text(
        'ci_image_build() { ci_reference="registry.test/$1:content-$2"; }\n'
        'ci_image_digest() { ci_digest="$ci_reference"; }\n'
    )
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    docker = bin_dir / "docker"
    docker.write_text("#!/bin/sh\nprintf 'linux/amd64\\n'\n")
    docker.chmod(0o755)
    environment = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "NEMO_PLATFORM_WHEEL": ".build/platform.whl",
        "NEMO_PLATFORM_BASE_IMAGE": "registry.test/platform@sha256:" + "a" * 64,
        "NEMO_PLATFORM_RELEASE": "0.5.0",
        "NEMO_PLATFORM_REVISION": "b" * 40,
        "NEMO_PLATFORM_WHEEL_SHA256": "c" * 64,
    }

    def key(revision):
        subprocess.run(
            ["sh", "ci/build-agent-images.sh", "toolchain", "result.env"],
            cwd=tmp_path,
            env={**environment, "CI_COMMIT_SHA": revision},
            check=True,
        )
        return (tmp_path / "result.env").read_text()

    first = key("d" * 40)
    assert key("e" * 40) == first
    previous = first
    for changed in (
        "src/bridge.py",
        "platform/Dockerfile",
        "pyproject.toml",
        ".build/vendor/geonemo_services_client-0.3.0-py3-none-any.whl",
    ):
        (tmp_path / changed).write_text("changed functional input\n")
        current = key("e" * 40)
        assert current != previous, changed
        previous = current

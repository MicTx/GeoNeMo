# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
LICENSE = "packs/maritime/images/vendor/pytorch-toolbelt/LICENSE"
DIGEST = "f4412b623f883070a8bda5c8a06966d3976f2f0a00e97b17b44364314b5f1c0c"
IMAGE_LICENSE = "/usr/share/licenses/pytorch-toolbelt/LICENSE"


def test_s1_toolbelt_notice_matches_pinned_source_and_image_checks():
    assert sha256((ROOT / LICENSE).read_bytes()).hexdigest() == DIGEST
    assert b"Copyright (c) Eugene Khvedchenya" in (ROOT / LICENSE).read_bytes()
    requirements = (ROOT / "packs/maritime/images/s1-worker/uv.lock").read_text()
    assert "e52fbed6cca16151423c4ae396256308696dfc8f" in requirements
    assert "4bc8d9a831d009e080eb35e3fe131e621fef94bbe06d0dbcfc0f2c3e9a1123e5" in requirements
    dockerfile = (ROOT / "packs/maritime/images/s1.Dockerfile").read_text()
    assert f"COPY {LICENSE} {IMAGE_LICENSE}" in dockerfile
    assert DIGEST in dockerfile
    pipeline = (ROOT / "ci/pipelines/server.yml").read_text()
    assert f"{DIGEST}  {IMAGE_LICENSE}" in pipeline
    assert "--runtime=runc --env NVIDIA_VISIBLE_DEVICES=void --network none --read-only" in pipeline

#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Protected release preparation: pin source/checkpoint and record approved derivatives."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

# The verified downloader is shared CI tooling in the repository's ci/ folder.
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "ci"))
from download_verified_artifact import download  # noqa: E402

REVISION = "c0cb66bffaf7f02a42710d5251e716b3e78511b8"
TREE = "c6dbe7bf1be789fd5ba6b952a9bb0150cbe96dd2"
CHECKPOINT_SHA256 = "d5a5313db02d37c6ffd13ecf044ee94e0350c2f9bf7225c62f7d7095a8eaf6ee"
CHECKPOINT_SIZE = 121_712_865
CHECKPOINT_URL = (
    "https://github.com/BloodAxe/xView3-The-First-Place-Solution/releases/download/1.0/"
    "211125_23_57_b5_unet_s2_full_4fold_circlenet_loss_flips_light_medium_fold0.pth"
)


def identity(path):
    return {
        "byte_size": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def approval():
    reference = os.environ.get("GEONEMO_S1_LICENSE_APPROVAL_REFERENCE", "")
    if (
        os.environ.get("CI_COMMIT_REF_PROTECTED") != "true"
        or os.environ.get("GEONEMO_S1_CHECKPOINT_LICENSE_APPROVED") != "1"
        or not re.fullmatch(r"[\x20-\x7e]{1,512}", reference)
    ):
        raise RuntimeError(
            "S1 bundle requires a protected ref and explicit checkpoint-license approval reference"
        )
    return reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reference = approval()
    if args.output.exists():
        raise RuntimeError("bundle destination must be new")
    args.output.mkdir(parents=True)
    with tempfile.TemporaryDirectory(prefix="s1-bundle-") as temporary:
        temp = Path(temporary)
        source = temp / "source"
        subprocess.run(
            [
                "git",
                "clone",
                "--no-checkout",
                "https://github.com/BloodAxe/xView3-The-First-Place-Solution.git",
                str(source),
            ],
            check=True,
        )
        for expression, expected in (
            (REVISION + "^{commit}", REVISION),
            (REVISION + "^{tree}", TREE),
        ):
            actual = subprocess.check_output(
                ["git", "-C", str(source), "rev-parse", expression], text=True
            ).strip()
            if actual != expected:
                raise RuntimeError("S1 source revision/tree changed")
        archive = temp / "source.tar"
        with archive.open("wb") as stream:
            subprocess.run(
                ["git", "-C", str(source), "archive", REVISION], stdout=stream, check=True
            )
        runtime_source = args.output / "xview3"
        runtime_source.mkdir()
        with tarfile.open(archive) as stream:
            if any(not (item.isfile() or item.isdir()) for item in stream.getmembers()):
                raise RuntimeError("S1 source contains unsupported links or special files")
            stream.extractall(runtime_source, filter="data")
        checkpoint = temp / "source.pth"
        download(
            CHECKPOINT_URL,
            checkpoint,
            expected_size=CHECKPOINT_SIZE,
            expected_sha256=CHECKPOINT_SHA256,
        )
        bundle = args.output / "s1"
        bundle.mkdir()
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).with_name("convert-s1-checkpoint.py")),
                "--source",
                str(checkpoint),
                "--weights-output",
                str(bundle / "model.safetensors"),
                "--config-output",
                str(bundle / "model-config.json"),
            ],
            check=True,
        )
        manifest = dict(
            conversion_version="xview3-pytorch-weights-only-to-safetensors-v2",
            source_revision=REVISION,
            source_tree=TREE,
            source_checkpoint={"byte_size": CHECKPOINT_SIZE, "sha256": CHECKPOINT_SHA256},
            license_approval={"approved": True, "reference": reference},
            weights=identity(bundle / "model.safetensors"),
            model_config=identity(bundle / "model-config.json"),
            converter=identity(Path(__file__).with_name("convert-s1-checkpoint.py")),
            runtime_overrides={"model.config.encoder.pretrained": {"from": True, "to": False}},
        )
        (bundle / "conversion-manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        )


if __name__ == "__main__":
    main()

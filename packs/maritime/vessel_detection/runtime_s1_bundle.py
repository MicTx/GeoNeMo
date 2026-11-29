# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify SafeTensors derivatives against the reviewed CircleNet source checkpoint."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .runtime_contract import RuntimeContractError

SOURCE_CHECKPOINT_SHA256 = "d5a5313db02d37c6ffd13ecf044ee94e0350c2f9bf7225c62f7d7095a8eaf6ee"
SOURCE_CHECKPOINT_SIZE = 121_712_865
SOURCE_REVISION = "c0cb66bffaf7f02a42710d5251e716b3e78511b8"
SOURCE_TREE = "c6dbe7bf1be789fd5ba6b952a9bb0150cbe96dd2"
CONVERSION_VERSION = "xview3-pytorch-weights-only-to-safetensors-v2"


def _identity(path: Path) -> dict[str, int | str]:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return {"byte_size": path.stat().st_size, "sha256": digest.hexdigest()}


def _git_tree(root: Path) -> str:
    """Compute the Git tree identity from baked files, without shipping Git."""
    if root.is_symlink() or not root.is_dir():
        raise RuntimeContractError("S1 source tree is unavailable")
    entries = []
    for path in root.iterdir():
        if path.is_symlink():
            raise RuntimeContractError("S1 source contains links")
        if path.is_dir():
            mode, digest = "40000", _git_tree(path)
        elif path.is_file():
            data = path.read_bytes()
            mode = "100755" if path.stat().st_mode & 0o111 else "100644"
            digest = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        else:
            raise RuntimeContractError("S1 source contains special files")
        entries.append((path.name + ("/" if path.is_dir() else ""), mode, path.name, digest))
    data = b"".join(
        mode.encode() + b" " + name.encode() + b"\0" + bytes.fromhex(digest)
        for _, mode, name, digest in sorted(entries)
    )
    return hashlib.sha1(b"tree " + str(len(data)).encode() + b"\0" + data).hexdigest()


def verify_bundle(root: Path) -> dict[str, object]:
    try:
        manifest = json.loads((root / "conversion-manifest.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise RuntimeContractError("S1 conversion manifest is unavailable or invalid") from exc
    if (
        manifest.get("conversion_version") != CONVERSION_VERSION
        or manifest.get("source_revision") != SOURCE_REVISION
        or manifest.get("source_tree") != SOURCE_TREE
        or manifest.get("source_checkpoint")
        != {"byte_size": SOURCE_CHECKPOINT_SIZE, "sha256": SOURCE_CHECKPOINT_SHA256}
        or manifest.get("runtime_overrides")
        != {"model.config.encoder.pretrained": {"from": True, "to": False}}
    ):
        raise RuntimeContractError("S1 conversion manifest has an unreviewed identity")
    approval = manifest.get("license_approval")
    if (
        not isinstance(approval, dict)
        or approval.get("approved") is not True
        or not isinstance(approval.get("reference"), str)
        or not approval["reference"].strip()
    ):
        raise RuntimeContractError("S1 checkpoint license approval is missing")
    source = root.parent / "xview3"
    if _git_tree(source) != SOURCE_TREE:
        raise RuntimeContractError("S1 source tree failed identity verification")
    derivatives = (
        ("weights", "model.safetensors"),
        ("model_config", "model-config.json"),
    )
    for field, filename in derivatives:
        path = root / filename
        if path.is_symlink() or not path.is_file() or manifest.get(field) != _identity(path):
            raise RuntimeContractError(f"S1 converted {field} failed identity verification")
    return manifest


if __name__ == "__main__":
    verify_bundle(Path("/opt/geonemo-vessel/models/s1"))

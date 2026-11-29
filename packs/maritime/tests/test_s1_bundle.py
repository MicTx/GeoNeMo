# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib
import json
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

from geonemo.packs.maritime.vessel_detection import runtime_s1_bundle as bundle
from geonemo.packs.maritime.vessel_detection.runtime_contract import RuntimeContractError


def identity(path):
    return {
        "byte_size": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def fixture(tmp_path, monkeypatch):
    source = tmp_path / "xview3"
    source.mkdir()
    (source / "LICENSE").write_text("synthetic license fixture")
    (source / "model.py").write_text("# synthetic source")
    tree = bundle._git_tree(source)
    monkeypatch.setattr(bundle, "SOURCE_TREE", tree)
    root = tmp_path / "s1"
    root.mkdir()
    (root / "model.safetensors").write_bytes(b"synthetic identity fixture, not model weights")
    (root / "model-config.json").write_text("{}")
    manifest = dict(
        conversion_version=bundle.CONVERSION_VERSION,
        source_revision=bundle.SOURCE_REVISION,
        source_tree=tree,
        source_checkpoint={
            "byte_size": bundle.SOURCE_CHECKPOINT_SIZE,
            "sha256": bundle.SOURCE_CHECKPOINT_SHA256,
        },
        license_approval={"approved": True, "reference": "synthetic approval fixture"},
        runtime_overrides={"model.config.encoder.pretrained": {"from": True, "to": False}},
        weights=identity(root / "model.safetensors"),
        model_config=identity(root / "model-config.json"),
    )
    (root / "conversion-manifest.json").write_text(json.dumps(manifest))
    return root, source, manifest


@pytest.mark.parametrize(
    "fault", ["weights", "model_config", "source", "license", "tree", "symlink"]
)
def test_bundle_rejects_changed_artifacts_and_unapproved_checkpoint(tmp_path, monkeypatch, fault):
    root, source, manifest = fixture(tmp_path, monkeypatch)
    assert bundle.verify_bundle(root) == manifest
    if fault in {"weights", "model_config"}:
        (root / ("model.safetensors" if fault == "weights" else "model-config.json")).write_bytes(
            b"changed"
        )
    elif fault == "source":
        (source / "model.py").write_text("# changed")
    elif fault == "license":
        manifest["license_approval"]["approved"] = False
    elif fault == "tree":
        manifest["source_tree"] = "0" * 40
    else:
        (source / "link").symlink_to(source / "model.py")
    (root / "conversion-manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(RuntimeContractError):
        bundle.verify_bundle(root)


def test_git_tree_matches_git_including_names_and_executable_modes(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a.c").write_text("blob one")
    (tmp_path / "a" / "script").write_text("blob two")
    (tmp_path / "a" / "script").chmod(0o755)
    # Pinned output of `git add a a.c && git write-tree` for these exact
    # blobs/modes. Keep the ordinary offline test image free of a Git dependency.
    assert bundle._git_tree(tmp_path) == "ec1a71c858aebcc2013f1bcb3a56052e27d9d8ac"


def test_conversion_rejects_wrong_checkpoint_before_loading_torch(tmp_path):
    source = tmp_path / "checkpoint.pth"
    source.write_bytes(b"not the reviewed checkpoint")
    script = Path(__file__).resolve().parents[3] / "packs/maritime/scripts/convert-s1-checkpoint.py"
    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--source",
            str(source),
            "--weights-output",
            str(tmp_path / "weights"),
            "--config-output",
            str(tmp_path / "config"),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "reviewed identity" in result.stderr
    assert not (tmp_path / "weights").exists()


def test_preparation_requires_protected_ref_and_license_reference(monkeypatch):
    script = Path(__file__).resolve().parents[3] / "packs/maritime/scripts/prepare-s1-bundle.py"
    monkeypatch.syspath_prepend(str(script.parent))
    approval = runpy.run_path(str(script))["approval"]
    monkeypatch.setenv("CI_COMMIT_REF_PROTECTED", "false")
    monkeypatch.setenv("GEONEMO_S1_CHECKPOINT_LICENSE_APPROVED", "1")
    monkeypatch.setenv("GEONEMO_S1_LICENSE_APPROVAL_REFERENCE", "review-123")
    with pytest.raises(RuntimeError, match="protected"):
        approval()
    monkeypatch.setenv("CI_COMMIT_REF_PROTECTED", "true")
    assert approval() == "review-123"
    monkeypatch.delenv("GEONEMO_S1_LICENSE_APPROVAL_REFERENCE")
    with pytest.raises(RuntimeError):
        approval()


def test_converter_preserves_reviewed_numpy_globals_with_partial_lazy_core(monkeypatch):
    import importlib
    from types import SimpleNamespace

    import numpy as np

    scalar = importlib.import_module("numpy.core.multiarray").scalar
    scripts = Path(__file__).resolve().parents[3] / "packs/maritime/scripts"
    converter = scripts / "convert-s1-checkpoint.py"
    allowed = runpy.run_path(str(converter))["_numpy_safe_globals"]
    monkeypatch.setattr(np, "_core", SimpleNamespace(), raising=False)
    assert allowed() == [
        np.dtype,
        (scalar, "numpy.core.multiarray.scalar"),
        type(np.dtype(np.float64)),
    ]

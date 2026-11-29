# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Immutable producer identity survives content deduplication and strict publication."""

import json
import tarfile

import pytest

from ci import publish_releases
from geonemo_agents.native import export_native_agent, new_native_agent

REVISION = "a" * 40
IMAGE = "registry.test/agents/research-prototype@sha256:" + "b" * 64


def release_tree(root, skills_root):
    release = new_native_agent(root / ".build/releases/research-prototype-spec")
    (release / "src").mkdir()
    (release / "src/sitecustomize.py").write_text("# fixture runtime\n")
    (release / "SOURCE_REVISION").write_text(f"{REVISION}\n")
    archive = root / ".build/exports/research-prototype-spec-runtime.tar.gz"
    export_native_agent(release, archive, skills_root=skills_root.parent)
    with tarfile.open(archive, "r:gz") as bundle:
        bundle.extractall(release, filter="data")
    return release, archive


def test_export_binds_source_revision_and_same_revision_stays_reproducible(
    tmp_path, skills_root
):
    release, archive = release_tree(tmp_path, skills_root)
    first = archive.read_bytes()
    with tarfile.open(archive, "r:gz") as bundle:
        assert bundle.extractfile("SOURCE_REVISION").read() == f"{REVISION}\n".encode()
    export_native_agent(release, archive, overwrite=True)
    assert archive.read_bytes() == first

    (release / "SOURCE_REVISION").write_text(f"{'c' * 40}\n")
    export_native_agent(release, archive, overwrite=True)
    assert archive.read_bytes() != first
    with pytest.raises(ValueError, match="bind the requested source revision"):
        publish_releases.archive_entry(tmp_path, release.name, REVISION)
    assert publish_releases.archive_entry(tmp_path, release.name, "c" * 40)


@pytest.mark.parametrize("marker", [None, "b" * 40, "a" * 40 + "\nextra"])
def test_missing_or_wrong_source_marker_fails_before_publication(tmp_path, skills_root, marker):
    release, _ = release_tree(tmp_path, skills_root)
    source = release / "SOURCE_REVISION"
    if marker is None:
        source.unlink()
    else:
        source.write_text(marker + "\n")
    with pytest.raises(ValueError, match="bind the requested source revision"):
        publish_releases.archive_entry(tmp_path, release.name, REVISION)


@pytest.mark.parametrize("mismatch", ["image", "revision", "id"])
def test_publisher_still_rejects_inexact_committed_release(tmp_path, monkeypatch, mismatch):
    entry = {
        "key": "research-prototype-spec",
        "agent_name": "research-prototype",
        "archive_path": "checked.tar.gz",
        "image_ref": IMAGE,
        "scope_contract": "geonemo-agent-scope/v2",
    }
    committed = {"id": "release-1", "image_ref": IMAGE, "source_revision": REVISION}
    if mismatch == "image":
        committed["image_ref"] = IMAGE.replace("b" * 64, "c" * 64)
    elif mismatch == "revision":
        committed["source_revision"] = "c" * 40
    else:
        committed.pop("id")
    monkeypatch.setattr(publish_releases, "checked_inputs", lambda *args: [entry.copy()])
    monkeypatch.setattr(publish_releases, "current_revision", lambda env: REVISION)
    monkeypatch.setattr(
        publish_releases, "import_and_commit_archive", lambda *a, **k: committed
    )
    monkeypatch.setattr(
        publish_releases, "sync_catalog", lambda **kwargs: pytest.fail("catalog must not sync")
    )
    environment = {
        "CI_COMMIT_SHA": REVISION,
        "CI_COMMIT_BRANCH": "main",
        "CI_DEFAULT_BRANCH": "main",
        "CI_COMMIT_REF_PROTECTED": "true",
        "CI_PIPELINE_URL": "https://gitlab.test/pipelines/1",
        "CI_PIPELINE_ID": "1",
        "CI_JOB_URL": "https://gitlab.test/jobs/1",
        "CI_PROJECT_URL": "https://gitlab.test/project",
        "GEONEMO_SERVICES_URL": "https://services.test",
        "GEONEMO_PROTECTED_CI_TOKEN": "fixture-catalog",
    }
    with pytest.raises(ValueError, match="requested image and revision"):
        publish_releases.publish(tmp_path, environment)
    result = json.loads((tmp_path / ".build/package-results/releases.json").read_text())
    assert result["status"] == "failed"

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Candidate archive admission fails closed before either publication path."""

import hashlib
import importlib.util
import io
import json
import tarfile
from pathlib import Path

import pytest
from fastapi import HTTPException

SPEC = importlib.util.spec_from_file_location(
    "runtime_archive_gate",
    Path(__file__).resolve().parents[4]
    / "reference/orchestration/agent-service/scripts/check-agent-runtime-archives.py",
)
gate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gate)


@pytest.mark.parametrize(
    "fault", [None, "missing", "digest", "unapproved", "revision", "incomplete"]
)
def test_archive_gate_checks_publication_bytes_and_actual_services_admission(
    tmp_path, monkeypatch, fault
):
    monkeypatch.chdir(tmp_path)
    revision = "a" * 40
    runtime = b"approved"
    Path("configs").mkdir()
    Path("configs/agent-inference-transport.json").write_text(
        json.dumps(
            {
                "contract": "fixture/v1",
                "files": {"src/runtime.py": hashlib.sha256(runtime).hexdigest()},
            }
        )
    )
    Path("catalog.yaml").write_text("agents:\n- name: example\n")
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w:gz") as archive:
        for name, content in {
            "agent.yaml": b"name: example\n",
            "SOURCE_REVISION": (("b" * 40 if fault == "revision" else revision) + "\n").encode(),
            "src/runtime.py": b"unapproved" if fault == "unapproved" else runtime,
        }.items():
            member = tarfile.TarInfo(name)
            member.size = len(content)
            archive.addfile(member, io.BytesIO(content))
    Path("example-runtime.tar.gz").write_bytes(data.getvalue())
    entries = [
        {
            "key": "example",
            "agent_name": "example",
            "archive_path": ".build/exports/example-runtime.tar.gz",
            "archive_sha256": "0" * 64
            if fault == "digest"
            else hashlib.sha256(data.getvalue()).hexdigest(),
        }
    ]
    Path("manifest.json").write_text(
        json.dumps(
            {"source_revision": revision, "agents": [] if fault == "incomplete" else entries}
        )
    )
    if fault == "missing":
        Path("example-runtime.tar.gz").unlink()
    if fault:
        with pytest.raises((ValueError, HTTPException, FileNotFoundError)):
            gate.verify(tmp_path, Path("catalog.yaml"), revision)
    else:
        assert gate.verify(tmp_path, Path("catalog.yaml"), revision)["status"] == "passed"

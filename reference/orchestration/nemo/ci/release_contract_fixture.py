# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the actual publisher in its minimal environment, using only loopback HTTP."""

from __future__ import annotations

import argparse
import base64
import email.policy
import hashlib
import io
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
import threading
import time
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from geonemo_agents.native import export_native_agent

REVISION = "a" * 40


def exercise(python: str, repository: Path) -> None:
    started = time.monotonic()
    entries = json.loads((repository / ".build/exports/manifest.json").read_text())["agents"]
    # Cover different scope capabilities when present, without fixing the role registry.
    by_contract = {}
    for entry in entries:
        by_contract.setdefault(entry["scope_contract"], entry)
    representatives = list(by_contract.values())
    representatives.extend(entry for entry in entries if entry not in representatives)
    selected = representatives[:2]
    if len(selected) != 2:
        raise ValueError("publication fixture requires two materialized role archives")
    keys = tuple(entry["key"] for entry in selected)
    state = {"fault": "", "imports": [], "commits": [], "syncs": 0}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def respond(self, value, status=200):
            data = json.dumps(value).encode()
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            assert self.path == "/project.git/info/refs?service=git-upload-pack"
            assert (
                self.headers["Authorization"]
                == "Basic " + base64.b64encode(b"gitlab-ci-token:fixture-job").decode()
            )
            revision = "b" * 40 if state["fault"] == "stale" else REVISION

            def packet(value):
                return f"{len(value) + 4:04x}".encode() + value

            content = packet(b"# service=git-upload-pack\n") + b"0000"
            content += packet(f"{revision} HEAD\0multi_ack\n".encode())
            content += packet(f"{revision} refs/heads/main\n".encode()) + b"0000"
            self.send_response(200)
            self.send_header("content-type", "application/x-git-upload-pack-advertisement")
            self.send_header("content-length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def do_POST(self):
            if self.path == "/v1/agent-imports":
                raw = self.rfile.read(int(self.headers["content-length"]))
                message = BytesParser(policy=email.policy.default).parsebytes(
                    b"Content-Type: "
                    + self.headers["content-type"].encode()
                    + b"\r\n\r\n"
                    + raw
                )
                parts = {
                    part.get_param("name", header="content-disposition"): part.get_payload(
                        decode=True
                    )
                    for part in message.iter_parts()
                }
                provenance = json.loads(parts["ci_provenance"])
                image = parts["image_ref"].decode()
                assert provenance["image_ref"] == image
                assert provenance["pipeline_url"] == "https://gitlab.test/pipelines/1"
                assert parts["source_revision"].decode() == REVISION
                with tarfile.open(
                    fileobj=io.BytesIO(parts["agent_root"]), mode="r:gz"
                ) as archive:
                    assert "src/sitecustomize.py" in archive.getnames()
                    assert (
                        archive.extractfile("SOURCE_REVISION").read()
                        == f"{REVISION}\n".encode()
                    )
                    assert "geonemo-scope.json" not in archive.getnames()
                    native = archive.extractfile("agent.yaml").read()
                    assert b"base_url:" not in native
                    lifecycle = b"agent_task_get" in native
                assert (
                    provenance["scope_contract"]
                    == f"geonemo-agent-scope/v{3 if lifecycle else 2}"
                )
                assert ("execution_contract" in provenance) is lifecycle
                state["imports"].append({"image_ref": image, "source_revision": REVISION})
                if state["fault"] == "admission" and len(state["imports"]) == 2:
                    self.respond({"detail": "fixture admission rejected"}, 422)
                else:
                    self.respond({"id": f"import-{len(state['imports'])}"})
            else:
                assert self.path.startswith("/v1/agent-imports/import-") and self.path.endswith(
                    "/commit"
                )
                index = int(self.path.split("/")[-2].removeprefix("import-")) - 1
                if state["fault"] == "commit":
                    self.respond({"detail": "fixture commit rejected"}, 422)
                    return
                state["commits"].append(index)
                self.respond({"id": f"release-{index}", **state["imports"][index]})

        def do_PUT(self):
            assert self.path == "/v1/agent-profiles/sync"
            assert self.headers["X-GeoNemo-Protected-CI-Token"] == "fixture-catalog"
            assert self.headers["X-GeoNemo-CI-Protected"] == "true"
            payload = json.loads(self.rfile.read(int(self.headers["content-length"])))
            state["syncs"] += 1
            assert len(state["commits"]) == len(keys)
            if state["fault"] == "sync":
                self.respond({"detail": "fixture sync rejected"}, 409)
            else:
                self.respond(
                    {"source_revision": payload["source_revision"], "items": payload["agents"]}
                )

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    origin = f"http://127.0.0.1:{server.server_port}"
    try:
        for fault in (
            "",
            "admission",
            "commit",
            "sync",
            "archive",
            "content",
            "provenance",
            "incomplete",
            "catalog",
            "stale",
            "unprotected",
        ):
            state.update(fault=fault, imports=[], commits=[], syncs=0)
            with tempfile.TemporaryDirectory(prefix="release-contract-") as temporary:
                # The runtime folder, with the agent definitions in a sibling agent root.
                root = Path(temporary) / "nemo"
                agents = Path(temporary) / "templates/agents"
                (root / ".build/exports").mkdir(parents=True)
                (root / ".build/package-results").mkdir()
                catalog = "schema_version: 1\nagents:\n"
                paths, images = [], []
                for index, entry in enumerate(selected):
                    key = entry["key"]
                    source = repository / ".build/releases" / key
                    shutil.copytree(source, root / ".build/releases" / key)
                    definition = agents / key / "agent.yaml"
                    definition.parent.mkdir(parents=True)
                    shutil.copy2(source / "agent.yaml", definition)
                    release = root / ".build/releases" / key
                    (release / "SOURCE_REVISION").write_text(f"{REVISION}\n")
                    export_native_agent(
                        release, root / ".build/exports" / f"{key}-runtime.tar.gz"
                    )
                    name = entry["agent_name"]
                    catalog += (
                        f"- name: {name}\n  lifecycle: active\n  interaction_modes: [chat]\n"
                    )
                    paths.append(f"../templates/agents/{key}/agent.yaml")
                    images.append(
                        f"{key}\t{name}\tregistry.test/agents/{name}@sha256:{str(index) * 64}"
                    )
                (agents / "catalog.yaml").write_text(catalog)
                (root / ".build/agent-paths.txt").write_text("\n".join(paths) + "\n")
                image_file = root / ".build/package-results/images.tsv"
                image_file.write_text("\n".join(images) + "\n")
                environment = {
                    **os.environ,
                    "CI_COMMIT_SHA": REVISION,
                    "CI_COMMIT_BRANCH": "main",
                    "CI_DEFAULT_BRANCH": "main",
                    "CI_COMMIT_REF_NAME": "main",
                    "CI_COMMIT_REF_PROTECTED": "true",
                    "CI_API_V4_URL": origin,
                    "CI_PROJECT_ID": "439125",
                    "CI_JOB_TOKEN": "fixture-job",
                    "CI_PROJECT_URL": origin + "/project",
                    "CI_PIPELINE_URL": "https://gitlab.test/pipelines/1",
                    "CI_PIPELINE_ID": "1",
                    "CI_JOB_URL": "https://gitlab.test/jobs/1",
                    "GEONEMO_SERVICES_URL": origin,
                    "GEONEMO_SERVICES_TOKEN": "fixture-services",
                    "GEONEMO_PROTECTED_CI_TOKEN": "fixture-catalog",
                }
                command = [python, "-m", "ci.publish_releases", "--root", str(root)]
                subprocess.run(
                    [*command, "prepare"], cwd=repository, env=environment, check=True
                )
                if fault == "archive":
                    archive = root / ".build/exports" / f"{keys[1]}-runtime.tar.gz"
                    archive.write_bytes(archive.read_bytes() + b"changed")
                if fault == "content":
                    archive = root / ".build/exports" / f"{keys[1]}-runtime.tar.gz"
                    with tarfile.open(archive, "r:gz") as bundle:
                        contents = [
                            (m, bundle.extractfile(m).read()) for m in bundle if m.isfile()
                        ]
                    with tarfile.open(archive, "w:gz") as bundle:
                        for member, data in contents:
                            if member.name == "src/sitecustomize.py":
                                data += b"\n# invalid fixture overlay\n"
                                member.size = len(data)
                            bundle.addfile(member, io.BytesIO(data))
                    manifest_path = root / ".build/exports/manifest.json"
                    manifest = json.loads(manifest_path.read_text())
                    manifest["agents"][1]["archive_sha256"] = hashlib.sha256(
                        archive.read_bytes()
                    ).hexdigest()
                    manifest_path.write_text(json.dumps(manifest))
                if fault == "provenance":
                    manifest_path = root / ".build/exports/manifest.json"
                    manifest = json.loads(manifest_path.read_text())
                    manifest["agents"][1]["scope_contract"] = "invalid-contract"
                    manifest_path.write_text(json.dumps(manifest))
                if fault == "incomplete":
                    image_file.write_text(images[0] + "\n")
                if fault == "catalog":
                    (agents / "catalog.yaml").write_text("schema_version: 1\nagents: []\n")
                if fault == "unprotected":
                    environment["CI_COMMIT_REF_PROTECTED"] = "false"
                completed = subprocess.run(
                    command,
                    cwd=repository,
                    env=environment,
                    text=True,
                    capture_output=True,
                    timeout=30,
                )
                result = json.loads((root / ".build/package-results/releases.json").read_text())
                success = fault in {"", "stale"}
                assert (completed.returncode == 0) is success, completed.stderr
                assert result["status"] == (
                    "complete"
                    if not fault
                    else ("superseded" if fault == "stale" else "failed")
                )
                if not fault:
                    assert state["syncs"] == 1 and len(state["commits"]) == len(keys)
                    for entry in result["agents"]:
                        assert entry["status"] == "committed" and entry["release_id"]
                        assert (
                            entry["archive_sha256"]
                            == hashlib.sha256(
                                (root / entry["archive_path"]).read_bytes()
                            ).hexdigest()
                        )
                elif fault == "admission":
                    assert len(state["commits"]) == 1 and not state["syncs"]
                    assert result["agents"][0]["status"] == "committed"
                elif fault == "commit":
                    assert (
                        len(state["imports"]) == 1
                        and not state["commits"]
                        and not state["syncs"]
                    )
                elif fault == "sync":
                    assert len(state["commits"]) == len(keys)
                else:
                    assert not state["imports"] and not state["syncs"]
        print(
            "Minimal publisher: complete release, provenance, failures and stale guards passed "
            f"in {time.monotonic() - started:.2f}s"
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", required=True)
    parser.add_argument("--repository", type=Path, default=Path.cwd())
    args = parser.parse_args()
    exercise(args.python, args.repository.resolve())

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline post-deployment retention tests; Docker and production are never used."""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

import compose_stack
from deploy_parts import needs

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "deploy/production"))
try:
    spec = importlib.util.spec_from_file_location(
        "post_deploy_images", ROOT / "deploy/production/post_deploy_images.py"
    )
    cleanup = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cleanup)
finally:
    sys.path.pop(0)

NOW = datetime(2026, 10, 3, 12, tzinfo=UTC)
REGISTRY = "registry.example/geonemo/services"
CI_CONTAINER = "c" * 64


def fixture():
    releases, images, containers = [], [], []
    for index in range(5):
        commit = str(index + 1) * 40
        ids = {}
        for role in cleanup.SERVICES.values():
            image_id = "sha256:" + cleanup.digest([index, role])
            ids[role] = image_id
            images.append(
                {
                    "Id": image_id,
                    "Created": int((NOW - timedelta(days=5 - index)).timestamp()),
                    "RepoTags": [f"{REGISTRY}/{role}:{commit}"],
                    "RepoDigests": [f"{REGISTRY}/{role}@{image_id}"],
                    "Size": 1000,
                    "SharedSize": 400,
                }
            )
        releases.append(
            {
                "commit": commit,
                "job_id": str(index + 1),
                "verified_at": (NOW - timedelta(days=4 - index)).isoformat(),
                "images": ids,
            }
        )
    for service, role in cleanup.SERVICES.items():
        containers.append(
            {
                "Id": cleanup.digest(service),
                "State": "running",
                "ImageID": releases[-1]["images"][role],
                "Labels": {
                    "com.docker.compose.project": cleanup.PROJECT,
                    "com.docker.compose.service": service,
                },
            }
        )
    containers.append(
        {
            "Id": CI_CONTAINER,
            "State": "running",
            "ImageID": "sha256:" + "f" * 64,
            "Labels": {"com.gitlab.gitlab-runner.managed": "true"},
        }
    )
    admissions = []
    for service in ("services-api", "services-mcp", "agent-controller", "nemo-platform"):
        environment = {
            "GEONEMO_AGENT_ALLOWED_IMAGE_PREFIXES": '["registry.example/geonemo/agents"]',
            "GEONEMO_NEMO_JOBS_TASK_IMAGE": "registry.example/nmp@sha256:" + "a" * 64,
            "GEONEMO_NEMO_JOBS_HELPER_IMAGE": "registry.example/helper@sha256:" + "b" * 64,
        }
        if service == "services-mcp":
            environment = {"GEONEMO_SERVICES_API_ENDPOINT": "http://services-api:8000"}
        admissions.append({"service": service, "environment": environment})
    inventory = {
        "host": "host",
        "daemon_id": "daemon",
        "images": images,
        "containers": containers,
        "configured": [],
        "admission": admissions,
        "builds_active": False,
        "api_prefix": "/v1.47",
    }
    history = {
        "schema_version": 1,
        "host": "host",
        "daemon_id": "daemon",
        "registry": REGISTRY,
        "eligible_since": (NOW - timedelta(days=4, hours=1)).isoformat(),
        "blocked": False,
        "releases": releases,
    }
    receipt = {
        "schema_version": 1,
        "status": "recorded",
        "host": "host",
        "daemon_id": "daemon",
        "registry": REGISTRY,
        "release": copy.deepcopy(releases[-1]),
    }
    return history, receipt, inventory


def test_new_registry_record_keeps_legacy_history_and_resets_no_existing_ledger(
    tmp_path, monkeypatch,
):
    history, receipt, inventory = fixture()
    monkeypatch.setattr(cleanup, "HISTORY_ROOT", tmp_path)
    legacy_path = cleanup.history_path_for_registry(REGISTRY)
    cleanup.store(legacy_path, history)
    original = legacy_path.read_bytes()
    new_registry = cleanup.release_registry()
    current = json.loads(json.dumps(inventory).replace(REGISTRY, new_registry))
    new_path = cleanup.history_path_for_registry(new_registry)
    assert new_path != legacy_path
    assert new_path.parent == legacy_path.parent  # Both use the existing retention.lock.
    result = cleanup.record(
        new_path, FakeDocker(current), new_registry, receipt["release"]["commit"], "99", NOW
    )
    assert legacy_path.read_bytes() == original
    new_history = cleanup.read_json(new_path)
    assert new_history["registry"] == new_registry
    assert len(new_history["releases"]) == 1
    assert planned(new_history, result, current) == []


def test_cli_selects_namespace_ledger_before_recording(tmp_path, monkeypatch, capsys):
    _history, receipt, inventory = fixture()
    current = json.loads(json.dumps(inventory).replace(REGISTRY, cleanup.release_registry()))
    monkeypatch.setattr(cleanup, "HISTORY_ROOT", tmp_path)
    monkeypatch.setattr(cleanup, "Docker", lambda: FakeDocker(current))
    result = cleanup.main([
        "record", "--registry", cleanup.release_registry(),
        "--commit", receipt["release"]["commit"], "--job-id", "99",
    ])
    assert result == 0, capsys.readouterr().out
    assert (tmp_path / "geonemo-629224-releases.json").is_file()
    assert not (tmp_path / "releases.json").exists()


def planned(history=None, receipt=None, inventory=None):
    defaults = fixture()
    return cleanup.plan(
        history or defaults[0],
        receipt or defaults[1],
        inventory or defaults[2],
        CI_CONTAINER,
        "99",
        NOW,
    )


class FakeDocker:
    def __init__(self, inventory, change=None):
        self.state, self.change, self.calls, self.removed = inventory, change, 0, []

    def inventory(self):
        self.calls += 1
        if self.change:
            self.change(self.state, self.calls)
        return copy.deepcopy(self.state)

    def remove(self, image_id, api_prefix):
        assert api_prefix == "/v1.47"
        self.removed.append(image_id)
        self.state["images"] = [image for image in self.state["images"] if image["Id"] != image_id]


def test_only_recorded_images_after_safe_baseline_outside_last_three_are_selected():
    history, receipt, inventory = fixture()
    assert {row["image_id"] for row in planned(history, receipt, inventory)} == set(
        history["releases"][1]["images"].values()
    )
    # Even the first recorded deployment predates our admission baseline.
    assert not set(history["releases"][0]["images"].values()).intersection(
        row["image_id"] for row in planned()
    )


@pytest.mark.parametrize("state", ["running", "exited", "created", "paused", "restarting"])
def test_any_existing_container_protects_retired_image(state):
    history, receipt, inventory = fixture()
    protected = history["releases"][1]["images"]["services"]
    inventory["containers"].append({"Id": "b" * 64, "ImageID": protected, "State": state})
    assert protected not in {row["image_id"] for row in planned(history, receipt, inventory)}


@pytest.mark.parametrize(
    "case",
    [
        "foreign-tag",
        "foreign-digest",
        "unknown-tag",
        "two-tags",
        "untagged",
        "configured",
        "unknown-image",
        "missing-created",
    ],
)
def test_unknown_aliases_configuration_and_unrecorded_images_are_preserved(case):
    history, receipt, inventory = fixture()
    image = inventory["images"][3]
    protected = image["Id"]
    if case == "foreign-tag":
        image["RepoTags"].append("registry.example/other:release")
    elif case == "foreign-digest":
        image["RepoDigests"].append("registry.example/other@" + protected)
    elif case in {"unknown-tag", "two-tags"}:
        image["RepoTags"].append(image["RepoTags"][0].split(":")[0] + ":unknown")
    elif case == "untagged":
        image["RepoTags"] = []
    elif case == "configured":
        inventory["configured"] = [(image["RepoDigests"][0], "configuration")]
    elif case == "unknown-image":
        image["Id"] = protected = "sha256:" + "e" * 64
    else:
        image.pop("Created")
    assert protected not in {row["image_id"] for row in planned(history, receipt, inventory)}


@pytest.mark.parametrize(
    "case",
    [
        "superseded",
        "expired",
        "future",
        "daemon",
        "blocked",
        "active-build",
        "other-ci",
        "no-ci",
        "missing-service",
        "changed-image",
        "missing-admission",
        "unrestricted-agents",
        "overlapping-prefix",
        "worker-pin",
        "worker-pin-whitespace",
        "missing-job-policy",
        "missing-configured-image",
    ],
)
def test_incomplete_or_busy_host_blocks_all_deletion(case):
    history, receipt, inventory = fixture()
    if case == "superseded":
        receipt["release"] = history["releases"][-2]
    elif case == "expired":
        history["releases"][-1]["verified_at"] = (NOW - timedelta(hours=2)).isoformat()
        receipt["release"] = copy.deepcopy(history["releases"][-1])
    elif case == "future":
        history["releases"][-1]["verified_at"] = (NOW + timedelta(minutes=1)).isoformat()
        receipt["release"] = copy.deepcopy(history["releases"][-1])
    elif case == "daemon":
        inventory["daemon_id"] = "other"
    elif case == "blocked":
        history["blocked"] = True
    elif case == "active-build":
        inventory["builds_active"] = True
    elif case == "other-ci":
        inventory["containers"].append(
            {
                "Id": "a" * 64,
                "State": "running",
                "Names": ["/runner-other"],
                "ImageID": "sha256:" + "a" * 64,
            }
        )
    elif case == "no-ci":
        inventory["containers"].pop()
    elif case == "missing-service":
        inventory["containers"].pop(0)
    elif case == "changed-image":
        inventory["containers"][0]["ImageID"] = history["releases"][1]["images"]["services"]
    elif case == "missing-admission":
        inventory["admission"] = []
    elif case == "unrestricted-agents":
        inventory["admission"][0]["environment"]["GEONEMO_AGENT_ALLOWED_IMAGE_PREFIXES"] = "[]"
    elif case == "overlapping-prefix":
        inventory["admission"][0]["environment"]["GEONEMO_AGENT_ALLOWED_IMAGE_PREFIXES"] = (
            json.dumps([REGISTRY])
        )
    elif case in {"worker-pin", "worker-pin-whitespace"}:
        inventory["admission"][-1]["environment"]["GEONEMO_VESSEL_S2_WORKER_IMAGE"] = (
            REGISTRY + "/services@sha256:" + "a" * 64
        )
        if case == "worker-pin-whitespace":
            inventory["admission"][-1]["environment"]["GEONEMO_VESSEL_S2_WORKER_IMAGE"] = (
                " "
                + inventory["admission"][-1]["environment"]["GEONEMO_VESSEL_S2_WORKER_IMAGE"]
                + " "
            )
    elif case == "missing-configured-image":
        inventory["configured"] = [(REGISTRY + "/console:future", "configuration")]
    else:
        inventory["admission"][-1]["environment"].pop("GEONEMO_NEMO_JOBS_TASK_IMAGE")
    with pytest.raises(cleanup.RetentionError):
        planned(history, receipt, inventory)


@pytest.mark.parametrize("project", [None, "435729", "1"])
def test_any_projects_running_job_refuses_with_the_reason_the_wrapper_waits_out(project):
    history, receipt, inventory = fixture()
    labels = {"com.gitlab.gitlab-runner.managed": "true"}
    if project:
        labels["com.gitlab.gitlab-runner.project.id"] = project
    inventory["containers"].append(
        {"Id": "a" * 64, "State": "running", "Labels": labels, "ImageID": "sha256:" + "a" * 64}
    )
    with pytest.raises(cleanup.RetentionError) as refusal:
        planned(history, receipt, inventory)
    assert str(refusal.value) == cleanup.CI_BUSY
    wrapper = (ROOT / "deploy/production/post-deploy-images.sh").read_text()
    assert f"busy='{cleanup.CI_BUSY}'" in wrapper


def legacy_history():
    history, receipt, inventory = fixture()
    retired = set()
    for release in history["releases"][:-1]:
        image_id = "sha256:" + cleanup.digest([release["commit"], "litellm"])
        release["images"]["litellm"] = image_id
        retired.add(image_id)
        inventory["images"].append(
            {
                "Id": image_id,
                "Created": int(NOW.timestamp()),
                "RepoTags": [f"{REGISTRY}/litellm:{release['commit']}"],
                "RepoDigests": [f"{REGISTRY}/litellm@{image_id}"],
            }
        )
    return history, receipt, inventory, retired


# Production deploys the console (the reference application's), whose image it records.
@needs("reference/application")
def test_record_accepts_actual_compose_without_a_retired_proxy(tmp_path):
    _, receipt, inventory = fixture()
    compose = compose_stack.stack()
    inventory["containers"] = [
        container
        for container in inventory["containers"]
        if container["Id"] == CI_CONTAINER
        or container["Labels"]["com.docker.compose.service"] in compose["services"]
    ]
    docker = FakeDocker(inventory)
    result = cleanup.record(
        tmp_path / "history.json", docker, REGISTRY, receipt["release"]["commit"], "1", NOW
    )
    assert result["status"] == "recorded"
    assert set(result["release"]["images"]) == {"services", "console"}
    assert docker.removed == []


def test_mixed_history_preserves_legacy_images_and_all_rollback_references(tmp_path):
    history, receipt, inventory, retired = legacy_history()
    path = tmp_path / "history.json"
    cleanup.store(path, history)
    report = {"removed": []}
    docker = FakeDocker(inventory)
    cleanup.clean(path, receipt, docker, CI_CONTAINER, "99", report, now=lambda: NOW)
    assert report["status"] == "complete"
    assert set(report["removed"]) == {
        history["releases"][1]["images"][role] for role in ("services", "console")
    }
    assert not retired.intersection(report["removed"])
    assert cleanup.read_json(path) == history
    rollback = {
        image_id for release in history["releases"][-3:] for image_id in release["images"].values()
    }
    assert not rollback.intersection(report["removed"])


def test_blocked_legacy_history_recovers_only_with_a_fresh_current_receipt(tmp_path):
    history, receipt, inventory, _ = legacy_history()
    # The failed deployment did not record its current release.
    history["releases"].pop()
    history["blocked"] = True
    path = tmp_path / "history.json"
    cleanup.store(path, history)
    docker = FakeDocker(inventory)
    result = cleanup.record(path, docker, REGISTRY, receipt["release"]["commit"], "99", NOW)
    updated = cleanup.read_json(path)
    assert updated["releases"][:-1] == history["releases"]
    assert updated["releases"][-1] == result["release"]
    assert set(result["release"]["images"]) == {"services", "console"}
    assert updated["eligible_since"] == NOW.isoformat()
    assert updated["blocked"] is False
    report = {"removed": []}
    cleanup.clean(path, result, docker, CI_CONTAINER, "100", report, now=lambda: NOW)
    assert report["status"] == "complete"
    assert docker.removed == []


@pytest.mark.parametrize("case", ["partial", "unknown", "invalid-id", "not-a-map"])
def test_malformed_legacy_history_still_blocks_recording_and_deletion(tmp_path, case):
    history, receipt, inventory, _ = legacy_history()
    release = history["releases"][0]
    if case == "partial":
        release["images"].pop("console")
    elif case == "unknown":
        release["images"]["foreign"] = release["images"].pop("litellm")
    elif case == "invalid-id":
        release["images"]["litellm"] = "not-an-image-id"
    else:
        release["images"] = ["services", "console", "litellm"]
    with pytest.raises(cleanup.RetentionError):
        planned(history, receipt, inventory)
    path = tmp_path / "history.json"
    cleanup.store(path, history)
    docker = FakeDocker(inventory)
    with pytest.raises(cleanup.RetentionError):
        cleanup.record(path, docker, REGISTRY, receipt["release"]["commit"], "99", NOW)
    assert cleanup.read_json(path)["blocked"] is True
    assert docker.removed == []


def test_a_legacy_receipt_cannot_authorize_current_two_role_cleanup():
    history, receipt, inventory, _ = legacy_history()
    receipt["release"]["images"]["litellm"] = history["releases"][0]["images"]["litellm"]
    history["releases"][-1] = copy.deepcopy(receipt["release"])
    with pytest.raises(cleanup.RetentionError, match="receipt.*incomplete"):
        planned(history, receipt, inventory)


def test_first_success_only_records_and_will_not_reclaim_existing_images(tmp_path):
    _, receipt, inventory = fixture()
    path = tmp_path / "history.json"
    result = cleanup.record(
        path, FakeDocker(inventory), REGISTRY, receipt["release"]["commit"], "1", NOW
    )
    history = cleanup.read_json(path)
    assert result["status"] == "recorded"
    assert history["eligible_since"] == NOW.isoformat()
    assert planned(history, result, inventory) == []


@pytest.mark.parametrize("service", ["services-api", "agent-controller"])
@pytest.mark.parametrize("prefixes", [None, "", "{", "[]", json.dumps([REGISTRY])])
def test_actual_admission_owners_still_block_recording_and_cleanup(tmp_path, service, prefixes):
    history, receipt, inventory = fixture()
    environment = next(
        item["environment"] for item in inventory["admission"] if item["service"] == service
    )
    if prefixes is None:
        del environment["GEONEMO_AGENT_ALLOWED_IMAGE_PREFIXES"]
    else:
        environment["GEONEMO_AGENT_ALLOWED_IMAGE_PREFIXES"] = prefixes
    with pytest.raises(cleanup.RetentionError):
        planned(history, receipt, inventory)
    docker = FakeDocker(inventory)
    with pytest.raises(cleanup.RetentionError):
        cleanup.record(
            tmp_path / "history.json", docker, REGISTRY, receipt["release"]["commit"], "1", NOW
        )
    assert docker.removed == []


def test_failed_record_leaves_barrier_and_next_success_resets_baseline(tmp_path):
    history, receipt, inventory = fixture()
    path = tmp_path / "history.json"
    cleanup.store(path, history)
    unsafe = copy.deepcopy(inventory)
    unsafe["admission"] = []
    with pytest.raises(cleanup.RetentionError):
        cleanup.record(path, FakeDocker(unsafe), REGISTRY, receipt["release"]["commit"], "1", NOW)
    assert cleanup.read_json(path)["blocked"] is True
    result = cleanup.record(
        path, FakeDocker(inventory), REGISTRY, receipt["release"]["commit"], "2", NOW
    )
    assert cleanup.read_json(path)["eligible_since"] == NOW.isoformat()
    assert planned(cleanup.read_json(path), result, inventory) == []
    assert len(cleanup.read_json(path)["releases"]) == len(history["releases"])


@pytest.mark.parametrize(
    "case", ["new-container", "alias", "build", "admission", "expiry", "history"]
)
def test_rechecks_before_deleting_and_never_expands_selection(tmp_path, case):
    history, receipt, inventory = fixture()
    path = tmp_path / "history.json"
    cleanup.store(path, history)
    candidate = planned(history, receipt, inventory)[0]["image_id"]

    def change(state, calls):
        if calls != 2:
            return
        if case == "new-container":
            state["containers"].append({"Id": "d" * 64, "ImageID": candidate, "State": "created"})
        elif case == "alias":
            next(image for image in state["images"] if image["Id"] == candidate)[
                "RepoDigests"
            ].append(REGISTRY + "/console@sha256:" + "f" * 64)
        elif case == "build":
            state["builds_active"] = True
        elif case == "admission":
            state["admission"] = []

    docker = FakeDocker(inventory, change)
    report = {"removed": []}
    instants = iter([NOW, NOW + timedelta(hours=2) if case == "expiry" else NOW])
    if case == "history":
        original = docker.inventory

        def update_history():
            result = original()
            if docker.calls == 1:
                history["blocked"] = True
                cleanup.store(path, history)
            return result

        docker.inventory = update_history
    with pytest.raises(cleanup.RetentionError):
        cleanup.clean(path, receipt, docker, CI_CONTAINER, "99", report, lambda: next(instants))
    assert docker.removed == []


def test_cleanup_removes_only_planned_ids_and_reports_partial_progress(tmp_path):
    history, receipt, inventory = fixture()
    path = tmp_path / "history.json"
    cleanup.store(path, history)
    selected = planned(history, receipt, inventory)
    docker = FakeDocker(inventory)
    report = {"removed": []}
    cleanup.clean(path, receipt, docker, CI_CONTAINER, "99", report, lambda: NOW)
    assert docker.removed == [row["image_id"] for row in selected]
    assert report["status"] == "complete"
    assert report["retained_deployments"] == 3


def test_delete_refusal_keeps_partial_receipt(tmp_path):
    history, receipt, inventory = fixture()
    path = tmp_path / "history.json"
    cleanup.store(path, history)
    docker = FakeDocker(inventory)
    original = docker.remove

    def refuse_second(image_id, prefix):
        if docker.removed:
            raise cleanup.RetentionError("Docker refused non-force deletion")
        original(image_id, prefix)

    docker.remove = refuse_second
    report = {"removed": []}
    with pytest.raises(cleanup.RetentionError, match="refused"):
        cleanup.clean(path, receipt, docker, CI_CONTAINER, "99", report, lambda: NOW)
    assert report["removed"] == docker.removed
    assert len(report["removed"]) == 1


@pytest.mark.parametrize("mode", ["record", "clean"])
def test_host_wrapper_uses_local_pinned_runtime_and_persists_receipts(tmp_path, mode):
    mock = tmp_path / "docker"
    mock.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "args = sys.argv[1:]\n"
        "with open('calls.jsonl', 'a') as f:\n"
        "    f.write(json.dumps({'args': args, 'host': os.environ['DOCKER_HOST']}) + '\\n')\n"
        "if args[:2] == ['volume', 'inspect']:\n"
        "    if '--format' in args: print('geonemo-services-production')\n"
        "elif args[:2] == ['image', 'inspect']: print('sha256:' + 'a' * 64)\n"
        "elif args[0] == 'ps': print('c' * 64)\n"
        "elif args[0] == 'inspect':\n"
        "    assert args[-1] == 'c' * 64, 'hostname is not a Docker container name'\n"
        "    print('c' * 64 + ' true 99 435729 true build')\n"
        "elif args[0] == 'run':\n"
        "    data = sys.stdin.read()\n"
        "    if data: json.loads(data)\n"
        "    print(json.dumps({'schema_version': 1, 'status': 'complete', 'removed': []}))\n"
        "else: raise SystemExit(10)\n"
    )
    mock.chmod(0o755)
    artifact = tmp_path / "artifacts/deployment/image-release.json"
    artifact.parent.mkdir(parents=True)
    artifact.write_text('{"schema_version":1,"status":"recorded"}')
    result = subprocess.run(
        ["sh", str(ROOT / "deploy/production/post-deploy-images.sh"), mode],
        cwd=tmp_path,
        env={
            **os.environ,
            "PATH": str(tmp_path) + ":" + os.environ["PATH"],
            "CI_REGISTRY_IMAGE": REGISTRY,
            "GEONEMO_RELEASE_REGISTRY": REGISTRY,
            "GEONEMO_LEGACY_AGENT_IMAGE_PREFIX": "registry.example.test/legacy/agents",
            "CI_COMMIT_SHA": "a" * 40,
            "CI_JOB_ID": "99",
            "CI_PROJECT_ID": "435729",
            "HOSTNAME": "runner-xenwgiexx-project-435729-concurrent-0",
            "DOCKER_HOST": "tcp://unsafe.invalid:2375",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    calls = [json.loads(line) for line in (tmp_path / "calls.jsonl").read_text().splitlines()]
    assert all(call["host"] == "unix:///var/run/docker.sock" for call in calls)
    discovery = next(call["args"] for call in calls if call["args"][0] == "ps")
    assert "--no-trunc" in discovery
    for label in (
        "com.gitlab.gitlab-runner.job.id=99",
        "com.gitlab.gitlab-runner.project.id=435729",
        "com.gitlab.gitlab-runner.managed=true",
        "com.gitlab.gitlab-runner.type=build",
    ):
        assert "label=" + label in discovery
    run = next(call["args"] for call in calls if call["args"][0] == "run")
    assert run[run.index("--entrypoint") + 2] == "sha256:" + "a" * 64
    assert "type=volume,src=geonemo-services-image-history,dst=/history" in run
    output = artifact if mode == "record" else artifact.with_name("image-cleanup.json")
    assert json.loads(output.read_text())["status"] == "complete"


BUSY_DOCKER = (
    "import json, os, sys\n"
    "from pathlib import Path\n"
    "args = sys.argv[1:]\n"
    "if args[:2] == ['volume', 'inspect']:\n"
    "    if '--format' in args: print('geonemo-services-production')\n"
    "elif args[:2] == ['image', 'inspect']: print('sha256:' + 'a' * 64)\n"
    "elif args[0] == 'ps': print('c' * 64)\n"
    "elif args[0] == 'inspect': print('c' * 64 + ' true 99 435729 true build')\n"
    "elif args[0] == 'run':\n"
    "    json.loads(sys.stdin.read())\n"
    "    with open('runs', 'a') as f: f.write('run\\n')\n"
    "    runs = len(Path('runs').read_text().splitlines())\n"
    "    if runs <= int(os.environ['BUSY_RUNS']):\n"
    "        status, removed, reason = os.environ['BUSY_STATUS'], [], os.environ['BUSY_REASON']\n"
    "        if status == 'partial': removed = ['sha256:' + 'b' * 64]\n"
    "        print(json.dumps({'schema_version': 1, 'status': status, 'removed': removed,\n"
    "                          'reason': reason}))\n"
    "        raise SystemExit(2)\n"
    "    print(json.dumps({'schema_version': 1, 'status': 'complete', 'removed': []}))\n"
    "else: raise SystemExit(10)\n"
)


def run_busy_wrapper(tmp_path, busy_runs, status="skipped", reason=None):
    for name, body in (
        ("docker", BUSY_DOCKER),
        # Record each wait instead of sleeping; the receipt must already hold the skip.
        (
            "sleep",
            "import shutil, sys\n"
            "with open('sleeps', 'a') as f: f.write(sys.argv[1] + '\\n')\n"
            "shutil.copy('artifacts/deployment/image-cleanup.json', 'during-wait.json')\n",
        ),
    ):
        tool = tmp_path / name
        tool.write_text(f"#!{sys.executable}\n" + body)
        tool.chmod(0o755)
    artifact = tmp_path / "artifacts/deployment/image-release.json"
    artifact.parent.mkdir(parents=True)
    artifact.write_text('{"schema_version":1,"status":"recorded"}')
    result = subprocess.run(
        ["sh", str(ROOT / "deploy/production/post-deploy-images.sh"), "clean"],
        cwd=tmp_path,
        env={
            **os.environ,
            "PATH": str(tmp_path) + ":" + os.environ["PATH"],
            "BUSY_RUNS": str(busy_runs),
            "BUSY_STATUS": status,
            "BUSY_REASON": reason or cleanup.CI_BUSY,
            "CI_REGISTRY_IMAGE": REGISTRY,
            "GEONEMO_RELEASE_REGISTRY": REGISTRY,
            "GEONEMO_LEGACY_AGENT_IMAGE_PREFIX": "registry.example.test/legacy/agents",
            "CI_COMMIT_SHA": "a" * 40,
            "CI_JOB_ID": "99",
            "CI_PROJECT_ID": "435729",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    receipt = json.loads((tmp_path / "artifacts/deployment/image-cleanup.json").read_text())
    assert json.loads(result.stdout) == receipt
    runs = len((tmp_path / "runs").read_text().splitlines())
    sleeps = (tmp_path / "sleeps").read_text().split() if (tmp_path / "sleeps").exists() else []
    return result, receipt, runs, sleeps


def test_cleanup_waits_out_other_ci_jobs_and_rechecks_everything_each_time(tmp_path):
    result, receipt, runs, sleeps = run_busy_wrapper(tmp_path, busy_runs=3)
    assert result.returncode == 0, result.stderr
    assert receipt == {"schema_version": 1, "status": "complete", "removed": []}
    # Every retry is a fresh helper run, which re-runs every check in plan().
    assert runs == 4
    assert sleeps == ["60", "60", "60"]
    assert result.stderr.count("retrying in 60s") == 3
    waiting = json.loads((tmp_path / "during-wait.json").read_text())
    assert waiting == {
        "schema_version": 1,
        "status": "skipped",
        "removed": [],
        "reason": cleanup.CI_BUSY,
    }


def test_cleanup_stops_waiting_after_fifteen_minutes_with_the_skip_receipt(tmp_path):
    result, receipt, runs, sleeps = run_busy_wrapper(tmp_path, busy_runs=100)
    assert result.returncode == 2
    assert receipt == {
        "schema_version": 1,
        "status": "skipped",
        "removed": [],
        "reason": cleanup.CI_BUSY,
    }
    assert sleeps == ["60"] * 15
    assert runs == 16


@pytest.mark.parametrize(
    ("status", "reason"),
    [
        ("skipped", "an image build is active or build accounting is incomplete"),
        ("skipped", "successful deployment receipt is stale, superseded, or incomplete"),
        # Something was removed before a job started: report it, never retry.
        ("partial", None),
    ],
)
def test_cleanup_never_retries_any_other_refusal(tmp_path, status, reason):
    result, receipt, runs, sleeps = run_busy_wrapper(tmp_path, 1, status, reason)
    assert result.returncode == 2
    assert receipt["status"] == status
    assert receipt["reason"] == (reason or cleanup.CI_BUSY)
    assert runs == 1
    assert sleeps == []


@pytest.mark.parametrize("mode", ["record", "clean"])
@pytest.mark.parametrize(
    "case",
    [
        "missing-container",
        "ambiguous",
        "short-id",
        "invalid-id",
        "stopped",
        "wrong-job",
        "wrong-project",
        "wrong-type",
        "wrong-managed",
        "disappeared",
        "foreign-volume",
        "runtime-missing",
        "helper-launch",
        "helper-empty-success",
        "helper-multi-json",
        "helper-invalid-json",
        "helper-skipped",
        "helper-partial",
        "receipt-missing",
        "receipt-invalid",
        "receipt-empty",
        "receipt-skipped",
    ],
)
def test_wrapper_failure_always_saves_receipt_and_identity_failure_never_starts_helper(
    tmp_path, mode, case
):
    mock = tmp_path / "docker"
    mock.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]; case = os.environ['TEST_CASE']\n"
        "with open('calls.jsonl', 'a') as f: f.write(json.dumps(args) + '\\n')\n"
        "if args[0] == 'ps':\n"
        "    values = ['c' * 64]\n"
        "    if case == 'missing-container': values = []\n"
        "    elif case == 'ambiguous': values.append('d' * 64)\n"
        "    elif case == 'short-id': values = ['c' * 12]\n"
        "    elif case == 'invalid-id': values = ['g' * 64]\n"
        "    print('\\n'.join(values))\n"
        "elif args[0] == 'inspect':\n"
        "    if case == 'disappeared': raise SystemExit(1)\n"
        "    values = ['c' * 64, 'true', '99', '435729', 'true', 'build']\n"
        "    positions = {'stopped': (1,'false'), 'wrong-job': (2,'98'),\n"
        "                 'wrong-project': (3,'123'), 'wrong-managed': (4,'false'),\n"
        "                 'wrong-type': (5,'predefined')}\n"
        "    if case in positions: index, value = positions[case]; values[index] = value\n"
        "    print(' '.join(values))\n"
        "elif args[:2] == ['volume', 'inspect']:\n"
        "    if '--format' in args:\n"
        "        print('other-owner' if case == 'foreign-volume' "
        "else 'geonemo-services-production')\n"
        "elif args[:2] == ['image', 'inspect']:\n"
        "    if case == 'runtime-missing': raise SystemExit(1)\n"
        "    print('sha256:' + 'a' * 64)\n"
        "elif args[0] == 'run':\n"
        "    Path('helper-started').touch()\n"
        "    if case == 'helper-launch': raise SystemExit(125)\n"
        "    if case == 'helper-empty-success': raise SystemExit(0)\n"
        "    if case == 'helper-multi-json':\n"
        '        for _ in range(2): print(\'{"schema_version":1,"status":"skipped"}\')\n'
        "        raise SystemExit(2)\n"
        "    if case == 'helper-invalid-json': print('{'); raise SystemExit(2)\n"
        "    status = 'partial' if case == 'helper-partial' else 'skipped'\n"
        "    removed = ['sha256:' + 'b' * 64] if status == 'partial' else []\n"
        "    print(json.dumps({'schema_version': 1, 'status': status, 'removed': removed, "
        "'reason': 'fixture refusal'}))\n"
        "    raise SystemExit(2)\n"
        "else: raise SystemExit(10)\n"
    )
    mock.chmod(0o755)
    artifact = tmp_path / "artifacts/deployment/image-release.json"
    artifact.parent.mkdir(parents=True)
    if case != "receipt-missing":
        artifact.write_text(
            ""
            if case == "receipt-empty"
            else ("{" if case == "receipt-invalid" else '{"schema_version":1,"status":"recorded"}')
        )
        if case == "receipt-skipped":
            artifact.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "status": "skipped",
                        "removed": [],
                        "reason": (
                            "services-api agent admission requires explicit repository prefixes"
                            '\n"quoted"'
                        ),
                    }
                )
            )
    result = subprocess.run(
        ["sh", str(ROOT / "deploy/production/post-deploy-images.sh"), mode],
        cwd=tmp_path,
        env={
            **os.environ,
            "PATH": str(tmp_path) + ":" + os.environ["PATH"],
            "TEST_CASE": case,
            "CI_REGISTRY_IMAGE": REGISTRY,
            "GEONEMO_RELEASE_REGISTRY": REGISTRY,
            "GEONEMO_LEGACY_AGENT_IMAGE_PREFIX": "registry.example.test/legacy/agents",
            "CI_COMMIT_SHA": "a" * 40,
            "CI_JOB_ID": "99",
            "CI_PROJECT_ID": "435729",
            "HOSTNAME": "runner-hostname-is-not-container-name",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    output = artifact if mode == "record" else artifact.with_name("image-cleanup.json")
    receipt = json.loads(output.read_text())
    assert json.loads(result.stdout) == receipt
    assert receipt["schema_version"] == 1
    if mode == "clean" and case == "receipt-skipped":
        assert receipt["reason"] == (
            "deployment recording blocked cleanup: "
            'services-api agent admission requires explicit repository prefixes\n"quoted"'
        )
    if case == "helper-partial":
        assert receipt["status"] == "partial"
        assert receipt["removed"] == ["sha256:" + "b" * 64]
    elif case in {
        "helper-launch",
        "helper-invalid-json",
        "helper-empty-success",
        "helper-multi-json",
    }:
        assert receipt["status"] == "unknown"
        assert receipt["removed"] is None
    else:
        assert receipt["status"] == "skipped"
        assert receipt["removed"] == []
    if case in {
        "missing-container",
        "ambiguous",
        "short-id",
        "invalid-id",
        "stopped",
        "wrong-job",
        "wrong-project",
        "wrong-type",
        "wrong-managed",
        "disappeared",
        "foreign-volume",
        "runtime-missing",
    } or (
        mode == "clean"
        and case in {"receipt-missing", "receipt-invalid", "receipt-empty", "receipt-skipped"}
    ):
        assert not (tmp_path / "helper-started").exists()


def test_history_records_current_live_generation_and_keeps_legacy_images():
    history, _receipt, inventory = fixture()
    commit = history["releases"][-1]["commit"]
    expected = copy.deepcopy(history["releases"][-1]["images"])
    for original in list(inventory["containers"]):
        service = original.get("Labels", {}).get("com.docker.compose.service")
        if service not in cleanup.SERVICES:
            continue
        candidate = copy.deepcopy(original)
        candidate["Id"] = cleanup.digest(["live", service])
        candidate["Labels"].update(
            {
                "com.geonemo.rollout": commit,
                "com.geonemo.rollout.role": service,
                "com.docker.compose.service": f"live-{service}-{commit[:16]}",
            }
        )
        inventory["containers"].append(candidate)
        old = history["releases"][-2]["images"][cleanup.SERVICES[service]]
        original["ImageID"] = old
    assert cleanup.deployment_images(inventory, REGISTRY, commit) == expected


def test_periodic_retention_rechecks_stale_success_and_failed_generation_ownership():
    history, receipt, inventory = fixture()
    later = NOW + timedelta(days=3)
    commit, image_id = "a" * 40, "sha256:" + "a" * 64
    image = {
        "Id": image_id,
        "Created": int(NOW.timestamp()),
        "RepoTags": [f"{REGISTRY}/services:{commit}"],
        "RepoDigests": [f"{REGISTRY}/services@{image_id}"],
    }
    inventory["images"].append(image)
    evidence = [{"commit": commit, "images": {"services": image_id}}]
    with pytest.raises(cleanup.RetentionError, match="stale"):
        cleanup.plan(history, receipt, inventory, CI_CONTAINER, "99", later)
    kwargs = dict(periodic=True, retired_releases=evidence)
    assert image_id in {
        r["image_id"]
        for r in cleanup.plan(history, receipt, inventory, CI_CONTAINER, "99", later, **kwargs)
    }
    inventory["containers"].append({"Id": "d" * 64, "ImageID": image_id, "State": "exited"})
    assert image_id not in {
        r["image_id"]
        for r in cleanup.plan(history, receipt, inventory, CI_CONTAINER, "99", later, **kwargs)
    }
    inventory["containers"].pop()
    image["RepoTags"].append("another-repository:protected")
    assert image_id not in {
        r["image_id"]
        for r in cleanup.plan(history, receipt, inventory, CI_CONTAINER, "99", later, **kwargs)
    }


@pytest.mark.parametrize("value", [None, "", "not a registry"])
def test_an_unset_release_registry_is_refused_not_read_as_legacy(
    tmp_path, monkeypatch, capsys, value
):
    _history, receipt, _inventory = fixture()
    monkeypatch.setattr(cleanup, "HISTORY_ROOT", tmp_path)
    if value is None:
        monkeypatch.delenv(cleanup.RELEASE_REGISTRY_ENV)
    else:
        monkeypatch.setenv(cleanup.RELEASE_REGISTRY_ENV, value)
    with pytest.raises(cleanup.RetentionError, match=cleanup.RELEASE_REGISTRY_ENV):
        cleanup.history_path_for_registry(REGISTRY)
    result = cleanup.main([
        "record", "--registry", REGISTRY,
        "--commit", receipt["release"]["commit"], "--job-id", "99",
    ])
    report = json.loads(capsys.readouterr().out)
    assert result != 0 and report["status"] == "skipped"
    assert cleanup.RELEASE_REGISTRY_ENV in report["reason"]
    assert list(tmp_path.iterdir()) == []

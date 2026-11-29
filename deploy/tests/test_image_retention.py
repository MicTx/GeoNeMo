# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline deletion-boundary tests; no real daemon, images, or service state."""

from __future__ import annotations

import copy
import importlib.util
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "image_retention", ROOT / "deploy/production/image_retention.py"
)
retention = importlib.util.module_from_spec(spec)
spec.loader.exec_module(retention)
NOW = datetime(2026, 10, 2, 22, tzinfo=UTC)
REPO = "registry.example.test/geonemo/services"
IDS = ["sha256:" + str(i) * 64 for i in range(1, 7)]
CONTAINER = "c" * 64


def ref(index):
    return REPO + "@" + IDS[index]


def metadata():
    return {
        "schema_version": 1,
        "host": "host",
        "daemon_id": "daemon",
        "generated_at": NOW.isoformat(),
        "expires_at": (NOW + timedelta(minutes=30)).isoformat(),
        "repositories": {
            REPO: {
                "deployed": ref(0),
                "rollback": [
                    {"image": ref(i), "validated": True, "evidence": "reviewed release receipt"}
                    for i in (1, 2)
                ],
            }
        },
        "configured_images": {"complete": True, "images": []},
        "pending_jobs": {"complete": True, "images": []},
        "maintenance": {
            "generated_at": NOW.isoformat(),
            "expires_at": (NOW + timedelta(minutes=30)).isoformat(),
            "deployments_paused": True,
            "job_submission_paused": True,
            "image_writers_paused": True,
            "operator": "operator",
            "change_reference": "#93",
            "submitter_container_ids": [CONTAINER],
        },
    }


def inventory():
    return {
        "host": "host",
        "daemon_id": "daemon",
        "configured": [],
        "builds_active": False,
        "api_prefix": "/v1.47",
        "images": [
            {
                "Id": image_id,
                "RepoTags": [REPO + ":" + str(i)],
                "RepoDigests": [ref(i)],
                "Size": 1000,
                "SharedSize": 400,
            }
            for i, image_id in enumerate(IDS[:4])
        ],
        "containers": [
            {
                "Id": CONTAINER,
                "ImageID": IDS[0],
                "State": "exited",
                "Labels": {"com.docker.compose.service": "nemo-platform"},
            }
        ],
    }


class FakeDocker:
    def __init__(self, state=None, change=None):
        self.state = state or inventory()
        self.change = change
        self.calls = 0
        self.removed = []

    def inventory(self):
        self.calls += 1
        if self.change:
            self.change(self.state, self.calls)
        return copy.deepcopy(self.state)

    def remove(self, image_id, api_prefix):
        assert api_prefix == "/v1.47"
        self.removed.append(image_id)
        self.state["images"] = [i for i in self.state["images"] if i["Id"] != image_id]
        return [{"Deleted": image_id}]


def reviewed(policy=None, state=None):
    return retention.plan(policy or metadata(), state or inventory(), NOW)


def test_default_plan_protects_deployed_and_two_rollback_releases():
    result = reviewed()
    assert result["mode"] == "dry-run"
    assert [c["image_id"] for c in result["candidates"]] == [IDS[3]]
    assert len(result["protected"]) == 3
    assert result["estimated_unique_bytes"] == 600
    assert "not guaranteed" in result["estimate_note"]


@pytest.mark.parametrize("state", ["running", "exited", "created", "paused", "restarting"])
def test_every_container_protects_its_actual_image_id(state):
    data = inventory()
    data["containers"].append({"Id": "d" * 64, "ImageID": IDS[3], "State": state})
    assert reviewed(state=data)["candidates"] == []


@pytest.mark.parametrize("section", ["configured_images", "pending_jobs"])
def test_digest_resolves_to_id_and_protects_all_tag_aliases(section):
    policy, data = metadata(), inventory()
    policy[section]["images"] = [ref(3)]
    data["images"][3]["RepoTags"].append(REPO + ":another-alias")
    assert reviewed(policy, data)["candidates"] == []


def test_live_container_configuration_adds_protection():
    data = inventory()
    data["configured"] = [(REPO + ":3", "controller configuration")]
    assert reviewed(state=data)["candidates"] == []


@pytest.mark.parametrize("field", ["RepoTags", "RepoDigests"])
def test_one_unowned_alias_protects_the_entire_image(field):
    data = inventory()
    data["images"][3][field].append(
        "registry.example.test/developer/work:" + "tag"
        if field == "RepoTags"
        else "registry.example.test/developer/work@" + IDS[3]
    )
    assert reviewed(state=data)["candidates"] == []


def test_untagged_image_is_not_assumed_owned():
    data = inventory()
    data["images"][3].update(RepoTags=["<none>:<none>"], RepoDigests=None)
    assert reviewed(state=data)["candidates"] == []


@pytest.mark.parametrize(
    "key",
    [
        "configured_images",
        "pending_jobs",
        "repositories",
        "daemon_id",
        "host",
        "generated_at",
        "expires_at",
    ],
)
def test_missing_protection_section_fails_closed(key):
    policy = metadata()
    del policy[key]
    with pytest.raises(retention.RetentionError):
        reviewed(policy)


@pytest.mark.parametrize("section", ["configured_images", "pending_jobs"])
def test_false_completeness_and_missing_lists_fail_closed(section):
    policy = metadata()
    policy[section]["complete"] = False
    with pytest.raises(retention.RetentionError):
        reviewed(policy)
    policy[section] = {"complete": True}
    with pytest.raises(retention.RetentionError):
        reviewed(policy)


def test_missing_local_pin_invalid_rollback_and_expired_evidence_fail_closed():
    policy = metadata()
    policy["pending_jobs"]["images"] = [ref(5)]
    with pytest.raises(retention.RetentionError, match="missing from local"):
        reviewed(policy)
    policy = metadata()
    policy["repositories"][REPO]["rollback"][0]["validated"] = False
    with pytest.raises(retention.RetentionError, match="validation evidence"):
        reviewed(policy)
    with pytest.raises(retention.RetentionError, match="current"):
        retention.plan(metadata(), inventory(), NOW + timedelta(hours=1))


def test_wildcard_scope_and_unknown_container_image_fail_closed():
    policy = metadata()
    policy["repositories"][REPO + "/*"] = policy["repositories"].pop(REPO)
    with pytest.raises(retention.RetentionError, match="exact repositories"):
        reviewed(policy)
    data = inventory()
    data["containers"][0]["ImageID"] = IDS[5]
    with pytest.raises(retention.RetentionError, match="container image"):
        reviewed(state=data)


def test_unknown_shared_accounting_has_no_misleading_savings_number():
    data = inventory()
    data["images"][3]["SharedSize"] = -1
    assert reviewed(state=data)["estimated_unique_bytes"] is None


def test_apply_removes_only_reviewed_full_ids_after_preflight_and_recheck():
    docker = FakeDocker()
    result = retention.apply(metadata(), reviewed(), docker, now=lambda: NOW)
    assert result["status"] == "complete"
    assert docker.removed == [IDS[3]]
    assert docker.calls == 2


def test_new_candidates_cannot_expand_the_approved_deletion_set():
    docker = FakeDocker()
    docker.state["images"].append(
        {
            "Id": IDS[4],
            "RepoTags": [REPO + ":new"],
            "RepoDigests": [],
            "Size": 1000,
            "SharedSize": 0,
        }
    )
    retention.apply(metadata(), reviewed(), docker, now=lambda: NOW)
    assert docker.removed == [IDS[3]]


def test_new_container_between_preflight_and_deletion_prevents_removal():
    def change(data, calls):
        if calls == 2:
            data["containers"].append({"Id": "d" * 64, "ImageID": IDS[3], "State": "running"})

    docker = FakeDocker(change=change)
    with pytest.raises(retention.RetentionError, match="become protected"):
        retention.apply(metadata(), reviewed(), docker, now=lambda: NOW)
    assert docker.removed == []


def test_alias_movement_between_preflight_and_deletion_prevents_removal():
    def change(data, calls):
        if calls == 2:
            data["images"][3]["RepoTags"].append(REPO + ":other")

    docker = FakeDocker(change=change)
    with pytest.raises(retention.RetentionError, match="aliases changed"):
        retention.apply(metadata(), reviewed(), docker, now=lambda: NOW)
    assert docker.removed == []


@pytest.mark.parametrize(
    ("state", "labels", "names", "expected"),
    [
        ("running", {"com.gitlab.gitlab-runner.managed": "true"}, [], True),
        # Another project's job on the shared runner counts the same as this project's.
        (
            "running",
            {
                "com.gitlab.gitlab-runner.managed": "true",
                "com.gitlab.gitlab-runner.project.id": "1",
            },
            [],
            True,
        ),
        ("running", None, ["/runner-abc-project-1-concurrent-0-build"], True),
        ("exited", {"com.gitlab.gitlab-runner.managed": "true"}, ["/runner-abc"], False),
        ("running", {"com.gitlab.gitlab-runner.managed": "false"}, ["/services-api"], False),
        ("running", {"com.docker.compose.service": "services-api"}, [], False),
    ],
)
def test_ci_job_running_counts_every_running_runner_container(state, labels, names, expected):
    container = {"Id": "d" * 64, "State": state, "Labels": labels, "Names": names}
    assert retention.ci_job_running(container) is expected


@pytest.mark.parametrize(
    "key",
    [
        "maintenance",
        "deployments_paused",
        "job_submission_paused",
        "image_writers_paused",
        "operator",
        "submitter_container_ids",
    ],
)
def test_incomplete_maintenance_blocks_apply(key):
    policy = metadata()
    if key == "maintenance":
        del policy[key]
    else:
        del policy["maintenance"][key]
    docker = FakeDocker()
    with pytest.raises(retention.RetentionError):
        retention.apply(policy, reviewed(policy), docker, now=lambda: NOW)
    assert docker.removed == []


@pytest.mark.parametrize(
    "case", ["running_submitter", "omitted_submitter", "ci", "build", "unknown_builds"]
)
def test_admission_or_ci_activity_blocks_apply(case):
    docker = FakeDocker()
    if case == "running_submitter":
        docker.state["containers"][0]["State"] = "running"
    elif case == "omitted_submitter":
        docker.state["containers"].append(
            {
                "Id": "d" * 64,
                "ImageID": IDS[0],
                "State": "exited",
                "Labels": {"com.docker.compose.service": "services-api"},
            }
        )
    elif case == "ci":
        docker.state["containers"].append(
            {
                "Id": "d" * 64,
                "ImageID": IDS[0],
                "State": "running",
                "Names": ["/runner-project-build"],
            }
        )
    else:
        docker.state["builds_active"] = case == "build" or None
    with pytest.raises(retention.RetentionError):
        retention.apply(metadata(), reviewed(), docker, now=lambda: NOW)
    assert docker.removed == []


def test_modified_manifest_or_protected_candidate_blocks_all_deletion():
    policy = metadata()
    policy["configured_images"]["images"] = [ref(3)]
    docker = FakeDocker()
    with pytest.raises(retention.RetentionError, match="exact protection manifest"):
        retention.apply(policy, reviewed(), docker, now=lambda: NOW)
    result = reviewed()
    result["candidates"].append(result["protected"][0])
    with pytest.raises(retention.RetentionError, match="become protected"):
        retention.apply(metadata(), result, docker, now=lambda: NOW)
    assert docker.removed == []


def test_expiry_is_rechecked_before_each_deletion():
    clock = iter([NOW, NOW + timedelta(hours=1)])
    docker = FakeDocker()
    with pytest.raises(retention.RetentionError, match="current"):
        retention.apply(metadata(), reviewed(), docker, now=lambda: next(clock))
    assert docker.removed == []


def test_delete_request_cannot_force_or_prune_parent_images(monkeypatch):
    docker = retention.Docker()
    calls = []
    monkeypatch.setattr(docker, "request", lambda *args: calls.append(args))
    docker.remove(IDS[3], "/v1.47")
    assert calls == [("DELETE", "/v1.47/images/sha256%3A" + "4" * 64 + "?force=false&noprune=true")]
    with pytest.raises(retention.RetentionError):
        docker.remove(REPO + ":3", "/v1.47")


def test_remote_docker_transport_is_rejected():
    with pytest.raises(retention.RetentionError, match="local Unix socket"):
        retention.Docker("tcp://remote:2375")


def test_exclusive_lock_blocks_concurrent_cleanup(tmp_path):
    lock = tmp_path / "retention.lock"
    with retention.exclusive_lock(lock):
        with pytest.raises(retention.RetentionError, match="lock is unavailable"):
            with retention.exclusive_lock(lock):
                pytest.fail("second cleanup acquired the lock")


def test_cli_defaults_to_read_only_and_preserves_input_evidence(tmp_path, monkeypatch, capsys):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(metadata()))
    monkeypatch.setattr(retention, "validate_policy", lambda *args: [])
    monkeypatch.setattr(retention, "plan", lambda *args: {"mode": "dry-run"})
    docker = FakeDocker()
    monkeypatch.setattr(retention, "Docker", lambda *_: docker)
    assert retention.main(["--manifest", str(manifest)]) == 0
    assert json.loads(capsys.readouterr().out)["mode"] == "dry-run"
    assert docker.removed == []
    original = manifest.read_text()
    assert retention.main(["--manifest", str(manifest), "--output", str(manifest)]) == 2
    assert manifest.read_text() == original
    assert docker.removed == []


def daemon_responses():
    state = inventory()
    return {
        "/version": {"ApiVersion": "1.47"},
        "/v1.47/info": {"ID": "daemon", "Name": "host"},
        "/v1.47/system/df": {"Images": state["images"], "BuildCache": [{"InUse": False}]},
        "/v1.47/containers/json?all=1": state["containers"],
        "/v1.47/containers/" + CONTAINER + "/json": {
            "Id": CONTAINER,
            "Image": IDS[0],
            "Config": {"Env": ["PROVIDER_TOKEN=secret", "GEONEMO_SERVICES_IMAGE=" + ref(0)]},
        },
    }


def test_docker_collection_reads_all_containers_and_only_reports_image_settings(monkeypatch):
    responses = daemon_responses()
    calls = []
    docker = retention.Docker()

    def request(method, path):
        calls.append((method, path))
        return copy.deepcopy(responses[path])

    monkeypatch.setattr(docker, "request", request)
    monkeypatch.setattr(retention.socket, "gethostname", lambda: "host.example.test")
    state = docker.inventory()
    assert all(method == "GET" for method, _ in calls)
    assert ("GET", "/v1.47/containers/json?all=1") in calls
    assert state["configured"] == [(ref(0), "container configuration: " + CONTAINER)]
    assert "secret" not in json.dumps(state)
    assert "secret" not in json.dumps(reviewed(state=state))


@pytest.mark.parametrize(
    "fault",
    [
        "missing_env",
        "changed_image",
        "missing_builds",
        "missing_in_use",
        "remote_daemon",
        "wrong_container",
    ],
)
def test_incomplete_daemon_protection_metadata_is_rejected(monkeypatch, fault):
    responses = daemon_responses()
    detail = responses["/v1.47/containers/" + CONTAINER + "/json"]
    if fault == "missing_env":
        detail["Config"] = {}
    elif fault == "changed_image":
        detail["Image"] = IDS[3]
    elif fault == "wrong_container":
        detail["Id"] = "e" * 64
    elif fault == "missing_builds":
        del responses["/v1.47/system/df"]["BuildCache"]
    elif fault == "missing_in_use":
        responses["/v1.47/system/df"]["BuildCache"] = [{}]
    else:
        responses["/v1.47/info"]["Name"] = "another-host"
    docker = retention.Docker()
    monkeypatch.setattr(docker, "request", lambda method, path: responses[path])
    monkeypatch.setattr(retention.socket, "gethostname", lambda: "host")
    with pytest.raises(retention.RetentionError):
        docker.inventory()


def test_docker_refusal_records_prior_removals_and_stops_without_force():
    data = inventory()
    data["images"].append(
        {"Id": IDS[4], "RepoTags": [REPO + ":4"], "RepoDigests": [], "Size": 1000, "SharedSize": 0}
    )
    docker = FakeDocker(data)
    original_remove = docker.remove

    def remove(image_id, prefix):
        if image_id == IDS[4]:
            raise retention.RetentionError("Docker DELETE failed (409)")
        return original_remove(image_id, prefix)

    docker.remove = remove
    report = {}
    with pytest.raises(retention.RetentionError, match="409"):
        retention.apply(metadata(), reviewed(state=data), docker, now=lambda: NOW, report=report)
    assert report["removed"] == [IDS[3]]
    assert report["status"] == "blocked"


def test_cli_apply_checks_missing_plan_and_unwritable_receipt_before_deletion(
    tmp_path, monkeypatch, capsys
):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(metadata()))
    monkeypatch.setattr(retention, "validate_policy", lambda *args: [])
    docker = FakeDocker()
    monkeypatch.setattr(retention, "Docker", lambda *_: docker)
    assert retention.main(["--manifest", str(manifest), "--apply"]) == 2
    assert "--reviewed-plan" in json.loads(capsys.readouterr().out)["error"]
    assert (
        retention.main(
            [
                "--manifest",
                str(manifest),
                "--apply",
                "--output",
                str(tmp_path / "absent" / "receipt.json"),
            ]
        )
        == 2
    )
    assert docker.calls == 0
    assert docker.removed == []


def collect_environment(monkeypatch, environment, *, service="services-api"):
    responses = daemon_responses()
    responses["/v1.47/containers/json?all=1"][0]["Labels"] = {"com.docker.compose.service": service}
    responses["/v1.47/containers/" + CONTAINER + "/json"]["Config"]["Env"] = environment
    calls = []
    docker = retention.Docker()

    def request(method, path):
        calls.append((method, path))
        return copy.deepcopy(responses[path])

    monkeypatch.setattr(docker, "request", request)
    monkeypatch.setattr(retention.socket, "gethostname", lambda: "host")
    state = docker.inventory()
    assert all(method == "GET" for method, _ in calls)
    assert len(state["containers"]) == 1 and state["builds_active"] is False
    return state


@pytest.mark.parametrize("service", ["services-api", "unrelated-stopped-fixture"])
def test_valid_bare_environment_names_are_unset_without_losing_image_protection(
    monkeypatch, service
):
    state = collect_environment(
        monkeypatch,
        ["PATH", "_OPTION_9", "GEONEMO_AGENT_ALLOWED_IMAGE_PREFIXES", "GEONEMO_SERVICES_IMAGE"],
        service=service,
    )
    assert state["configured"] == []
    assert [row["image_id"] for row in reviewed(state=state)["candidates"]] == [IDS[3]]
    if service == "services-api":
        assert state["admission"] == [
            {"container_id": CONTAINER, "service": service, "environment": {}}
        ]
    else:
        assert state["admission"] == []


def test_mixed_unset_and_assigned_environment_preserves_images_and_admission(monkeypatch):
    state = collect_environment(
        monkeypatch,
        [
            "UNSET_OPTION",
            "GEONEMO_UNSET_IMAGE",
            "GEONEMO_EMPTY_IMAGE=",
            "GEONEMO_AGENT_ALLOWED_IMAGE_PREFIXES=registry.example.test/jobs/",
            "GEONEMO_SERVICES_IMAGE=" + ref(3),
            "VESSEL_JOB_IMAGE=" + ref(1),
            "PRIVATE_TOKEN=synthetic=secret",
        ],
    )
    assert state["configured"] == [
        (ref(3), "container configuration: " + CONTAINER),
        (ref(1), "container configuration: " + CONTAINER),
    ]
    assert state["admission"][0]["environment"] == {
        "GEONEMO_EMPTY_IMAGE": "",
        "GEONEMO_AGENT_ALLOWED_IMAGE_PREFIXES": "registry.example.test/jobs/",
        "GEONEMO_SERVICES_IMAGE": ref(3),
        "VESSEL_JOB_IMAGE": ref(1),
    }
    result = reviewed(state=state)
    assert result["candidates"] == []
    assert {row["image_id"] for row in result["protected"]} == set(IDS[:4])
    assert "synthetic=secret" not in json.dumps(state)
    assert "synthetic=secret" not in json.dumps(result)


@pytest.mark.parametrize(
    "entry",
    [
        None,
        17,
        True,
        {},
        [],
        "",
        "=value",
        "1NAME",
        "1NAME=value",
        "BAD-NAME",
        "BAD-NAME=value",
        "BAD NAME=value",
        "KEY\n",
        "KEY\x00=value",
    ],
)
def test_invalid_environment_entries_still_fail_complete_inventory(monkeypatch, entry):
    with pytest.raises(retention.RetentionError, match="configuration inventory is incomplete"):
        collect_environment(monkeypatch, ["VALID_UNSET", "GEONEMO_SERVICES_IMAGE=" + ref(3), entry])


def test_assigned_empty_admission_prefix_is_not_confused_with_unset(monkeypatch):
    state = collect_environment(monkeypatch, ["GEONEMO_AGENT_ALLOWED_IMAGE_PREFIXES="])
    assert state["admission"][0]["environment"] == {"GEONEMO_AGENT_ALLOWED_IMAGE_PREFIXES": ""}
    assert state["configured"] == []


@pytest.mark.parametrize(
    "entries",
    [
        ["GEONEMO_AGENT_ALLOWED_IMAGE_PREFIXES=safe", "GEONEMO_AGENT_ALLOWED_IMAGE_PREFIXES"],
        ["GEONEMO_AGENT_ALLOWED_IMAGE_PREFIXES", "GEONEMO_AGENT_ALLOWED_IMAGE_PREFIXES=safe"],
        ["GEONEMO_SERVICES_IMAGE=" + ref(0), "GEONEMO_SERVICES_IMAGE=" + ref(3)],
        ["GEONEMO_SERVICES_IMAGE=" + ref(3), "GEONEMO_SERVICES_IMAGE=" + ref(3)],
        ["GEONEMO_UNSET_IMAGE", "GEONEMO_UNSET_IMAGE"],
        ["VESSEL_JOB_IMAGE=" + ref(1), "VESSEL_JOB_IMAGE=" + ref(1)],
        ["VESSEL_JOB_IMAGE=" + ref(1), "VESSEL_JOB_IMAGE=" + ref(3)],
        ["GEONEMO_AGENT_ALLOWED_IMAGE_PREFIXES=safe", "GEONEMO_AGENT_ALLOWED_IMAGE_PREFIXES=safe"],
        ["GEONEMO_AGENT_ALLOWED_IMAGE_PREFIXES=safe", "GEONEMO_AGENT_ALLOWED_IMAGE_PREFIXES=other"],
    ],
)
@pytest.mark.parametrize("service", ["services-api", "unrelated-stopped-fixture"])
def test_duplicate_environment_names_reject_ambiguous_protection_inventory(
    monkeypatch, entries, service
):
    with pytest.raises(retention.RetentionError, match="configuration inventory is incomplete"):
        collect_environment(monkeypatch, entries, service=service)


def test_environment_names_remain_case_sensitive(monkeypatch):
    state = collect_environment(
        monkeypatch, ["OPTION", "option=value", "GEONEMO_SERVICES_IMAGE=" + ref(3)]
    )
    assert state["configured"] == [(ref(3), "container configuration: " + CONTAINER)]
    assert reviewed(state=state)["candidates"] == []


@pytest.mark.parametrize("service", ["services-api", "unrelated-stopped-fixture"])
@pytest.mark.parametrize(
    "duplicates",
    [
        ["CI_ENVIRONMENT_URL=https://first.example", "CI_ENVIRONMENT_URL=https://second.example"],
        ["CI_ENVIRONMENT_URL=same", "CI_ENVIRONMENT_URL=same"],
        ["UNSET_KEY", "UNSET_KEY"],
        ["GEONEMO_TRACING_ENABLED=0", "GEONEMO_TRACING_ENABLED=1"],
    ],
)
def test_unrelated_duplicate_environment_does_not_hide_protected_images(
    monkeypatch, service, duplicates
):
    state = collect_environment(
        monkeypatch,
        duplicates
        + [
            "GEONEMO_SERVICES_IMAGE=" + ref(3),
            "VESSEL_JOB_IMAGE=" + ref(1),
            "GEONEMO_AGENT_ALLOWED_IMAGE_PREFIXES=registry.example.test/jobs/",
        ],
        service=service,
    )
    assert state["configured"] == [
        (ref(3), "container configuration: " + CONTAINER),
        (ref(1), "container configuration: " + CONTAINER),
    ]
    assert reviewed(state=state)["candidates"] == []
    assert {row["image_id"] for row in reviewed(state=state)["protected"]} == set(IDS[:4])
    if service == "services-api":
        assert state["admission"][0]["environment"] == {
            "GEONEMO_SERVICES_IMAGE": ref(3),
            "VESSEL_JOB_IMAGE": ref(1),
            "GEONEMO_AGENT_ALLOWED_IMAGE_PREFIXES": "registry.example.test/jobs/",
        }
    else:
        assert state["admission"] == []
    assert "first.example" not in json.dumps(state)

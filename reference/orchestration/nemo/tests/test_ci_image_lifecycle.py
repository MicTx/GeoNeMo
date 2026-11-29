# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline checks for disposable image reuse and cross-job protection."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

FILE = Path(__file__).resolve().parents[1] / "ci/image_lifecycle.py"
spec = importlib.util.spec_from_file_location("ci_image_lifecycle", FILE)
ci = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ci)
KEY = "a" * 64
REF = f"registry.test/team/project/ci-cache-review/console:content-{KEY}"
IMAGE_ID = "sha256:" + "b" * 64


def image(ref=REF, key=KEY):
    return {
        "Id": IMAGE_ID,
        "Size": 100,
        "RepoTags": [ref],
        "RepoDigests": [ref.rsplit(":", 1)[0] + "@sha256:" + "d" * 64],
        "Config": {"Labels": {ci.PREFIX + "schema": "1", ci.PREFIX + "input": key}},
    }


def runner(job="10", project="1"):
    return {
        "Id": f"runner-{job}",
        "State": "running",
        "ImageID": "sha256:" + "c" * 64,
        "Labels": {
            "com.gitlab.gitlab-runner.job.id": job,
            "com.gitlab.gitlab-runner.project.id": project,
            "com.gitlab.gitlab-runner.managed": "true",
            "com.gitlab.gitlab-runner.type": "build",
        },
    }


class FakeDocker:
    def __init__(self):
        self.image = None
        self.running = [runner()]
        self.removed = []

    def request(self, method, path, **kwargs):
        if path == "/networks":
            return []
        if path == "/volumes":
            return {"Volumes": []}
        raise AssertionError((method, path))

    def info(self):
        return {"ID": "test-daemon"}

    def inspect_image(self, ref):
        if self.image and (ref == self.image["Id"] or ref in self.image["RepoTags"]):
            return self.image
        return None

    def containers(self):
        return self.running

    def remove_image(self, reference):
        if reference in self.image["RepoTags"]:
            self.image["RepoTags"].remove(reference)
            if self.image["RepoTags"]:
                repository = reference.rsplit(":", 1)[0]
                self.image["RepoDigests"] = [
                    ref
                    for ref in self.image["RepoDigests"]
                    if not ref.startswith(repository + "@")
                ]
                return
        self.removed.append(self.image["Id"])
        self.image = None


def state():
    return {"schema": 1, "daemon": "test-daemon", "jobs": {}, "images": {}, "builders": {}}


def receipt():
    return {
        "images_removed": [],
        "resources_removed": [],
        "leases_released": [],
        "retained": [],
    }


def test_complete_inputs_include_bytes_modes_names_and_arguments(tmp_path):
    file = tmp_path / "Dockerfile"
    file.write_text("FROM base@sha256:abc")
    original = ci.fingerprint(tmp_path, ["Dockerfile"], ["arch=amd64"])
    assert original == ci.fingerprint(tmp_path, ["Dockerfile"], ["arch=amd64"])
    assert original != ci.fingerprint(tmp_path, ["Dockerfile"], ["arch=arm64"])
    file.chmod(0o755)
    assert original != ci.fingerprint(tmp_path, ["Dockerfile"], ["arch=amd64"])
    file.chmod(0o644)
    file.write_text("FROM different@sha256:def")
    assert original != ci.fingerprint(tmp_path, ["Dockerfile"], ["arch=amd64"])


def test_missing_or_symlink_inputs_refused(tmp_path):
    with pytest.raises(ci.Refusal):
        ci.fingerprint(tmp_path, ["missing"], [])
    (tmp_path / "link").symlink_to("/etc/passwd")
    with pytest.raises(ci.Refusal):
        ci.fingerprint(tmp_path, ["link"], [])


@pytest.mark.parametrize(
    "ref",
    [
        "registry.test/team/agents/a:main",
        "console:latest",
        REF.replace("content-", "job-"),
        REF + "/../evil",
    ],
)
def test_only_disposable_exact_references_allowed(ref):
    with pytest.raises(ci.Refusal):
        ci.validate_ref(ref)


def test_build_once_and_reuse_with_two_job_leases():
    docker, s = FakeDocker(), state()
    assert ci.acquire(s, docker, "1", "10", REF, 1)["status"] == "build"
    docker.running.append(runner("11"))
    assert ci.acquire(s, docker, "1", "11", REF, 2)["status"] == "wait"
    docker.image = image()
    ci.complete(s, docker, "1", "10", REF, 3)
    assert ci.acquire(s, docker, "1", "11", REF, 4)["image_id"] == IMAGE_ID
    r = receipt()
    ci.release(s, docker, "1-10", r)
    ci.collect(s, docker, 100000, 0, r)
    assert not docker.removed
    assert r["retained"][0]["reason"] == "active or unresolved job lease"
    ci.release(s, docker, "1-11", r)
    ci.collect(s, docker, 100000, 0, r)
    assert docker.removed == [IMAGE_ID]


def test_failed_builder_releases_reservation_for_waiting_job():
    docker, s = FakeDocker(), state()
    ci.acquire(s, docker, "1", "10", REF, 1)
    ci.release(s, docker, "1-10", receipt())
    docker.running = [runner("11")]
    assert ci.acquire(s, docker, "1", "11", REF, 2)["status"] == "build"


def test_stopped_builder_hands_its_reservation_to_a_waiting_job():
    docker, s = FakeDocker(), state()
    ci.acquire(s, docker, "1", "10", REF, 1)
    docker.running.append(runner("11"))
    assert ci.acquire(s, docker, "1", "11", REF, 2) == {
        "status": "wait",
        "reference": REF,
        "builder": "1-10",
    }
    # A canceled job's build container stops; its after_script has not run yet.
    docker.running[0] = {**runner("10"), "State": "exited"}
    assert ci.acquire(s, docker, "1", "11", REF, 3) == {
        "status": "build",
        "reference": REF,
        "replaced_builder": "1-10",
    }
    assert s["builders"][REF] == "1-11"
    # The stopped job keeps its record and refs for its own cleanup or the sweep.
    assert REF in s["jobs"]["1-10"]["refs"]
    # Its after_script restarts the container. It cannot complete the build, and its
    # cleanup leaves the new reservation in place.
    docker.running[0] = runner("10")
    docker.image = image()
    with pytest.raises(ci.Refusal):
        ci.complete(s, docker, "1", "10", REF, 4)
    r = receipt()
    ci.release(s, docker, "1-10", r)
    assert r["leases_released"] == ["1-10"]
    assert s["builders"][REF] == "1-11"
    assert ci.complete(s, docker, "1", "11", REF, 5)["status"] == "ready"


@pytest.mark.parametrize(
    "status,result",
    [
        ("running", "wait"),
        ("paused", "wait"),
        ("restarting", "wait"),
        ("exited", "build"),
        ("dead", "build"),
        (None, "build"),
    ],
)
def test_only_a_stopped_or_missing_build_container_releases_a_reservation(status, result):
    docker, s = FakeDocker(), state()
    ci.acquire(s, docker, "1", "10", REF, 1)
    docker.running = [runner("11")]
    if status:
        docker.running.append({**runner("10"), "State": status})
    assert ci.acquire(s, docker, "1", "11", REF, 2)["status"] == result


def test_reservation_without_a_job_record_is_never_taken_over():
    docker, s = FakeDocker(), state()
    s["builders"][REF] = "1-9"
    assert ci.acquire(s, docker, "1", "10", REF, 1)["status"] == "wait"
    assert s["builders"][REF] == "1-9"


def test_other_job_cannot_complete_reservation():
    docker, s = FakeDocker(), state()
    ci.acquire(s, docker, "1", "10", REF, 1)
    docker.running.append(runner("11"))
    docker.image = image()
    with pytest.raises(ci.Refusal):
        ci.complete(s, docker, "1", "11", REF, 2)


def test_wrong_input_image_cannot_be_published():
    docker, s = FakeDocker(), state()
    ci.acquire(s, docker, "1", "10", REF, 1)
    docker.image = image(key="f" * 64)
    with pytest.raises(ci.Refusal):
        ci.complete(s, docker, "1", "10", REF, 2)


@pytest.mark.parametrize(
    "alias",
    [
        "registry.test/team/console:production",
        "registry.test/team/console:backup",
        "registry.test/team/console:rollback",
        "registry.test/team/agents/a:commit",
    ],
)
def test_release_backup_rollback_and_workload_aliases_protect(alias):
    docker, s = FakeDocker(), state()
    s["images"][REF] = {"last_used": 0}
    docker.image = image()
    docker.image["RepoTags"].append(alias)
    ci.collect(s, docker, 100000, 0, receipt())
    assert not docker.removed


@pytest.mark.parametrize("status", ["running", "exited", "created"])
def test_all_existing_containers_protect_images(status):
    docker, s = FakeDocker(), state()
    s["images"][REF] = {"last_used": 0}
    docker.image = image()
    docker.running = [{"Id": "production", "ImageID": IMAGE_ID, "State": status}]
    ci.collect(s, docker, 100000, 0, receipt())
    assert not docker.removed


def test_cache_age_and_idempotent_cleanup():
    docker, s = FakeDocker(), state()
    s["images"][REF] = {"last_used": 100}
    docker.image = image()
    ci.collect(s, docker, 101, 86400, receipt())
    assert not docker.removed
    ci.collect(s, docker, 100000, 86400, receipt())
    ci.collect(s, docker, 100001, 86400, receipt())
    assert docker.removed == [IMAGE_ID]


def test_image_becoming_protected_between_checks_is_not_deleted():
    docker, s = FakeDocker(), state()
    s["images"][REF] = {"last_used": 0}
    docker.image = image()
    calls = 0

    def changing(ref):
        nonlocal calls
        calls += 1
        if calls == 3:
            docker.image["RepoTags"].append("registry.test/team/console:backup")
        return docker.image

    docker.inspect_image = changing
    with pytest.raises(ci.Refusal):
        ci.collect(s, docker, 100000, 0, receipt())
    assert not docker.removed


def test_daemon_identity_mismatch_refused(tmp_path):
    (tmp_path / "leases.json").write_text(json.dumps({**state(), "daemon": "other"}))
    with pytest.raises(ci.Refusal), ci.state_file(tmp_path, FakeDocker()):
        pass


def test_partial_work_keeps_state_after_exception(tmp_path):
    with pytest.raises(ci.Refusal), ci.state_file(tmp_path, FakeDocker()) as s:
        s["images"][REF] = {"last_used": 10}
        raise ci.Refusal("later cleanup failed")
    assert REF in json.loads((tmp_path / "leases.json").read_text())["images"]


def test_orphan_recovery_requires_terminal_status_and_absent_runner(monkeypatch):
    docker, s = FakeDocker(), state()
    ci.acquire(s, docker, "1", "10", REF, 0)
    checked = []

    def terminal(*args):
        checked.append(args)
        return True

    monkeypatch.setattr(ci, "terminal_job", terminal)
    ci.sweep(s, docker, "https://gitlab.test", "token", 10000, 3600, receipt(), ["1"])
    assert "1-10" in s["jobs"]
    assert not checked
    docker.running = []
    ci.sweep(s, docker, "https://gitlab.test", "token", 10000, 3600, receipt(), ["2"])
    assert not checked
    ci.sweep(s, docker, "https://gitlab.test", "token", 10000, 3600, receipt(), ["1"])
    assert "1-10" not in s["jobs"]
    assert len(checked) == 1


def test_unknown_gitlab_status_keeps_lease(monkeypatch):
    docker, s = FakeDocker(), state()
    ci.acquire(s, docker, "1", "10", REF, 0)
    docker.running = []
    monkeypatch.setattr(ci, "terminal_job", lambda *args: False)
    ci.sweep(s, docker, "https://gitlab.test", "token", 10000, 3600, receipt(), ["1"])
    assert "1-10" in s["jobs"]


def test_compose_and_platform_ownership_is_exact():
    assert ci.owned_container(
        {"Labels": {"com.docker.compose.project": "geonemo-services-ci-10"}},
        "geonemo-services-ci-10",
    )
    assert not ci.owned_container(
        {"Labels": {"com.docker.compose.project": "geonemo-services-ci-100"}},
        "geonemo-services-ci-10",
    )
    assert not ci.owned_container(
        {"Labels": {"nmp.nvidia.com/jobs_controller_instance_id": "geonemo-services-ci-10"}},
        "geonemo-services-ci-10",
    )


def test_size_budget_evicts_idle_cache_even_before_age_limit():
    docker, s = FakeDocker(), state()
    s["images"][REF] = {"last_used": 100}
    docker.image = image()
    ci.collect(s, docker, 101, 86400, receipt(), max_bytes=50)
    assert docker.removed == [IMAGE_ID]


def test_size_budget_preserves_active_job_image():
    docker, s = FakeDocker(), state()
    ci.acquire(s, docker, "1", "10", REF, 100)
    docker.image = image()
    ci.complete(s, docker, "1", "10", REF, 100)
    ci.collect(s, docker, 101, 86400, receipt(), max_bytes=0)
    assert not docker.removed


def test_unknown_existing_image_cannot_be_claimed():
    docker, s = FakeDocker(), state()
    docker.image = image(key="f" * 64)
    with pytest.raises(ci.Refusal):
        ci.acquire(s, docker, "1", "10", REF, 1)


def test_failed_push_is_not_a_reusable_cache_hit():
    docker, s = FakeDocker(), state()
    docker.image = image()
    docker.image["RepoDigests"] = []
    assert ci.acquire(s, docker, "1", "10", REF, 1)["status"] == "build"
    with pytest.raises(ci.Refusal):
        ci.complete(s, docker, "1", "10", REF, 2)
    ci.release(s, docker, "1-10", receipt())
    assert ci.acquire(s, docker, "1", "10", REF, 3)["status"] == "build"


def test_preview_does_not_remove_images():
    docker, s = FakeDocker(), state()
    s["images"][REF] = {"last_used": 0}
    docker.image = image()
    report = receipt()
    ci.collect(s, docker, 100000, 0, report, apply=False)
    assert report["images_planned"] == [
        {"reference": REF, "image_id": IMAGE_ID, "aliases": [REF]}
    ]
    assert not docker.removed
    assert REF in s["images"]


def test_sweep_preview_does_not_remove_resources(monkeypatch):
    docker, s = FakeDocker(), state()
    ci.acquire(s, docker, "1", "10", REF, 0)
    docker.running = []
    monkeypatch.setattr(ci, "terminal_job", lambda *args: True)
    report = receipt()
    ci.sweep(
        s,
        docker,
        "https://gitlab.example.test",
        "token",
        10000,
        3600,
        report,
        ["1"],
        apply=False,
    )
    assert report["leases_planned"] == ["1-10"]
    assert not report["leases_released"]
    assert not docker.removed


def test_generic_job_cleanup_removes_only_exact_owned_containers():
    docker, s = FakeDocker(), state()
    ci.acquire(s, docker, "1", "10", REF, 0)
    owned = {"Id": "owned", "Labels": {ci.PREFIX + "job": "1-10"}, "Names": ["test"]}
    other = {"Id": "other", "Labels": {ci.PREFIX + "job": "1-100"}, "Names": ["other"]}
    production = {"Id": "prod", "Labels": {}, "Names": ["production"]}
    docker.running.extend([owned, other, production])
    mutations = []

    def request(method, path, **kwargs):
        if method == "GET" and path == "/containers/owned/json":
            return {"Config": {"Labels": owned["Labels"]}}
        if method == "DELETE":
            mutations.append(path)
            return None
        raise AssertionError((method, path))

    docker.request = request
    ci.release(s, docker, "1-10", receipt())
    assert mutations == ["/containers/owned?force=1&v=0"]


def test_unknown_gitlab_evidence_never_releases_lease(monkeypatch):
    docker, s = FakeDocker(), state()
    ci.acquire(s, docker, "1", "10", REF, 0)
    docker.running = []

    def unavailable(*args):
        raise ci.Refusal("GitLab unavailable")

    monkeypatch.setattr(ci, "terminal_job", unavailable)
    with pytest.raises(ci.Refusal):
        ci.sweep(
            s,
            docker,
            "https://gitlab.example.test",
            "token",
            10000,
            3600,
            receipt(),
            ["1"],
        )
    assert "1-10" in s["jobs"]


@pytest.mark.parametrize("status", ["paused", "restarting", "created"])
def test_orphan_recovery_preserves_a_runner_that_can_resume(monkeypatch, status):
    docker, s = FakeDocker(), state()
    ci.acquire(s, docker, "1", "10", REF, 0)
    docker.running[0]["State"] = status
    monkeypatch.setattr(ci, "terminal_job", lambda *args: True)
    ci.sweep(s, docker, "https://gitlab.example.test", "token", 10000, 3600, receipt(), ["1"])
    assert "1-10" in s["jobs"]


def test_known_review_and_protected_aliases_can_be_collected_together():
    docker, s = FakeDocker(), state()
    other = REF.replace("ci-cache-review", "ci-cache-protected")
    s["images"] = {REF: {"last_used": 0}, other: {"last_used": 0}}
    docker.image = image()
    docker.image["RepoTags"].append(other)
    docker.image["RepoDigests"].append(other.rsplit(":", 1)[0] + "@sha256:" + "d" * 64)
    report = receipt()
    ci.collect(s, docker, 100000, 0, report)
    assert docker.removed == [IMAGE_ID]
    assert report["aliases_removed"] == [REF, other]
    assert not s["images"]


def test_lease_on_another_alias_protects_the_whole_image():
    docker, s = FakeDocker(), state()
    other = REF.replace("ci-cache-review", "ci-cache-protected")
    ci.acquire(s, docker, "1", "10", other, 0)
    s["images"][REF] = {"last_used": 0}
    docker.image = image()
    docker.image["RepoTags"].append(other)
    ci.collect(s, docker, 100000, 0, receipt(), max_bytes=0)
    assert not docker.removed


def test_unregistered_ci_alias_does_not_authorize_deletion():
    docker, s = FakeDocker(), state()
    s["images"][REF] = {"last_used": 0}
    docker.image = image()
    docker.image["RepoTags"].append(REF.replace("ci-cache-review", "ci-cache-protected"))
    ci.collect(s, docker, 100000, 0, receipt())
    assert not docker.removed


def test_backup_alias_added_during_untagging_stops_collection():
    docker, s = FakeDocker(), state()
    other = REF.replace("ci-cache-review", "ci-cache-protected")
    s["images"] = {REF: {"last_used": 0}, other: {"last_used": 0}}
    docker.image = image()
    docker.image["RepoTags"].append(other)
    original = docker.remove_image

    def changing(ref):
        original(ref)
        if docker.image:
            docker.image["RepoTags"].append("registry.test/team/console:backup")

    docker.remove_image = changing
    report = receipt()
    with pytest.raises(ci.Refusal):
        ci.collect(s, docker, 100000, 0, report)
    assert report["aliases_removed"] == [REF]
    assert not docker.removed
    assert "registry.test/team/console:backup" in docker.image["RepoTags"]


def test_registry_only_release_is_pinned_on_shared_daemon(monkeypatch):
    monkeypatch.setenv("CI_COMMIT_BRANCH", "main")
    monkeypatch.setenv("CI_DEFAULT_BRANCH", "main")
    monkeypatch.setenv("CI_COMMIT_REF_PROTECTED", "true")
    docker, s = FakeDocker(), state()
    ci.acquire(s, docker, "1", "10", REF, 0)
    docker.image = image()
    ci.complete(s, docker, "1", "10", REF, 1)
    release_ref = "registry.test/team/project/agents/eo@sha256:" + "d" * 64
    assert ci.pin_release(s, docker, "1", "10", REF, release_ref)["status"] == "pinned"
    ci.release(s, docker, "1-10", receipt())
    report = receipt()
    ci.collect(s, docker, 100000, 0, report, max_bytes=0)
    assert not docker.removed
    assert (
        report["retained"][0]["reason"] == "published release; maintenance protection required"
    )


def test_explicit_ci_only_daemon_can_evict_promoted_local_copy(monkeypatch):
    monkeypatch.setenv("CI_COMMIT_BRANCH", "main")
    monkeypatch.setenv("CI_DEFAULT_BRANCH", "main")
    monkeypatch.setenv("CI_COMMIT_REF_PROTECTED", "true")
    docker, s = FakeDocker(), state()
    docker.info = lambda: {"ID": "test-daemon", "Labels": ["com.geonemo.ci-only=true"]}
    ci.acquire(s, docker, "1", "10", REF, 0)
    docker.image = image()
    ci.complete(s, docker, "1", "10", REF, 1)
    release_ref = "registry.test/team/project/agents/eo@sha256:" + "d" * 64
    assert ci.pin_release(s, docker, "1", "10", REF, release_ref)["status"] == "not-required"
    ci.release(s, docker, "1-10", receipt())
    ci.collect(s, docker, 100000, 0, receipt(), max_bytes=0)
    assert docker.removed == [IMAGE_ID]


def test_release_pin_requires_exact_published_digest(monkeypatch):
    monkeypatch.setenv("CI_COMMIT_BRANCH", "main")
    monkeypatch.setenv("CI_DEFAULT_BRANCH", "main")
    monkeypatch.setenv("CI_COMMIT_REF_PROTECTED", "true")
    docker, s = FakeDocker(), state()
    ci.acquire(s, docker, "1", "10", REF, 0)
    docker.image = image()
    with pytest.raises(ci.Refusal):
        ci.pin_release(
            s, docker, "1", "10", REF, "registry.test/team/project/agents/eo@sha256:" + "e" * 64
        )
    assert not s["images"][REF].get("release_pins")


def test_production_pins_do_not_consume_disposable_warm_cache_budget():
    docker, s = FakeDocker(), state()
    # One promoted image and a separate warm review image. The published
    # footprint must not force premature eviction of the disposable image.
    other = REF.replace("console", "runtime").replace(KEY, "e" * 64)
    protected = image(ref=other, key="e" * 64)
    protected["Id"] = "sha256:" + "f" * 64
    s["images"][other] = {
        "last_used": 0,
        "image_id": protected["Id"],
        "release_pins": ["registry.test/team/project/runtime@sha256:" + "d" * 64],
    }
    s["images"][REF] = {"last_used": 100}
    docker.image = image()
    original = docker.inspect_image
    docker.inspect_image = lambda ref: (
        protected if ref in {other, protected["Id"]} else original(ref)
    )
    ci.collect(s, docker, 101, 86400, receipt(), max_bytes=100)
    assert not docker.removed


def test_state_upgrade_preserves_legacy_release_pins(tmp_path):
    docker, legacy = FakeDocker(), state()
    release_ref = "registry.test/team/project/runtime@sha256:" + "d" * 64
    legacy["images"][REF] = {
        "last_used": 0,
        "image_id": IMAGE_ID,
        "release_pins": [release_ref],
    }
    (tmp_path / "leases.json").write_text(json.dumps(legacy))
    with ci.state_file(tmp_path, docker) as upgraded:
        assert upgraded["schema"] == ci.STATE_SCHEMA == 2
        assert upgraded["release_images"][IMAGE_ID]["references"] == [release_ref]
    saved = json.loads((tmp_path / "leases.json").read_text())
    assert saved["schema"] == 2
    assert saved["release_images"][IMAGE_ID]["cache_references"] == [REF]


def test_new_build_for_same_key_cannot_erase_prior_image_release_pin(monkeypatch):
    monkeypatch.setenv("CI_COMMIT_BRANCH", "main")
    monkeypatch.setenv("CI_DEFAULT_BRANCH", "main")
    monkeypatch.setenv("CI_COMMIT_REF_PROTECTED", "true")
    docker, s = FakeDocker(), state()
    ci.acquire(s, docker, "1", "10", REF, 0)
    docker.image = image()
    ci.complete(s, docker, "1", "10", REF, 1)
    release_ref = "registry.test/team/project/runtime@sha256:" + "d" * 64
    ci.pin_release(s, docker, "1", "10", REF, release_ref)
    docker.image = None
    ci.acquire(s, docker, "1", "10", REF, 2)
    docker.image = image()
    docker.image["Id"] = "sha256:" + "f" * 64
    ci.complete(s, docker, "1", "10", REF, 3)
    assert s["images"][REF]["image_id"] != IMAGE_ID
    assert s["release_images"][IMAGE_ID]["references"] == [release_ref]


def test_release_pin_refuses_missing_default_branch(monkeypatch):
    monkeypatch.delenv("CI_COMMIT_BRANCH", raising=False)
    monkeypatch.delenv("CI_DEFAULT_BRANCH", raising=False)
    monkeypatch.setenv("CI_COMMIT_REF_PROTECTED", "true")
    docker, s = FakeDocker(), state()
    ci.acquire(s, docker, "1", "10", REF, 0)
    docker.image = image()
    with pytest.raises(ci.Refusal):
        ci.pin_release(
            s, docker, "1", "10", REF, "registry.test/team/project/runtime@sha256:" + "d" * 64
        )


@pytest.mark.parametrize(
    "trusted,server,token",
    [
        (None, "https://gitlab.example.test", "token"),
        ("https://gitlab.example.test", "https://other.example.test", "token"),
        ("http://gitlab.example.test", "http://gitlab.example.test", "token"),
        ("https://gitlab.example.test", "", "token"),
        ("https://gitlab.example.test", "https://gitlab.example.test", ""),
    ],
)
def test_the_sweep_token_goes_only_to_the_named_https_gitlab(
    monkeypatch, trusted, server, token
):
    if trusted is None:
        monkeypatch.delenv("CI_SERVER_URL", raising=False)
    else:
        monkeypatch.setenv("CI_SERVER_URL", trusted)
    monkeypatch.setattr(
        ci.urllib.request, "build_opener", lambda *a: pytest.fail("no request may be made")
    )
    with pytest.raises(ci.Refusal, match="HTTPS GitLab"):
        ci.terminal_job(server, "1", "10", token, 10000, 3600)

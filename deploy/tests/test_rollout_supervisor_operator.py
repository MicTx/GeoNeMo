# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline proposal checks: private files + simulated Docker/process ownership only."""

import hashlib
import importlib.util
import io
import json
import os
import stat
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "deploy/production"))
spec = importlib.util.spec_from_file_location(
    "proposal", ROOT / "deploy/production/rollout_supervisor.py"
)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
COMMIT = "a" * 40


@pytest.fixture(autouse=True)
def environment(monkeypatch):
    for key, value in {
        "CI_PROJECT_ID": "629224",
        "CI_COMMIT_SHA": COMMIT,
        "CI_COMMIT_BRANCH": "main",
        "CI_DEFAULT_BRANCH": "main",
        "CI_COMMIT_REF_PROTECTED": "true",
        "GEONEMO_RETRIEVAL_MAINTENANCE_APPROVED": "1",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("GEONEMO_DEPLOYMENT_LOCKED", raising=False)
    monkeypatch.setattr(m.signal, "signal", lambda *args: None)


@pytest.fixture
def files(tmp_path):
    worker = tmp_path / "operation.py"
    worker.write_text("import json,sys; print(json.dumps(sys.argv[1:]))\n")
    worker.chmod(0o600)
    manifest = tmp_path / "manifest.json"
    value = {
        "format": "geonemo-host-operator/v1",
        "operation": "retrieval-maintenance",
        "source_commit": COMMIT,
        "worker": str(worker),
        "worker_sha256": hashlib.sha256(worker.read_bytes()).hexdigest(),
        "argv": ["--plan", "literal-value"],
    }

    def save():
        manifest.write_text(json.dumps(value))
        manifest.chmod(0o600)
        return [
            "--operator-manifest",
            str(manifest),
            "--operator-manifest-sha256",
            hashlib.sha256(manifest.read_bytes()).hexdigest(),
        ]

    return worker, manifest, value, save


def test_default_deploy_command_unchanged():
    with ExitStack() as stack:
        assert m.selected_child([".env.production"], stack) == (
            ["sh", "deploy/production/deploy-production.sh", ".env.production"],
            False,
        )


def test_exact_worker_snapshot_no_shell_and_cleanup(files, tmp_path):
    worker, manifest, value, save = files
    marker = tmp_path / "SHOULD_NOT_EXIST"
    value["argv"] = ["$(touch " + str(marker) + ")", "; echo hello", "a b"]
    with ExitStack() as stack:
        child, operator = m.selected_child(save(), stack)
        assert operator
        snapshot = Path(child[3])
        assert snapshot.stat().st_mode & 0o777 == 0o400
        worker.write_text('raise RuntimeError("changed after verification")\n')
        result = subprocess.run(child, capture_output=True, text=True, check=True)
        assert json.loads(result.stdout) == value["argv"] and not marker.exists()
    assert not snapshot.exists()


@pytest.mark.parametrize(
    "change",
    [
        lambda v: v.update(operation="arbitrary-command"),
        lambda v: v.update(source_commit="b" * 40),
        lambda v: v.update(worker_sha256="0" * 64),
        lambda v: v.update(extra="forbidden"),
        lambda v: v.update(argv=["bad\0arg"]),
        lambda v: v.update(argv=["x"] * 65),
    ],
)
def test_manifest_identity_schema_digest_guards(files, change):
    worker, manifest, value, save = files
    change(value)
    with ExitStack() as stack, pytest.raises(m.RolloutError):
        m.selected_child(save(), stack)


def test_manifest_hash_required(files):
    *_, save = files
    args = save()
    args[-1] = "0" * 64
    with ExitStack() as stack, pytest.raises(m.RolloutError, match="manifest checksum"):
        m.selected_child(args, stack)


@pytest.mark.parametrize("kind", ["symlink", "public", "too-large"])
def test_worker_file_boundary(files, tmp_path, kind):
    worker, manifest, value, save = files
    if kind == "symlink":
        alias = tmp_path / "alias.py"
        alias.symlink_to(worker)
        value["worker"] = str(alias)
    elif kind == "public":
        worker.chmod(0o644)
    else:
        worker.write_bytes(b" " * (1024 * 1024 + 1))
        value["worker_sha256"] = hashlib.sha256(worker.read_bytes()).hexdigest()
    with ExitStack() as stack, pytest.raises(m.RolloutError):
        m.selected_child(save(), stack)


@pytest.mark.parametrize(
    "key,value", [("CI_PROJECT_ID", "other"), ("GEONEMO_RETRIEVAL_MAINTENANCE_APPROVED", "0")]
)
def test_private_operator_approval(files, monkeypatch, key, value):
    *_, save = files
    monkeypatch.setenv(key, value)
    with ExitStack() as stack, pytest.raises(m.RolloutError):
        m.selected_child(save(), stack)


def test_nonprotected_main_stops_before_private_file_or_docker_access(monkeypatch):
    monkeypatch.setenv("CI_COMMIT_REF_PROTECTED", "false")
    monkeypatch.setattr(
        m, "selected_child", lambda *a: pytest.fail("private file selection happened")
    )
    with pytest.raises(m.RolloutError, match="protected main"):
        m.main()


class Docker:
    def __init__(self, *, host=None, api=True, owner=True):
        self.host = host or os.environ["GEONEMO_PRODUCTION_HOST"]
        self.api, self.owner = api, owner
        self.commands = []

    def run(self, *args):
        self.commands.append(args)
        if args[0] == "info":
            return self.host if args[-1] == "{{.Name}}" else "/var/lib/docker"
        if args[:2] == ("volume", "inspect"):
            return json.dumps(
                [{"Labels": {"com.docker.compose.project": m.PROJECT if self.owner else "other"}}]
            )
        return ""

    def containers(self):
        return (
            [
                {
                    "Id": "api",
                    "Image": "sha256:known",
                    "Config": {"Labels": {"com.docker.compose.service": "services-api"}},
                }
            ]
            if self.api
            else []
        )


class Process:
    def __init__(self, owner, kind):
        self.owner, self.kind = owner, kind
        self.stdin = io.StringIO()
        self.stdout = io.StringIO(json.dumps({"status": owner.lease_status}) + "\n")
        self.returncode = None
        self.pid = 4711

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def poll(self):
        if self.kind == "lease":
            return 1 if self.owner.lease_failed else None
        return self.returncode

    def wait(self, timeout):
        if self.kind == "lease":
            return 0
        if timeout == 10:
            self.returncode = self.owner.child_result
            if self.owner.lose_during_wait:
                self.owner.lease_failed = True
        else:
            self.returncode = -15
        return self.returncode


class Processes:
    def __init__(
        self, *, lease_status="locked", lease_failed=False, lose_during_wait=False, child_result=0
    ):
        self.lease_status = lease_status
        self.lease_failed = lease_failed
        self.lose_during_wait = lose_during_wait
        self.child_result = child_result
        self.calls = []

    def __call__(self, argv, **kwargs):
        kind = "lease" if argv[0] == "docker" else "child"
        self.calls.append((kind, argv, kwargs, os.environ.get("GEONEMO_DEPLOYMENT_LOCKED")))
        return Process(self, kind)


def setup(monkeypatch, **kwargs):
    docker = Docker()
    processes = Processes(**kwargs)
    monkeypatch.setattr(m, "Docker", lambda: docker)
    monkeypatch.setattr(m.subprocess, "Popen", processes)
    kills = []
    monkeypatch.setattr(m.os, "killpg", lambda *args: kills.append(args))
    return docker, processes, kills


def test_same_real_lease_guards_and_child_lifetime(monkeypatch):
    docker, processes, kills = setup(monkeypatch)
    assert m.supervise(["/approved/worker", "literal"], operator=True) == 0
    assert [x[0] for x in processes.calls] == ["lease", "child"]
    lease = processes.calls[0]
    assert m.LOCK_PROGRAM in lease[1]
    assert m.ROUTES_VOLUME + ":/routes" in lease[1] and "sha256:known" in lease[1]
    child = processes.calls[1]
    assert (
        child[1] == ["/approved/worker", "literal"]
        and child[2]["start_new_session"]
        and child[3] == "1"
    )
    assert not kills


@pytest.mark.parametrize("status", ["lease_busy", "insufficient_docker_headroom"])
def test_lease_refusal_never_starts_operator(monkeypatch, status):
    _, processes, _ = setup(monkeypatch, lease_status=status)
    with pytest.raises(m.RolloutError):
        m.supervise(["/approved/worker"], operator=True)
    assert [x[0] for x in processes.calls] == ["lease"]


def test_lease_loss_terminates_only_owned_child_group(monkeypatch):
    _, _, kills = setup(monkeypatch, lease_failed=True)
    with pytest.raises(m.RolloutError, match="lost"):
        m.supervise(["/approved/worker"], operator=True)
    assert kills == [(4711, m.signal.SIGTERM)]


def test_lease_loss_during_successful_child_exit_does_not_report_success(monkeypatch):
    _, _, kills = setup(monkeypatch, lose_during_wait=True)
    with pytest.raises(m.RolloutError, match="lost"):
        m.supervise(["/approved/worker"], operator=True)
    assert not kills


def test_operator_nonzero_exit_propagates(monkeypatch):
    setup(monkeypatch, child_result=7)
    assert m.supervise(["/approved/worker"], operator=True) == 7


@pytest.mark.parametrize("bad", ["host", "api", "owner"])
def test_host_api_and_routes_owner_before_operator(monkeypatch, bad):
    docker = Docker(
        host="other" if bad == "host" else None,
        api=bad != "api",
        owner=bad != "owner",
    )
    monkeypatch.setattr(m, "Docker", lambda: docker)
    monkeypatch.setattr(
        m.subprocess, "Popen", lambda *a, **k: pytest.fail("operator/lease started")
    )
    with pytest.raises(m.RolloutError):
        m.supervise(["/approved/worker"], operator=True)


def test_maintenance_ci_is_manual_protected_and_waits_for_complete_delivery():
    import yaml

    component = yaml.safe_load((ROOT / "ci/server/.gitlab-ci.yml").read_text())
    job = component["retrieval_maintenance"]
    assert job["tags"] == ["gpu-deploy"] and job["interruptible"] is False
    assert job["resource_group"] == component["deploy_services"]["resource_group"]
    assert set(job["needs"]) == {"container_smoke", "build_deploy_images"}
    assert job["rules"][0] == {
        "if": "$CI_COMMIT_BRANCH == $CI_DEFAULT_BRANCH && "
        '$CI_COMMIT_REF_PROTECTED == "true" && $GEONEMO_RUN_RETRIEVAL_MAINTENANCE == "1"',
        "when": "manual",
        "allow_failure": False,
    }
    assert job["rules"][1] == {"when": "never"}
    assert job["environment"]["deployment_tier"] == "production"
    assert component["deploy_services"]["script"] == [
        "python3 deploy/production/rollout_supervisor.py .env.production"
    ]
    assert job["script"] == [
        "python3 deploy/production/rollout_supervisor.py "
        '--operator-manifest "$GEONEMO_RETRIEVAL_OPERATOR_MANIFEST" '
        '--operator-manifest-sha256 "$GEONEMO_RETRIEVAL_OPERATOR_MANIFEST_SHA256" '
        '--operator-worker-source "$GEONEMO_RETRIEVAL_OPERATOR_WORKER"'
    ]
    generated = yaml.safe_load((ROOT / "ci/pipelines/server.yml").read_text())[
        "server:retrieval_maintenance"
    ]
    needs = {entry if isinstance(entry, str) else entry["job"] for entry in generated["needs"]}
    assert needs == {"server:container_smoke", "server:build_deploy_images", "delivery_ready"}
    assert generated["rules"][-1] == {"when": "never"}
    assert all(
        rule["when"] == "manual"
        and rule["allow_failure"] is False
        and 'CI_COMMIT_REF_PROTECTED == "true"' in rule["if"]
        and 'GEONEMO_RUN_RETRIEVAL_MAINTENANCE == "1"' in rule["if"]
        for rule in generated["rules"][:-1]
    )


def test_maintenance_pipeline_cannot_queue_deployment_or_dependent_cleanup():
    import yaml

    component = yaml.safe_load((ROOT / "ci/server/.gitlab-ci.yml").read_text())
    never = {"if": '$GEONEMO_RUN_RETRIEVAL_MAINTENANCE == "1"', "when": "never"}
    normal = {"if": '$CI_COMMIT_BRANCH == $CI_DEFAULT_BRANCH && $CI_COMMIT_REF_PROTECTED == "true"'}
    for name in ("deploy_services", "cleanup_deployed_images"):
        # GitLab first-match rules omit these jobs before their normal protected rule.
        assert component[name]["rules"] == [never, normal]
    from deploy_parts import missing

    # The NeMo agents' pipeline is rendered only while that part is here (section 2.7).
    agents_here = not missing("reference/orchestration/nemo")
    jobs = yaml.safe_load((ROOT / "ci/pipelines/server.yml").read_text())
    if agents_here:
        jobs |= yaml.safe_load((ROOT / "ci/pipelines/nemo.yml").read_text())
    assert jobs["server:deploy_services"]["rules"][0] == never
    consumers = []
    for name, job in jobs.items():
        for need in job.get("needs", []):
            dependency = need if isinstance(need, str) else need["job"]
            if dependency == "server:deploy_services":
                consumers.append(name)
                assert job["rules"][0] == never
                # Preserve the required normal deployment dependency; no optional bypass.
                assert isinstance(need, dict) and need.get("optional") is not True
    assert set(consumers) == {"server:cleanup_deployed_images"} | (
        {"nemo:publish_agent_releases"} if agents_here else set()
    )
    if not agents_here:
        return
    maintenance = jobs["nemo:publish_agent_releases_after_maintenance"]
    assert {entry["job"] for entry in maintenance["needs"]} == {
        "nemo:download_services_client",
        "nemo:python_contract",
        "nemo:package_agent_images",
        "delivery_ready",
        "server:retrieval_maintenance",
    }
    assert all(entry.get("optional") is not True for entry in maintenance["needs"])
    assert all("needs" not in rule for rule in maintenance["rules"])
    assert all(
        rule["when"] == "manual" and rule["allow_failure"] is False
        for rule in maintenance["rules"][:-1]
    )


def test_maintenance_authenticates_registry_without_exposing_password():
    import yaml

    component = yaml.safe_load((ROOT / "ci/server/.gitlab-ci.yml").read_text())
    login = (
        'echo "$CI_REGISTRY_PASSWORD" | docker login -u "$CI_REGISTRY_USER" '
        '--password-stdin "$CI_REGISTRY"'
    )
    assert login in component["deploy_services"]["before_script"]
    assert component["retrieval_maintenance"]["before_script"] == [
        "apk add --no-cache curl jq python3",
        login,
    ]


def test_file_variable_installs_exact_worker_at_private_job_path(files, tmp_path, monkeypatch):
    source, manifest, value, save = files
    destination = tmp_path / "job-private" / "worker.py"
    monkeypatch.setattr(m, "OPERATOR_WORKER", destination)
    value["worker"] = str(destination)
    argv = save()
    original_manifest = manifest.read_bytes()
    original_source = source.read_bytes()
    with ExitStack() as stack:
        child, operator = m.selected_child([*argv, "--operator-worker-source", str(source)], stack)
        assert operator and destination.read_bytes() == original_source
        assert destination.stat().st_mode & 0o777 == 0o400
        assert destination.parent.stat().st_mode & 0o777 == 0o700
        assert manifest.read_bytes() == original_manifest
        assert subprocess.run(child, capture_output=True, text=True, check=True).returncode == 0


@pytest.mark.parametrize("failure", ["digest", "path", "existing", "large", "symlink"])
def test_file_variable_installation_refuses_unreviewed_or_existing_files(
    files, tmp_path, monkeypatch, failure
):
    source, manifest, value, save = files
    destination = tmp_path / "job-private" / "worker.py"
    monkeypatch.setattr(m, "OPERATOR_WORKER", destination)
    value["worker"] = str(destination)
    if failure == "digest":
        value["worker_sha256"] = "0" * 64
    if failure == "path":
        value["worker"] = str(tmp_path / "other.py")
    if failure == "existing":
        destination.parent.mkdir(mode=0o700)
        destination.write_text("preserve me")
    if failure == "large":
        source.write_bytes(b"x" * 10001)
        value["worker_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    if failure == "symlink":
        alias = tmp_path / "alias.py"
        alias.symlink_to(source)
        source = alias
    with ExitStack() as stack, pytest.raises((m.RolloutError, FileExistsError)):
        m.selected_child([*save(), "--operator-worker-source", str(source)], stack)
    if failure == "existing":
        assert destination.read_text() == "preserve me"
    else:
        assert not destination.exists()


@pytest.mark.parametrize("mode", [0o644, 0o666, 0o600])
def test_file_variables_are_tightened_without_changing_approved_bytes(
    files, tmp_path, monkeypatch, mode
):
    source, manifest, value, save = files
    destination = tmp_path / "job-private" / "worker.py"
    monkeypatch.setattr(m, "OPERATOR_WORKER", destination)
    value["worker"] = str(destination)
    argv = save()
    manifest.chmod(mode)
    source.chmod(mode)
    before = {path: path.read_bytes() for path in (manifest, source)}
    with ExitStack() as stack:
        child, operator = m.selected_child([*argv, "--operator-worker-source", str(source)], stack)
        assert operator
        assert (
            json.loads(subprocess.run(child, capture_output=True, text=True, check=True).stdout)
            == value["argv"]
        )
    for path, body in before.items():
        assert path.read_bytes() == body
        assert path.stat().st_mode & 0o777 == 0o600
    assert destination.stat().st_mode & 0o777 == 0o400


@pytest.mark.parametrize("kind", ["symlink", "hardlink", "foreign", "oversize", "empty"])
def test_file_variable_tightening_rejects_unsafe_input_before_chmod(tmp_path, monkeypatch, kind):
    source = tmp_path / "file-variable"
    source.write_bytes(b"reviewed")
    source.chmod(0o666)
    selected = source
    if kind == "symlink":
        selected = tmp_path / "alias"
        selected.symlink_to(source)
    if kind == "hardlink":
        os.link(source, tmp_path / "alias")
    if kind == "foreign":
        actual_uid = os.getuid()
        monkeypatch.setattr(m.os, "getuid", lambda: actual_uid + 1)
    if kind == "oversize":
        source.write_bytes(b"x" * 10001)
    if kind == "empty":
        source.write_bytes(b"")
    monkeypatch.setattr(m.os, "fchmod", lambda *args: pytest.fail("unsafe file chmodded"))
    with pytest.raises(m.RolloutError):
        m.make_file_variable_private(selected, 10000)
    assert source.stat().st_mode & 0o777 == 0o666


@pytest.mark.parametrize(
    "when", ["before-open", "before-open-fifo", "during-chmod", "after-chmod-path-replaced"]
)
def test_file_variable_tightening_rejects_identity_or_content_races(tmp_path, monkeypatch, when):
    source = tmp_path / "file-variable"
    source.write_bytes(b"reviewed")
    source.chmod(0o666)
    original_open, original_chmod = m.os.open, m.os.fchmod
    opened = []

    def replace_path():
        replacement = tmp_path / "replacement"
        replacement.write_bytes(b"changed")
        replacement.chmod(0o644)
        os.replace(replacement, source)

    def open_file(path, flags):
        assert flags & os.O_NOFOLLOW and flags & os.O_NONBLOCK
        if when == "before-open-fifo":
            source.unlink()
            os.mkfifo(source, 0o600)
        if when == "before-open":
            replace_path()
        descriptor = original_open(path, flags)
        opened.append(descriptor)
        return descriptor

    def chmod_file(descriptor, mode):
        assert descriptor in opened and mode == 0o600
        original_chmod(descriptor, mode)
        if when == "during-chmod":
            source.write_bytes(b"changed-length")
        if when == "after-chmod-path-replaced":
            replace_path()

    monkeypatch.setattr(m.os, "open", open_file)
    monkeypatch.setattr(m.os, "fchmod", chmod_file)
    with pytest.raises(m.RolloutError, match="file variable changed"):
        m.make_file_variable_private(source, 10000)
    for descriptor in opened:
        with pytest.raises(OSError):
            os.fstat(descriptor)
    if when == "before-open-fifo":
        assert stat.S_ISFIFO(source.stat().st_mode)
    elif when != "during-chmod":
        assert source.stat().st_mode & 0o777 == 0o644


def test_manifest_public_file_stays_rejected_without_explicit_file_variable_mode(files):
    _, manifest, _, save = files
    argv = save()
    manifest.chmod(0o644)
    with ExitStack() as stack, pytest.raises(m.RolloutError, match="must be private"):
        m.selected_child(argv, stack)
    assert manifest.stat().st_mode & 0o777 == 0o644

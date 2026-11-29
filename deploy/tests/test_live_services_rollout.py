# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy
import importlib.util
import json
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import compose_stack
from deploy_parts import needs

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "deploy/production"))
spec = importlib.util.spec_from_file_location(
    "live_rollout", ROOT / "deploy/production/live_services_rollout.py"
)
rollout = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rollout)
SHA = "a" * 40
OLD = "b" * 40


def config():
    roles = (*rollout.ROLES, "postgres", "phoenix", "nemo-platform", "web-ingress")
    return {
        "name": rollout.PROJECT,
        "services": {
            role: {
                "image": f"registry.test/{role}:{SHA}",
                "environment": {},
                "networks": {"backend": None},
                "ports": ["8000:8000"],
            }
            for role in roles
        },
        "volumes": {},
        "networks": {"backend": {"name": "backend"}},
    }


def container(name, settings):
    labels = {"com.docker.compose.service": name, **settings.get("labels", {})}
    return {
        "Id": name,
        "Image": "sha256:" + "c" * 64,
        "State": {"Running": True, "Restarting": False},
        "RestartCount": 0,
        "Config": {
            "Labels": labels,
            "Hostname": name,
            "Env": [f"{k}={v}" for k, v in settings.get("environment", {}).items()],
        },
        "HostConfig": {"RestartPolicy": {"Name": "unless-stopped"}},
    }


class Docker:
    def __init__(self, base, *, modern=False, failure=None):
        self.rows = [container(name, settings) for name, settings in base["services"].items()]
        self.commands = []
        self.models = []
        self.inputs = []
        self.files = {}
        self.failure = failure
        self.failures = 0
        self.schema_before = None
        self.schema_after = None
        self.gkb_version = 2
        if modern:
            old_model, old_names = rollout.generation_config(base, OLD)
            self.rows.extend(container(n, s) for n, s in old_model["services"].items())
            self.files["active.json"] = json.dumps({"main_sha": OLD, "names": old_names})
            self.rows = [c for c in self.rows if c["Id"] != "agent-controller"]
        else:
            self.files["active.json"] = "{}"

    def processes(self, identifier):
        return self.run("top", identifier, "-eo", "pid,args")

    def containers(self):
        return copy.deepcopy(self.rows)

    def inspect(self, identifier):
        return copy.deepcopy(next(row for row in self.rows if row["Id"] == identifier))

    def volume(self, image, program, *, input=None):
        if program == rollout.READ_FILE:
            return self.files["active.json"]
        self.files.update(json.loads(input))
        return ""

    def compose(self, model, *args, input=None):
        self.commands.append(("compose", *args))
        self.models.append(copy.deepcopy(model))
        self.inputs.append(input)
        if "--online" in args and self.failure == "migration":
            raise rollout.RolloutError("migration failed")
        if "migrate-layers" in args:
            if self.failure == "layer_migration":
                return ""
            # Match the real CLI's indented, multi-line output.
            return json.dumps(
                {"applied": ["collection-layers"], "mode": "administration"},
                sort_keys=True,
                indent=2,
            )
        if "issue-deployment-check" in args:
            return json.dumps(
                {"api": {"token": "api-check-secret"}, "mcp": {"token": "mcp-check-secret"}}
            )
        if "up" in args or "create" in args:
            if args[0] == "create":
                assert args[:2] == ("create", "--no-build")
                assert "--no-deps" not in args  # Unsupported by real Compose create.
                selected = args[2:]
            else:
                selected = args[args.index("--no-deps") + 1 :]
            for name in selected:
                if not any(c["Id"] == name for c in self.rows):
                    row = container(name, model["services"][name])
                    row["State"]["Running"] = "up" in args
                    self.rows.append(row)
                elif "up" in args:
                    next(c for c in self.rows if c["Id"] == name)["State"]["Running"] = True
        return ""

    def run(self, *args, input=None):
        self.commands.append(args)
        if args[0] == "kill" and args[-2] in {"INT", "TERM"}:
            row = next(c for c in self.rows if c["Id"] == args[-1])
            role = row["Config"]["Labels"].get(rollout.LABEL + ".role", rollout.service_name(row))
            if role in rollout.BACKGROUND and self.failure != "background_exit":
                row["State"]["Running"] = False
        if args[0] == "start":
            next(c for c in self.rows if c["Id"] == args[-1])["State"]["Running"] = True
        if rollout.BACKGROUND_HEARTBEAT_PROBE in args and self.failure == "background_heartbeat":
            raise rollout.RolloutError("missing candidate heartbeat")
        if rollout.SCHEMA_PROGRAM in args:
            if self.schema_before is not None:
                return json.dumps(
                    self.schema_after if any(SHA in value for value in args) else self.schema_before
                )
            return json.dumps(
                {
                    "gkb": "new"
                    if self.failure == "schema" and any(SHA in value for value in args)
                    else "old"
                }
            )
        if rollout.GKB_BASELINE_PROGRAM in args:
            return json.dumps({"version": self.gkb_version})
        if args[:2] == ("volume", "inspect"):
            return json.dumps([{"Labels": {"com.docker.compose.project": rollout.PROJECT}}])
        if args[0] == "exec" and "python" in args and self.failure == "readiness":
            raise rollout.RolloutError("unready")
        if "nginx" in args and "reload" in args and self.failure == "switch" and not self.failures:
            self.failures += 1
            raise rollout.RolloutError("reload failed")
        if "top" in args and self.failure == "draining":
            return "nginx: worker process is shutting down"
        return ""


@pytest.fixture
def base():
    model = config()
    model["services"]["services-api"]["environment"]["GEONEMO_GKB_WRITER_SET_ID"] = "production"
    model["services"]["web-ingress"].update(
        {
            "user": "1000:1000",
            "volumes": [
                {"type": "bind", "source": "/tls/nginx.conf", "target": "/run/nginx.conf.template"}
            ],
        }
    )
    return model


PROTECTED_MAIN = {
    "CI_PROJECT_ID": "1",
    "CI_COMMIT_BRANCH": "main",
    "CI_DEFAULT_BRANCH": "main",
    "CI_COMMIT_REF_PROTECTED": "true",
    "GEONEMO_DEPLOYMENT_LOCKED": "1",
}
AGENT_PREFIXES = "GEONEMO_AGENT_ALLOWED_IMAGE_PREFIXES"


@pytest.mark.parametrize(
    "prefixes",
    [
        [],
        ["registry.test/agents"],
        ["registry.test/legacy-agents", "registry.test/agents"],
        ["registry.test/legacy-agents", "registry.test/extra"],
    ],
)
def test_a_rollout_cannot_change_the_agent_image_prefixes(base, monkeypatch, prefixes):
    """No rollout admits a prefix change, not even on protected main under the lock."""
    for key, value in PROTECTED_MAIN.items():
        monkeypatch.setenv(key, value)
    roles = [role for role in rollout.ROLES if role != "console"]
    for role in roles:
        base["services"][role]["environment"][AGENT_PREFIXES] = json.dumps(
            ["registry.test/legacy-agents"]
        )
    docker = Docker(base)
    for role in roles:
        base["services"][role]["environment"][AGENT_PREFIXES] = json.dumps(prefixes)
    with pytest.raises(rollout.RolloutError, match=AGENT_PREFIXES):
        rollout.rollout(base, SHA, docker, sleep=lambda _: None)
    assert all(command[:2] == ("volume", "inspect") for command in docker.commands)


@pytest.mark.parametrize(
    "registry,filename",
    [
        ("registry.test/legacy", "releases.json"),
        ("registry.example.test/geonemo/release", "geonemo-629224-releases.json"),
    ],
)
def test_reconciler_installation_uses_the_same_registry_ledger(base, registry, filename):
    class Installer:
        def __init__(self):
            self.models = []

        def run(self, *args):
            if args[:2] == ("volume", "inspect"):
                labels = {"geonemo.owner": rollout.PROJECT}
                if args[-1] == rollout.ROUTES_VOLUME:
                    labels = {"com.docker.compose.project": rollout.PROJECT}
                return json.dumps([{"Labels": labels}])
            if args[0] == "info":
                return "/var/lib/docker"
            return ""

        def compose(self, model, *_args):
            self.models.append(model)

    base["services"]["services-api"]["image"] = f"{registry}/services:{SHA}"
    docker = Installer()
    rollout.install_reconciler(base, docker)
    settings = docker.models[0]["services"]["services-live-reconciler"]
    assert settings["environment"]["GEONEMO_IMAGE_HISTORY_FILE"] == f"/history/{filename}"
    mount = {"type": "volume", "source": "image_history", "target": "/history"}
    assert mount in settings["volumes"]


def test_live_rollout_preserves_legacy_agents_and_stable_infrastructure(base, tmp_path):
    docker = Docker(base)
    tokens = tmp_path / "tokens.json"
    receipt = rollout.rollout(base, SHA, docker, sleep=lambda _: None, check_tokens=tokens)
    assert receipt["status"] == "serving"
    assert receipt["retained_legacy_controllers"] == ["agent-controller"]
    assert receipt["stateful_replacements"] == 0
    assert all(c[0] not in {"stop", "rm", "kill"} for c in docker.commands)
    assert json.loads(tokens.read_text())["api"]["token"] == "api-check-secret"
    assert tokens.stat().st_mode & 0o077 == 0
    assert "api-check-secret" not in json.dumps(receipt)
    for command in docker.commands:
        if command[0] == "compose" and "up" in command:
            assert not {"postgres", "phoenix", "nemo-platform"} & set(command)
    assert receipt["names"]["services-api"] in docker.files["nginx.conf"]
    router = next(
        m["services"][rollout.ROUTER] for m in docker.models if rollout.ROUTER in m["services"]
    )
    assert router["user"] == base["services"]["web-ingress"]["user"]
    assert router["read_only"] and router["cap_drop"] == ["ALL"]
    assert router["tmpfs"] == ["/tmp:rw,noexec,nosuid,size=32m"]


def test_modern_handoff_signals_old_controller_without_killing_streams(base):
    docker = Docker(base, modern=True)
    receipt = rollout.rollout(base, SHA, docker, sleep=lambda _: None)
    old = f"live-agent-controller-{OLD[:16]}"
    assert ("kill", "--signal", "USR1", old) in docker.commands
    assert receipt["retained_legacy_controllers"] == []
    assert not any(c[0] == "stop" or "KILL" in c for c in docker.commands)
    assert next(c for c in docker.rows if c["Id"] == old)["State"]["Running"]


def test_first_modern_canonical_controller_cannot_restart_after_handoff(base):
    docker = Docker(base)
    controller = next(c for c in docker.rows if c["Id"] == "agent-controller")
    controller["Config"]["Labels"][rollout.LABEL + ".handoff"] = "1"
    receipt = rollout.rollout(base, SHA, docker, sleep=lambda _: None)
    disable_restart = ("update", "--restart=no", "agent-controller")
    handoff = ("kill", "--signal", "USR1", "agent-controller")
    assert docker.commands.index(disable_restart) < docker.commands.index(handoff)
    assert receipt["retained_legacy_controllers"] == []
    assert controller["State"]["Running"]


@pytest.mark.parametrize("failure", ["migration", "readiness"])
def test_preparation_failure_keeps_serving_routes_and_execution(base, failure):
    docker = Docker(base, failure=failure)
    with pytest.raises(rollout.RolloutError):
        rollout.rollout(base, SHA, docker, sleep=lambda _: None)
    assert not any("reload" in command for command in docker.commands)
    assert not any(command[0] in {"kill", "stop", "rm"} for command in docker.commands)
    state = json.loads(docker.files["active.json"])
    assert state == {} or (
        state["phase"] == "accepted" and state["names"]["services-api"] == "services-api"
    )


def test_route_switch_failure_restores_previous_configuration(base):
    docker = Docker(base, failure="switch")
    with pytest.raises(rollout.RolloutError, match="reload failed"):
        rollout.rollout(base, SHA, docker, sleep=lambda _: None)
    assert "http://services-api:8000" in docker.files["nginx.conf"]
    assert not any(command[0] == "kill" for command in docker.commands)


@pytest.mark.parametrize("role", ["services-api", "services-mcp", "agent-controller"])
def test_scope_or_credential_change_rejected_before_staging(base, role):
    docker = Docker(base)
    base["services"][role]["environment"].update(
        GEONEMO_AGENT_OPERATION_WAIT_SECONDS="3600",
        GEONEMO_MCP_DELEGATION_KEY="private-credential-marker",
    )
    with pytest.raises(rollout.RolloutError, match="configuration changed") as caught:
        rollout.rollout(base, SHA, docker)
    assert "GEONEMO_MCP_DELEGATION_KEY" in str(caught.value)
    assert "private-credential-marker" not in str(caught.value)
    assert "GEONEMO_AGENT_OPERATION_WAIT_SECONDS" not in str(caught.value)
    assert all(command[:2] == ("volume", "inspect") for command in docker.commands)


@needs("reference/orchestration/agent-service")
def test_first_operation_wait_is_the_agent_service_default():
    from geonemo.core.config import Settings

    assert Settings.model_fields["agent_operation_wait_seconds"].default == 3600
    assert rollout.INITIAL_APPLICATION_ENV["GEONEMO_AGENT_OPERATION_WAIT_SECONDS"] == "3600"


@pytest.mark.parametrize("modern", [False, True])
def test_first_operation_wait_default_allows_application_rollout(base, modern):
    docker = Docker(base, modern=modern)
    for role in rollout.ROLES:
        base["services"][role]["environment"]["GEONEMO_AGENT_OPERATION_WAIT_SECONDS"] = "3600"
    receipt = rollout.rollout(base, SHA, docker, sleep=lambda _: None)
    assert receipt["status"] == "serving"
    assert receipt["stateful_replacements"] == 0
    for role in rollout.ROLES:
        settings = next(
            model["services"][receipt["names"][role]]
            for model in docker.models
            if receipt["names"][role] in model["services"]
        )
        assert settings["environment"]["GEONEMO_AGENT_OPERATION_WAIT_SECONDS"] == "3600"


@pytest.mark.parametrize("modern", [False, True])
@pytest.mark.parametrize(
    ("role", "previous", "proposed"),
    [
        ("services-api", None, "7200"),
        ("services-api", "", "3600"),
        ("services-api", "3600", "7200"),
        ("agent-controller", "7200", "3600"),
        ("nemo-platform", None, "3600"),
    ],
)
def test_operation_wait_override_or_infrastructure_change_requires_cutover(
    base, modern, role, previous, proposed
):
    if previous is not None:
        base["services"][role]["environment"]["GEONEMO_AGENT_OPERATION_WAIT_SECONDS"] = previous
    docker = Docker(base, modern=modern)
    base["services"][role]["environment"]["GEONEMO_AGENT_OPERATION_WAIT_SECONDS"] = proposed
    with pytest.raises(rollout.RolloutError, match="configuration changed") as caught:
        rollout.rollout(base, SHA, docker)
    assert "GEONEMO_AGENT_OPERATION_WAIT_SECONDS" in str(caught.value)
    assert proposed not in str(caught.value)
    assert all(command[:2] == ("volume", "inspect") for command in docker.commands)


@pytest.mark.parametrize("modern", [False, True])
@pytest.mark.parametrize("value", ["3600", "7200"])
def test_unchanged_operation_wait_value_allows_application_rollout(base, modern, value):
    for role in rollout.ROLES:
        base["services"][role]["environment"]["GEONEMO_AGENT_OPERATION_WAIT_SECONDS"] = value
    docker = Docker(base, modern=modern)
    receipt = rollout.rollout(base, SHA, docker, sleep=lambda _: None)
    assert receipt["status"] == "serving"


@pytest.mark.parametrize("modern", [False, True])
def test_first_packaged_embedding_profile_setting_allows_application_rollout(base, modern):
    docker = Docker(base, modern=modern)
    for role in rollout.ROLES:
        base["services"][role]["environment"]["GEONEMO_EMBEDDING_MODELS_FILE"] = (
            "/app/configs/embedding-models.yaml"
        )
    receipt = rollout.rollout(base, SHA, docker, sleep=lambda _: None)
    assert receipt["status"] == "serving"
    for role in rollout.ROLES:
        settings = next(
            model["services"][receipt["names"][role]]
            for model in docker.models
            if receipt["names"][role] in model["services"]
        )
        assert settings["environment"]["GEONEMO_EMBEDDING_MODELS_FILE"] == (
            "/app/configs/embedding-models.yaml"
        )


@pytest.mark.parametrize(
    ("role", "previous", "proposed"),
    [
        ("services-api", None, "/operator/embedding-models.yaml"),
        ("services-api", "", "/app/configs/embedding-models.yaml"),
        ("services-api", "/operator/embedding-models.yaml", "/app/configs/embedding-models.yaml"),
        ("services-api", "/app/configs/embedding-models.yaml", "/operator/embedding-models.yaml"),
        ("postgres", None, "/app/configs/embedding-models.yaml"),
    ],
)
def test_embedding_profile_override_or_infrastructure_change_requires_cutover(
    base, role, previous, proposed
):
    if previous is not None:
        base["services"][role]["environment"]["GEONEMO_EMBEDDING_MODELS_FILE"] = previous
    docker = Docker(base)
    base["services"][role]["environment"]["GEONEMO_EMBEDDING_MODELS_FILE"] = proposed
    with pytest.raises(rollout.RolloutError, match="configuration changed"):
        rollout.rollout(base, SHA, docker)
    assert all(command[:2] == ("volume", "inspect") for command in docker.commands)


def test_removed_canonical_mount_rejected_before_staging(base):
    docker = Docker(base)
    next(c for c in docker.rows if c["Id"] == "agent-controller")["Mounts"] = [
        {"Destination": "/var/lib/geonemo/gkb", "Source": "/canonical", "RW": True}
    ]
    with pytest.raises(rollout.RolloutError, match="storage changed"):
        rollout.rollout(base, SHA, docker)
    assert all(command[:2] == ("volume", "inspect") for command in docker.commands)


def test_failed_acceptance_restores_routes_without_restarting_agents(base):
    docker = Docker(base, modern=True)
    receipt = rollout.rollout(base, SHA, docker, sleep=lambda _: None)
    restored = rollout.rollback(receipt, "registry.test/services", docker)
    assert restored["status"] == "restored"
    assert f"live-services-api-{OLD[:16]}" in docker.files["nginx.conf"]
    assert not any(command[0] in {"stop", "rm"} for command in docker.commands)


def test_retirement_waits_for_existing_connections_and_active_workers(base):
    docker = Docker(base, modern=True)
    receipt = rollout.rollout(base, SHA, docker, sleep=lambda _: None)
    docker.failure = "draining"
    before = len(docker.commands)
    assert rollout.retire(receipt, docker)["retirement"] == "pending_connections"
    assert all(c[0] == "top" for c in docker.commands[before:])
    docker.failure = None
    before = len(docker.commands)
    result = rollout.retire(receipt, docker)
    old = f"live-agent-controller-{OLD[:16]}"
    assert old in result["pending_retirement"]
    assert ("kill", "--signal", "USR1", old) in docker.commands[before:]
    assert not any("KILL" in c for c in docker.commands)


def test_changed_legacy_migration_program_rejected_before_mutation(base):
    docker = Docker(base, failure="schema")
    with pytest.raises(rollout.RolloutError, match="migration programs changed"):
        rollout.rollout(base, SHA, docker)
    assert all(
        command[:2] == ("volume", "inspect") or (command[0] == "run" and "--network" in command)
        for command in docker.commands
    )


# Where the server split (phase 5) put each fingerprinted schema program.
MOVED_SCHEMA_FILES = {
    "gkb/catalog.py": "knowledge/gkb/catalog.py",
    "spatial_catalog/postgres.py": "knowledge/spatial_catalog/postgres.py",
    "telemetry/store.py": "reference/application/monitoring/store.py",
    "telemetry/agent_monitoring.py": "reference/application/monitoring/agent_monitoring.py",
    "tools/vessel_detection/schema.py": "packs/maritime/vessel_detection/schema.py",
    "events/store.py": "reference/orchestration/agent-service/events/store.py",
}


# The fingerprinted schema programs of the parts that production deploys.
needs_schema_parts = needs(
    "reference/application/monitoring", "packs/maritime", "reference/orchestration/agent-service"
)


@needs_schema_parts
def test_schema_program_executes_against_installed_source(capsys):
    exec(rollout.SCHEMA_PROGRAM, {})
    inventory = json.loads(capsys.readouterr().out)
    assert len(inventory) == 6
    assert all(len(value) == 64 for value in inventory.values())
    assert inventory["gkb/catalog.py"] == rollout.GKB_SHARED_RETRIEVAL_TRANSITION[1]
    # The server split changed only the spatial program's import path (phase 5).
    assert inventory["spatial_catalog/postgres.py"] == rollout.SPATIAL_SERVER_SPLIT[1]
    assert rollout.SPATIAL_SERVER_SPLIT[0] == rollout.SPATIAL_SHARED_RETRIEVAL_TRANSITION[1]


def reviewed_transition(base):
    docker = Docker(base)
    docker.schema_before = {path: "d" * 64 for path in rollout.SCHEMA_PATHS}
    docker.schema_after = dict(docker.schema_before)
    docker.schema_before["gkb/catalog.py"], docker.schema_after["gkb/catalog.py"] = (
        rollout.GKB_V2_APPLICATION_TRANSITION
    )
    return docker


@pytest.mark.parametrize("modern", [False, True])
def test_reviewed_gkb_transition_serves_v2_without_offline_migration(base, modern):
    docker = reviewed_transition(base)
    if modern:
        old_model, names = rollout.generation_config(base, OLD)
        docker.rows.extend(container(n, s) for n, s in old_model["services"].items())
        docker.files["active.json"] = json.dumps({"main_sha": OLD, "names": names})
    receipt = rollout.rollout(base, SHA, docker, sleep=lambda _: None)
    assert receipt["status"] == "serving"
    schema_check = next(c for c in docker.commands if rollout.GKB_BASELINE_PROGRAM in c)
    assert schema_check[1] == (f"live-services-api-{OLD[:16]}" if modern else "services-api")
    migrations = [c for c in docker.commands if "migrate" in c]
    assert len(migrations) == 1 and migrations[0][-1] == "--online"
    assert docker.commands.index(schema_check) < docker.commands.index(migrations[0])
    assert not any(c[0] in {"stop", "rm"} for c in docker.commands)


@pytest.mark.parametrize("version", [0, 1, 3, 4])
def test_reviewed_transition_rejects_incompatible_installed_schema_before_mutation(base, version):
    docker = reviewed_transition(base)
    docker.gkb_version = version
    with pytest.raises(rollout.RolloutError, match="installed schema version 2"):
        rollout.rollout(base, SHA, docker)
    assert not any(c[0] in {"compose", "kill", "stop", "rm"} for c in docker.commands)
    assert all(c[:2] != ("volume", "create") for c in docker.commands)


@pytest.mark.parametrize("mutation", ["old", "candidate", "other", "missing", "extra", "reverse"])
def test_reviewed_transition_does_not_allow_unreviewed_schema_changes(base, mutation):
    docker = reviewed_transition(base)
    if mutation == "old":
        docker.schema_before["gkb/catalog.py"] = "e" * 64
    elif mutation == "candidate":
        docker.schema_after["gkb/catalog.py"] = "e" * 64
    elif mutation == "other":
        docker.schema_after["events/store.py"] = "e" * 64
    elif mutation == "missing":
        del docker.schema_before["events/store.py"]
        del docker.schema_after["events/store.py"]
    elif mutation == "extra":
        docker.schema_before["unknown.py"] = docker.schema_after["unknown.py"] = "e" * 64
    else:
        docker.schema_before, docker.schema_after = docker.schema_after, docker.schema_before
    with pytest.raises(rollout.RolloutError, match="migration programs changed"):
        rollout.rollout(base, SHA, docker)
    assert not any(c[0] == "compose" or rollout.GKB_BASELINE_PROGRAM in c for c in docker.commands)


@needs_schema_parts
def test_browse_migration_helper_is_in_fingerprint(monkeypatch, tmp_path, capsys):
    from types import SimpleNamespace

    exec(rollout.SCHEMA_PROGRAM, {})
    original = json.loads(capsys.readouterr().out)
    for relative in rollout.SCHEMA_PATHS:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        source = (ROOT / MOVED_SCHEMA_FILES[relative]).read_text()
        if relative == "gkb/catalog.py":
            source = source.replace('"gkb-browse-migration"', '"unreviewed-browse-migration"')
        path.write_text(source)
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda _: SimpleNamespace(submodule_search_locations=[tmp_path]),
    )
    exec(rollout.SCHEMA_PROGRAM, {})
    modified = json.loads(capsys.readouterr().out)
    assert modified["gkb/catalog.py"] != original["gkb/catalog.py"]
    assert all(modified[p] == original[p] for p in rollout.SCHEMA_PATHS - {"gkb/catalog.py"})


def test_gkb_baseline_probe_reads_runtime_database_without_migration(monkeypatch, capsys):
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from geonemo.core import config
    from geonemo.knowledge.gkb import catalog as catalog_module

    settings = SimpleNamespace(resolve_gkb_database_url=lambda: "postgresql://private-runtime")
    monkeypatch.setattr(config, "get_settings", lambda: settings)
    factory = MagicMock()
    monkeypatch.setattr(catalog_module, "PostgresArtifactCatalog", factory)
    connection = factory.return_value._connect.return_value.__enter__.return_value
    connection.execute.return_value.fetchone.return_value = (2,)

    exec(rollout.GKB_BASELINE_PROGRAM, {})

    assert json.loads(capsys.readouterr().out) == {"version": 2}
    factory.assert_called_once_with("postgresql://private-runtime")
    factory.return_value._connect.assert_called_once_with(connect_timeout=3)
    statements = [call.args[0] for call in connection.execute.call_args_list]
    assert statements[0] == "SET TRANSACTION READ ONLY"
    assert statements[1] == "SET LOCAL statement_timeout = '3s'"
    assert statements[2].startswith("SELECT COALESCE(max(version)")
    factory.return_value.ensure_schema.assert_not_called()


def test_candidates_keep_running_platform_worker_policy(base, tmp_path):
    old = "registry.test/worker@sha256:" + "d" * 64
    base["services"]["nemo-platform"]["environment"]["GEONEMO_VESSEL_S2_WORKER_IMAGE"] = old
    base["services"]["services-api"]["environment"]["GEONEMO_VESSEL_S2_WORKER_IMAGE"] = old
    docker = Docker(base)
    base["services"]["services-api"]["environment"]["GEONEMO_VESSEL_S2_WORKER_IMAGE"] = "new"
    config = tmp_path / "execution.json"
    receipt = rollout.rollout(base, SHA, docker, sleep=lambda _: None, execution_config=config)
    candidate = json.loads(config.read_text())["services"][receipt["names"]["services-api"]]
    assert candidate["environment"]["GEONEMO_VESSEL_S2_WORKER_IMAGE"] == old


def test_retry_does_not_recreate_serving_generation_or_restore_retired_routes(base):
    docker = Docker(base)
    first = rollout.rollout(base, SHA, docker, sleep=lambda _: None)
    before = len(docker.commands)
    retry = rollout.rollout(base, SHA, docker, sleep=lambda _: None)
    assert retry["retry"] is True
    assert retry["previous_names"] == first["names"]
    assert not any(
        command[0] in {"kill", "rm", "stop"} or "up" in command or "reload" in command
        for command in docker.commands[before:]
    )


def test_new_agent_bindings_and_health_checks_use_stable_router(base):
    for role in ("services-api", "agent-controller", "health-monitor"):
        base["services"][role]["environment"].update(
            {
                "GEONEMO_SERVICES_API_ENDPOINT": "http://services-api:8000",
                "GEONEMO_MCP_ENDPOINT": "http://services-mcp:8200",
            }
        )
    model, names = rollout.generation_config(base, SHA)
    assert all(service["init"] for service in model["services"].values())
    for role in ("services-api", "agent-controller", "health-monitor"):
        env = model["services"][names[role]]["environment"]
        assert env["GEONEMO_SERVICES_API_ENDPOINT"] == "http://services-live:8000"
        assert env["GEONEMO_MCP_ENDPOINT"] == "http://services-live:8200"


def test_candidate_mcp_rebinds_only_endpoint_in_approved_scope(base, tmp_path, monkeypatch):
    import os
    import sys

    scope = {
        "services_endpoint": "http://services-api:8000",
        "project_id": "approved",
        "allowed_tools": ["gkb_get_artifact"],
        "allowed_collections": ["approved"],
    }
    source = tmp_path / "scope.json"
    source.write_text(json.dumps(scope))
    base["services"]["services-mcp"]["environment"]["GEONEMO_MCP_SCOPE_FILE"] = str(source)
    model, names = rollout.generation_config(base, SHA)
    candidate = model["services"][names["services-mcp"]]
    for key, value in candidate["environment"].items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(sys, "argv", ["-c", "geonemo-services-mcp"])
    commands = []
    monkeypatch.setattr(os, "execvp", lambda *args: commands.append(args))
    exec(candidate["entrypoint"][2], {})
    bound = Path(os.environ["GEONEMO_MCP_SCOPE_FILE"])
    try:
        assert json.loads(bound.read_text()) == {
            **scope,
            "services_endpoint": f"http://live-services-api-{SHA[:16]}:8000",
        }
        assert bound.stat().st_mode & 0o077 == 0
        assert json.loads(source.read_text()) == scope
        assert commands == [("geonemo-services-mcp", ["geonemo-services-mcp"])]
    finally:
        bound.unlink()


@pytest.mark.parametrize(
    "reservation", [[], ["invalid"], ["GPU-00000000-0000-0000-0000-000000000001"]]
)
def test_stopped_platform_recovery_requires_existing_unchanged_reservation(reservation):
    base = config()
    base["services"]["services-api"]["environment"]["GEONEMO_GKB_WRITER_SET_ID"] = "test"
    key = "GEONEMO_NEMO_GPU_RESERVED_UUIDS"
    base["services"]["nemo-platform"]["environment"][key] = json.dumps(reservation)
    docker = Docker(base)
    platform = next(r for r in docker.rows if r["Id"] == "nemo-platform")
    platform["State"]["Running"] = False
    with pytest.raises(rollout.RolloutError, match="existing serving nemo-platform"):
        rollout.validate_serving_config(base, docker.rows)
    if reservation and reservation[0].startswith("GPU-"):
        rollout.validate_serving_config(base, docker.rows, clay_platform_recovery=True)
        base["services"]["nemo-platform"]["environment"]["UNRELATED_KEY"] = "changed"
        with pytest.raises(rollout.RolloutError, match="configuration changed"):
            rollout.validate_serving_config(base, docker.rows, clay_platform_recovery=True)
        del base["services"]["nemo-platform"]["environment"]["UNRELATED_KEY"]
        platform["Config"]["Env"] = [key + "=[]"]
    with pytest.raises(rollout.RolloutError, match="existing serving nemo-platform"):
        rollout.validate_serving_config(base, docker.rows, clay_platform_recovery=True)


@pytest.mark.parametrize("modern", [False, True])
def test_empty_gpu_operator_default_is_safe_but_launch_permissions_stay_guarded(base, modern):
    docker = Docker(base, modern=modern)
    for role in rollout.ROLES:
        base["services"][role]["environment"].update(
            GEONEMO_GPU_OPERATOR_USER_IDS="[]",
            GEONEMO_GPU_POOL_UUIDS="",
            GEONEMO_CLAY_GPU_UUID="",
        )
    base["services"]["nemo-platform"]["environment"]["GEONEMO_GPU_POOL_UUIDS"] = ""
    assert rollout.rollout(base, SHA, docker, sleep=lambda _: None)["status"] == "serving"


@pytest.mark.parametrize(
    "key,value",
    [
        ("GEONEMO_GPU_OPERATOR_USER_IDS", '["new-operator"]'),
        ("GEONEMO_GPU_POOL_UUIDS", '["GPU-new"]'),
        ("GEONEMO_CLAY_GPU_UUID", "GPU-new"),
    ],
)
def test_gpu_pool_or_operator_grants_require_separate_cutover(base, key, value):
    docker = Docker(base)
    base["services"]["services-api"]["environment"][key] = value
    with pytest.raises(rollout.RolloutError, match="configuration changed"):
        rollout.rollout(base, SHA, docker, sleep=lambda _: None)


def test_reviewed_gpu_activation_allows_only_initial_grants_and_preserves_other_guards(base):
    from production_gpu_controls import POOL, WORKER, launch_settings

    docker = Docker(base)
    for role in rollout.ROLES:
        base["services"][role]["environment"].update(launch_settings())
    platform = base["services"]["nemo-platform"]["environment"]
    platform[POOL] = launch_settings()[POOL]
    platform[WORKER] = "registry.test/worker@sha256:" + "f" * 64
    rollout.validate_serving_config(base, docker.rows, gpu_activation=True)
    with pytest.raises(rollout.RolloutError, match="configuration changed"):
        rollout.validate_serving_config(base, docker.rows)
    base["services"]["services-api"]["environment"]["UNRELATED"] = "changed"
    with pytest.raises(rollout.RolloutError, match="configuration changed"):
        rollout.validate_serving_config(base, docker.rows, gpu_activation=True)


@pytest.fixture
def retrieval_activation(monkeypatch):
    values = {
        "GEONEMO_RETRIEVAL_ACTIVATION_APPROVED": "1",
        "CI_PROJECT_ID": "629224",
        "CI_COMMIT_BRANCH": "main",
        "CI_DEFAULT_BRANCH": "main",
        "CI_COMMIT_REF_PROTECTED": "true",
        "GEONEMO_DEPLOYMENT_LOCKED": "1",
    }
    for key, value in values.items():
        monkeypatch.setenv(key, value)


def test_removed_application_settings_require_separate_infrastructure_cutover(
    base, retrieval_activation, monkeypatch
):
    for role in rollout.ROLES:
        base["services"][role]["environment"]["GEONEMO_PRIVATE_OPERATOR_CONFIG"] = (
            "/private/operator.json"
        )
    docker = Docker(base)
    for role in rollout.ROLES:
        del base["services"][role]["environment"]["GEONEMO_PRIVATE_OPERATOR_CONFIG"]
    with pytest.raises(rollout.RolloutError, match="configuration changed"):
        rollout.validate_serving_config(base, docker.rows)
    monkeypatch.setenv("GEONEMO_SHARED_RETRIEVAL_CUTOVER_APPROVED", "1")
    with pytest.raises(rollout.RolloutError, match="configuration changed"):
        rollout.validate_serving_config(base, docker.rows)
    for role in rollout.ROLES:
        base["services"][role]["environment"]["GEONEMO_PRIVATE_OPERATOR_CONFIG"] = (
            "/private/operator.json"
        )
    base["services"]["services-api"]["environment"]["PRIVATE_CREDENTIAL"] = "changed"
    with pytest.raises(rollout.RolloutError, match="configuration changed"):
        rollout.validate_serving_config(base, docker.rows)


def test_omitted_packaged_application_defaults_keep_their_effective_meaning(base):
    docker = Docker(base)
    for row in docker.rows:
        role = rollout.service_name(row)
        if role in rollout.ROLES:
            row["Config"]["Env"].extend(
                f"{key}={value}" for key, value in rollout.IMAGE_APPLICATION_DEFAULTS.items()
            )
    rollout.validate_serving_config(base, docker.rows)


def test_image_application_defaults_match_the_built_runtime_and_do_not_hide_changes():
    dockerfile = (ROOT / "deploy/images/server.Dockerfile").read_text()
    for key, value in rollout.IMAGE_APPLICATION_DEFAULTS.items():
        assert f"{key}={value}" in dockerfile
        assert rollout.environment_comparison({key: value}, {})[key] == value
        assert rollout.environment_comparison({key: ""}, {})[key] != ""


def test_every_application_setting_the_image_sets_is_a_known_default():
    # A GEONEMO_ setting in the image but not in Compose is in every running
    # container's environment; unlisted, the next deploy reads it as a change.
    dockerfile = (ROOT / "deploy/images/server.Dockerfile").read_text()
    instructions = re.split(r"\n(?=[A-Z]+\s)", dockerfile.replace("\\\n", " "))
    env = " ".join(line for line in instructions if line.startswith("ENV "))
    image_settings = set(re.findall(r"\b(GEONEMO_[A-Z0-9_]+)=", env))
    assert "GEONEMO_PARTS_FILE" in image_settings
    assert image_settings - set(rollout.IMAGE_APPLICATION_DEFAULTS) - rollout.VARIABLE_ENV == set()


@pytest.mark.parametrize("invalid", [None, "host-network", "storage", "credential", "missing"])
def test_initial_configured_worker_is_narrowly_admitted(
    base, retrieval_activation, monkeypatch, invalid
):
    docker = Docker(base)
    monkeypatch.setenv("GEONEMO_SHARED_RETRIEVAL_CUTOVER_APPROVED", "1")
    api = base["services"]["services-api"]
    api["environment"].update(
        {
            "GEONEMO_RETRIEVAL_CONFIG_FILE": "/var/lib/geonemo/state/retrieval/production.json",
            "GEONEMO_RETRIEVAL_WORKER_REQUIRED": "1",
        }
    )
    worker = copy.deepcopy(api)
    worker["command"] = ["geonemo-services", "retrieval", "worker"]
    base["services"]["retrieval-worker"] = worker
    if invalid == "host-network":
        worker["network_mode"] = "host"
    elif invalid == "storage":
        worker["volumes"] = [{"source": "/unreviewed", "target": "/private", "type": "bind"}]
    elif invalid == "credential":
        worker["environment"]["PRIVATE_CREDENTIAL"] = "unreviewed"
    elif invalid == "missing":
        del base["services"]["retrieval-worker"]
    if invalid:
        with pytest.raises(rollout.RolloutError):
            rollout.validate_serving_config(base, docker.rows)
    else:
        rollout.validate_serving_config(base, docker.rows)
        _, names = rollout.generation_config(base, SHA)
        assert "retrieval-worker" in names


def test_retirement_does_not_replace_existing_backing_stores(base):
    docker = Docker(base)
    receipt = {"names": {}, "previous_names": {}, "legacy_bindings": 0}
    rollout.retire(receipt, docker)
    assert not any(
        value in {"postgres", "phoenix", "nemo-platform"}
        for command in docker.commands
        for value in command
    )


def test_initial_retrieval_activation_preserves_other_rollout_guards(base, retrieval_activation):
    docker = Docker(base)
    key = "GEONEMO_RETRIEVAL_CONFIG_FILE"
    path = "/var/lib/geonemo/state/retrieval/production.json"
    base["services"]["services-api"]["environment"][key] = path
    rollout.validate_serving_config(base, docker.rows)
    # An already active setting needs no activation exception on later releases.
    active = Docker(base)
    rollout.validate_serving_config(base, active.rows)
    base["services"]["services-api"]["environment"]["UNRELATED"] = "changed"
    with pytest.raises(rollout.RolloutError, match="configuration changed"):
        rollout.validate_serving_config(base, docker.rows)
    del base["services"]["services-api"]["environment"]["UNRELATED"]
    base["services"]["services-api"]["volumes"] = [
        {"type": "bind", "source": "/new-storage", "target": "/new-storage"}
    ]
    with pytest.raises(rollout.RolloutError, match="storage changed"):
        rollout.validate_serving_config(base, docker.rows)


@pytest.mark.parametrize(
    "key,value",
    [
        ("GEONEMO_RETRIEVAL_ACTIVATION_APPROVED", "0"),
        ("CI_PROJECT_ID", "other"),
        ("CI_COMMIT_BRANCH", "feature"),
        ("CI_DEFAULT_BRANCH", "other"),
        ("CI_COMMIT_REF_PROTECTED", "false"),
        ("GEONEMO_DEPLOYMENT_LOCKED", "0"),
    ],
)
def test_retrieval_activation_requires_protected_locked_approval(
    base, retrieval_activation, monkeypatch, key, value
):
    docker = Docker(base)
    monkeypatch.setenv(key, value)
    base["services"]["services-api"]["environment"]["GEONEMO_RETRIEVAL_CONFIG_FILE"] = (
        "/var/lib/geonemo/state/retrieval/production.json"
    )
    with pytest.raises(rollout.RolloutError, match="configuration changed"):
        rollout.validate_serving_config(base, docker.rows)


@pytest.mark.parametrize(
    "before,after",
    [
        ("", "/storage/unreviewed.json"),
        ("/old.json", "/var/lib/geonemo/state/retrieval/production.json"),
        ("/var/lib/geonemo/state/retrieval/production.json", ""),
    ],
)
def test_retrieval_activation_rejects_other_paths_rotation_and_removal(
    base, retrieval_activation, before, after
):
    key = "GEONEMO_RETRIEVAL_CONFIG_FILE"
    base["services"]["services-api"]["environment"][key] = before
    docker = Docker(base)
    base["services"]["services-api"]["environment"][key] = after
    with pytest.raises(rollout.RolloutError, match="configuration changed"):
        rollout.validate_serving_config(base, docker.rows)


def test_rollout_imports_from_only_the_container_script_inventory(tmp_path):
    """The runtime must contain transitive helper imports, not just the entry point."""
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    for line in (ROOT / "deploy/images/server.Dockerfile").read_text().splitlines():
        if not line.startswith("COPY "):
            continue
        parts = [part for part in shlex.split(line) if not part.startswith("--")]
        # Every script the image copies into /app/scripts, from its folder in the repository.
        if not parts[-1].startswith("./scripts"):
            continue
        for source in parts[1:-1]:
            # An optional part that is not here has no scripts to copy (design section 2.7).
            if source.endswith(".py") and (ROOT / source).exists():
                shutil.copyfile(ROOT / source, scripts / Path(source).name)
            elif source.endswith(".py"):
                assert source.startswith(("packs/", "reference/")), source
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            "import sys; sys.path.insert(0, sys.argv[1]); import live_services_rollout",
            str(scripts),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("role", ["agent-controller", "agent-monitor", "health-monitor"])
def test_observer_config_cleanup_preserves_serving_configuration(base, retrieval_activation, role):
    """Existing observers can shed their unused file without disabling API retrieval."""
    from retrieval_production import CONFIG_PATH

    key = "GEONEMO_RETRIEVAL_CONFIG_FILE"
    for selected in (role, "services-api"):
        base["services"][selected]["environment"][key] = CONFIG_PATH
    docker = Docker(base)
    del base["services"][role]["environment"][key]
    rollout.validate_serving_config(base, docker.rows)
    base["services"][role]["environment"]["UNRELATED"] = "changed"
    with pytest.raises(rollout.RolloutError, match="configuration changed"):
        rollout.validate_serving_config(base, docker.rows)


@pytest.mark.parametrize("role", ["services-api", "services-mcp", "console", "nemo-platform"])
def test_observer_cleanup_cannot_remove_configuration_from_other_roles(
    base, retrieval_activation, role
):
    """The cleanup exception cannot disable a serving or unrelated component."""
    from retrieval_production import CONFIG_PATH

    key = "GEONEMO_RETRIEVAL_CONFIG_FILE"
    base["services"][role]["environment"][key] = CONFIG_PATH
    docker = Docker(base)
    del base["services"][role]["environment"][key]
    with pytest.raises(rollout.RolloutError, match="configuration changed"):
        rollout.validate_serving_config(base, docker.rows)


@pytest.mark.parametrize(
    "key,value",
    [
        ("CI_PROJECT_ID", "other"),
        ("CI_COMMIT_BRANCH", "feature"),
        ("CI_DEFAULT_BRANCH", "other"),
        ("CI_COMMIT_REF_PROTECTED", "false"),
        ("GEONEMO_DEPLOYMENT_LOCKED", "0"),
    ],
)
def test_observer_cleanup_requires_protected_project_main_and_lease(
    base, retrieval_activation, monkeypatch, key, value
):
    """A review pipeline or unleased operator cannot use the production cleanup."""
    from retrieval_production import CONFIG_PATH

    setting = "GEONEMO_RETRIEVAL_CONFIG_FILE"
    base["services"]["health-monitor"]["environment"][setting] = CONFIG_PATH
    docker = Docker(base)
    del base["services"]["health-monitor"]["environment"][setting]
    monkeypatch.setenv(key, value)
    with pytest.raises(rollout.RolloutError, match="configuration changed"):
        rollout.validate_serving_config(base, docker.rows)


@pytest.mark.parametrize(
    "before,after",
    [
        ("/unreviewed/file.json", ""),
        ("/var/lib/geonemo/state/retrieval/production.json", "/other/file.json"),
    ],
)
def test_observer_cleanup_rejects_unreviewed_paths_and_replacement(
    base, retrieval_activation, before, after
):
    """Only the exact known path may be removed; replacement remains a cutover."""
    key = "GEONEMO_RETRIEVAL_CONFIG_FILE"
    base["services"]["health-monitor"]["environment"][key] = before
    docker = Docker(base)
    base["services"]["health-monitor"]["environment"][key] = after
    with pytest.raises(rollout.RolloutError, match="configuration changed"):
        rollout.validate_serving_config(base, docker.rows)


@pytest.mark.parametrize("role", ["health-monitor", "agent-monitor"])
@pytest.mark.parametrize("state", ["restarting", "previous_restart", "not_running"])
def test_old_ready_heartbeat_cannot_hide_candidate_observer_restart(base, role, state):
    """An API reporting ready cannot route traffic to a generation with broken observers."""
    docker = Docker(base, modern=True)
    original = docker.compose

    def compose(model, *args):
        result = original(model, *args)
        for row in docker.rows:
            if (
                row["Config"]["Labels"].get(rollout.LABEL) == SHA
                and row["Config"]["Labels"].get(rollout.LABEL + ".role") == role
            ):
                row["RestartCount"] = 0 if state == "not_running" else 1
                row["State"]["Restarting"] = state == "restarting"
                row["State"]["Running"] = state == "previous_restart"
        return result

    docker.compose = compose
    message = (
        "candidate readiness failed" if state == "not_running" else f"candidate {role} restarted"
    )
    with pytest.raises(rollout.RolloutError, match=message):
        rollout.rollout(base, SHA, docker, sleep=lambda _: None)
    assert not any("nginx" in command and "reload" in command for command in docker.commands)
    assert json.loads(docker.files["active.json"])["main_sha"] == OLD


@pytest.mark.parametrize("version", [2, 3])
@pytest.mark.parametrize("spatial", [False, True])
def test_shared_retrieval_schema_transition_preserves_installed_data(base, version, spatial):
    docker = reviewed_transition(base)
    docker.schema_before["gkb/catalog.py"], docker.schema_after["gkb/catalog.py"] = (
        rollout.GKB_SHARED_RETRIEVAL_TRANSITION
    )
    docker.gkb_version = version
    if spatial:
        (
            docker.schema_before["spatial_catalog/postgres.py"],
            docker.schema_after["spatial_catalog/postgres.py"],
        ) = rollout.SPATIAL_SHARED_RETRIEVAL_TRANSITION
    rollout.verify_schema_programs(base, docker.rows, docker)
    assert not any(c[0] in {"stop", "rm", "compose"} for c in docker.commands)
    assert not any("migrate" in c for c in docker.commands)


@pytest.mark.parametrize("reverse", [False, True])
def test_shared_retrieval_schema_transition_rejects_unreviewed_spatial_change(base, reverse):
    docker = reviewed_transition(base)
    docker.schema_before["gkb/catalog.py"], docker.schema_after["gkb/catalog.py"] = (
        rollout.GKB_SHARED_RETRIEVAL_TRANSITION
    )
    pair = rollout.SPATIAL_SHARED_RETRIEVAL_TRANSITION
    (
        docker.schema_before["spatial_catalog/postgres.py"],
        docker.schema_after["spatial_catalog/postgres.py"],
    ) = pair[::-1] if reverse else (pair[0], "f" * 64)
    with pytest.raises(rollout.RolloutError, match="migration programs changed"):
        rollout.verify_schema_programs(base, docker.rows, docker)
    assert not any(c[0] in {"stop", "rm", "compose", "exec"} for c in docker.commands)


@pytest.mark.parametrize("version", [0, 1, 4])
def test_shared_retrieval_schema_transition_rejects_unknown_version(base, version):
    docker = reviewed_transition(base)
    docker.schema_before["gkb/catalog.py"], docker.schema_after["gkb/catalog.py"] = (
        rollout.GKB_SHARED_RETRIEVAL_TRANSITION
    )
    docker.gkb_version = version
    with pytest.raises(rollout.RolloutError, match="installed GKB schema 2 or 3"):
        rollout.verify_schema_programs(base, docker.rows, docker)


@pytest.mark.parametrize("reverse", [False, True])
def test_server_split_moves_the_spatial_program_without_a_schema_change(base, reverse):
    # Phase 5 changed only the import path inside the spatial program; no DDL changed, so
    # neither direction needs the GKB baseline or a migration.
    docker = reviewed_transition(base)
    docker.schema_after = dict(docker.schema_before)
    pair = rollout.SPATIAL_SERVER_SPLIT[::-1] if reverse else rollout.SPATIAL_SERVER_SPLIT
    (
        docker.schema_before["spatial_catalog/postgres.py"],
        docker.schema_after["spatial_catalog/postgres.py"],
    ) = pair
    rollout.verify_schema_programs(base, docker.rows, docker)
    assert not any(c[0] in {"stop", "rm", "compose", "exec"} for c in docker.commands)


@pytest.mark.parametrize("version", [2, 3])
def test_server_split_combines_with_the_shared_retrieval_transition(base, version):
    docker = reviewed_transition(base)
    docker.schema_before["gkb/catalog.py"], docker.schema_after["gkb/catalog.py"] = (
        rollout.GKB_SHARED_RETRIEVAL_TRANSITION
    )
    docker.schema_before["spatial_catalog/postgres.py"] = (
        rollout.SPATIAL_SHARED_RETRIEVAL_TRANSITION[0]
    )
    docker.schema_after["spatial_catalog/postgres.py"] = rollout.SPATIAL_SERVER_SPLIT[1]
    docker.gkb_version = version
    rollout.verify_schema_programs(base, docker.rows, docker)
    assert any(rollout.GKB_BASELINE_PROGRAM in c for c in docker.commands)


def test_server_split_does_not_admit_other_spatial_changes(base):
    docker = reviewed_transition(base)
    docker.schema_after = dict(docker.schema_before)
    docker.schema_before["spatial_catalog/postgres.py"] = "e" * 64
    docker.schema_after["spatial_catalog/postgres.py"] = rollout.SPATIAL_SERVER_SPLIT[1]
    with pytest.raises(rollout.RolloutError, match="migration programs changed"):
        rollout.verify_schema_programs(base, docker.rows, docker)


def with_background(base):
    for role in rollout.BACKGROUND[:-1]:
        base["services"][role] = {
            "image": base["services"]["services-api"]["image"],
            "environment": {"GEONEMO_GKB_WRITER_SET_ID": "production"},
            "networks": {"backend": None},
        }
    return base


def test_background_writer_handoff_waits_for_old_exit_and_fresh_instances(base):
    docker = Docker(with_background(base))
    receipt = rollout.rollout(base, SHA, docker, sleep=lambda _: None)
    created = next(i for i, c in enumerate(docker.commands) if c[:2] == ("compose", "create"))
    expected = {receipt["names"][role] for role in rollout.BACKGROUND[:-1]}
    assert docker.commands[created][:3] == ("compose", "create", "--no-build")
    assert set(docker.commands[created][3:]) == expected
    prepared = next(model for model in docker.models if expected <= model["services"].keys())
    assert all("depends_on" not in service for service in prepared["services"].values())
    assert not {"postgres", "nemo-platform"} & prepared["services"].keys()
    first_stop = next(
        i for i, c in enumerate(docker.commands) if c[:3] == ("kill", "--signal", "INT")
    )
    started = next(
        i
        for i, c in enumerate(docker.commands)
        if c[:2] == ("compose", "up") and receipt["names"]["gkb-worker"] in c
    )
    assert created < first_stop < started
    for owner in receipt["background_owners"]:
        assert not docker.inspect(owner["id"])["State"]["Running"]
        assert docker.inspect(receipt["names"][owner["role"]])["State"]["Running"]
    probe = next(c for c in docker.commands if rollout.BACKGROUND_HEARTBEAT_PROBE in c)
    assert receipt["names"]["services-api"] in probe
    assert "process_instance" in rollout.BACKGROUND_HEARTBEAT_PROBE
    assert "payload['since']" in rollout.BACKGROUND_HEARTBEAT_PROBE
    assert not any(c[0] in {"rm", "stop"} for c in docker.commands)


@pytest.mark.parametrize("failure", ["background_exit", "background_heartbeat", "switch"])
def test_background_failed_transition_restores_only_old_owners(base, failure):
    docker = Docker(with_background(base), failure=failure)
    with pytest.raises(rollout.RolloutError):
        rollout.rollout(base, SHA, docker, sleep=lambda _: None)
    for role in rollout.BACKGROUND[:-1]:
        assert docker.inspect(role)["State"]["Running"]
        candidate = [
            r for r in docker.rows if r["Config"]["Labels"].get(rollout.LABEL + ".role") == role
        ]
        assert all(not r["State"]["Running"] for r in candidate)
    if failure == "background_exit":
        assert not any(
            c[:2] == ("compose", "up") and "live-gkb-worker-" + SHA[:16] in c
            for c in docker.commands
        )
    assert not any(c[0] == "rm" for c in docker.commands)


def test_background_explicit_rollback_stops_new_before_old_restart(base):
    docker = Docker(with_background(base))
    receipt = rollout.rollout(base, SHA, docker, sleep=lambda _: None)
    docker.commands.clear()
    restored = rollout.rollback(receipt, base["services"]["services-api"]["image"], docker)
    stop_positions = [
        i for i, c in enumerate(docker.commands) if c[:3] == ("kill", "--signal", "INT")
    ]
    start_positions = [i for i, c in enumerate(docker.commands) if c[0] == "start"]
    assert max(stop_positions) < min(start_positions)
    assert all(docker.inspect(role)["State"]["Running"] for role in rollout.BACKGROUND[:-1])
    assert all(restored["names"][r] == r for r in rollout.BACKGROUND[:-1])


@pytest.mark.parametrize("instance", ["old-container", "candidate-container"])
def test_background_readiness_requires_candidate_heartbeat_not_prior_owner(monkeypatch, instance):
    import io
    import urllib.request
    from urllib.parse import parse_qs, urlsplit

    payload = {
        "token": "private-fixture",
        "since": "2026-10-30T00:00:00+00:00",
        "processes": [{"service": "gkb-projection-worker", "instance": "candidate-container"}],
    }
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(payload)))

    def response(request, **kwargs):
        query = parse_qs(urlsplit(request.full_url).query)
        assert query["from"] == [payload["since"]]
        assert query["service_id"] == ["gkb-projection-worker"]
        return io.StringIO(
            json.dumps(
                {"items": [{"outcome": "ready", "attributes": {"process_instance": instance}}]}
            )
        )

    monkeypatch.setattr(urllib.request, "urlopen", response)
    if instance == "old-container":
        with pytest.raises(SystemExit):
            exec(rollout.BACKGROUND_HEARTBEAT_PROBE, {})
    else:
        exec(rollout.BACKGROUND_HEARTBEAT_PROBE, {})


def test_background_writer_set_mismatch_rejected_before_handoff(base):
    docker = Docker(with_background(base))
    base["services"]["gkb-worker"]["environment"]["GEONEMO_GKB_WRITER_SET_ID"] = "other"
    with pytest.raises(rollout.RolloutError):
        rollout.rollout(base, SHA, docker, sleep=lambda _: None)
    assert not any(c[0] in {"kill", "update", "compose"} for c in docker.commands)


ASSETS = "/var/lib/geonemo/collection-assets"
LAYER_ENV = {
    "GEONEMO_COLLECTION_LAYERS_ENABLED": "0",
    "GEONEMO_COLLECTION_ASSETS_ROOT": ASSETS,
}


def collection_layer_release(base):
    """Model the !15 release over a host that predates collection layers."""
    api = base["services"]["services-api"]
    api["environment"]["GEONEMO_RETRIEVAL_CONFIG_FILE"] = (
        "/var/lib/geonemo/state/retrieval/production.json"
    )
    base["services"]["retrieval-worker"] = copy.deepcopy(api)
    base["services"]["retrieval-worker"]["command"] = ["geonemo-services", "retrieval", "worker"]
    docker = Docker(base)
    base["volumes"]["collection_assets"] = {"name": "geonemo-services-collection-assets"}
    for role, read_only in (("services-api", False), ("retrieval-worker", True)):
        base["services"][role]["environment"].update(LAYER_ENV)
        mount = {"type": "volume", "source": "collection_assets", "target": ASSETS}
        if read_only:
            mount["read_only"] = True
        base["services"][role]["volumes"] = [mount]
    return docker


def test_first_collection_layer_release_is_admitted_disabled_with_its_owned_volume(base):
    docker = collection_layer_release(base)
    assert "retrieval-worker" in rollout.generation_roles(base)
    rollout.validate_serving_config(base, docker.rows)
    # Once introduced, the volume is ordinary existing storage.
    for row in docker.rows:
        if row["Id"] in {"services-api", "retrieval-worker"}:
            row["Config"]["Env"] += [f"{k}={v}" for k, v in LAYER_ENV.items()]
            row["Mounts"] = [
                {
                    "Type": "volume",
                    "Name": "geonemo-services-collection-assets",
                    "Destination": ASSETS,
                    "RW": row["Id"] == "services-api",
                }
            ]
    rollout.validate_serving_config(base, docker.rows)


@pytest.mark.parametrize(
    "variant",
    [
        "enabled",
        "assets-root",
        "volume-name",
        "external",
        "bind",
        "writable-worker",
        "other-role",
        "removed-later",
        "readonly-later",
    ],
)
def test_collection_layer_introduction_admits_no_other_change(base, variant):
    docker = collection_layer_release(base)
    api = base["services"]["services-api"]
    worker = base["services"]["retrieval-worker"]
    match = "storage changed"
    if variant == "enabled":
        api["environment"]["GEONEMO_COLLECTION_LAYERS_ENABLED"] = "1"
        match = "configuration changed"
    elif variant == "assets-root":
        api["environment"]["GEONEMO_COLLECTION_ASSETS_ROOT"] = "/operator/assets"
        match = "configuration changed"
    elif variant == "volume-name":
        base["volumes"]["collection_assets"]["name"] = "geonemo-services-production-state"
    elif variant == "external":
        base["volumes"]["collection_assets"]["external"] = True
    elif variant == "bind":
        api["volumes"] = [{"type": "bind", "source": "/srv/assets", "target": ASSETS}]
    elif variant == "writable-worker":
        del worker["volumes"][0]["read_only"]
    elif variant == "other-role":
        base["services"]["services-mcp"]["volumes"] = list(api["volumes"])
    else:
        # A container that already serves the volume cannot drop or downgrade it.
        row = next(r for r in docker.rows if r["Id"] == "services-api")
        row["Config"]["Env"] += [f"{k}={v}" for k, v in LAYER_ENV.items()]
        row["Mounts"] = [
            {
                "Type": "volume",
                "Name": "geonemo-services-collection-assets",
                "Destination": ASSETS,
                "RW": True,
            }
        ]
        if variant == "removed-later":
            api["volumes"] = []
        else:
            api["volumes"][0]["read_only"] = True
    with pytest.raises(rollout.RolloutError, match=match):
        rollout.validate_serving_config(base, docker.rows)


@pytest.fixture
def protected_main(monkeypatch):
    for key, value in {
        "CI_PROJECT_ID": "629224",
        "CI_COMMIT_BRANCH": "main",
        "CI_DEFAULT_BRANCH": "main",
        "CI_COMMIT_REF_PROTECTED": "true",
        "GEONEMO_DEPLOYMENT_LOCKED": "1",
    }.items():
        monkeypatch.setenv(key, value)


def enabled_layer_release(base, previous="0", proposed="1"):
    for role in ("services-api", "services-mcp"):
        base["services"][role]["environment"]["GEONEMO_COLLECTION_LAYERS_ENABLED"] = previous
    docker = Docker(base)
    for role in ("services-api", "services-mcp"):
        base["services"][role]["environment"]["GEONEMO_COLLECTION_LAYERS_ENABLED"] = proposed
    return docker


def test_collection_layers_enable_once_with_protected_approval(base, protected_main, monkeypatch):
    docker = enabled_layer_release(base)
    with pytest.raises(rollout.RolloutError, match="configuration changed"):
        rollout.validate_serving_config(base, docker.rows)
    monkeypatch.setenv("GEONEMO_COLLECTION_LAYERS_ACTIVATION_APPROVED", "1")
    rollout.validate_serving_config(base, docker.rows)


@pytest.mark.parametrize(
    "variant", ["disable", "unprotected", "unlocked", "other-project", "other-value", "other-key"]
)
def test_collection_layer_approval_admits_no_other_change(
    base, protected_main, monkeypatch, variant
):
    monkeypatch.setenv("GEONEMO_COLLECTION_LAYERS_ACTIVATION_APPROVED", "1")
    if variant == "disable":
        docker = enabled_layer_release(base, previous="1", proposed="0")
    elif variant == "other-value":
        docker = enabled_layer_release(base, proposed="true")
    else:
        docker = enabled_layer_release(base)
    if variant == "unprotected":
        monkeypatch.setenv("CI_COMMIT_REF_PROTECTED", "false")
    elif variant == "unlocked":
        monkeypatch.delenv("GEONEMO_DEPLOYMENT_LOCKED")
    elif variant == "other-project":
        monkeypatch.setenv("CI_PROJECT_ID", "1")
    elif variant == "other-key":
        base["services"]["services-api"]["environment"]["GEONEMO_CATALOG_COLLECTION"] = "other"
    with pytest.raises(rollout.RolloutError, match="configuration changed"):
        rollout.validate_serving_config(base, docker.rows)


@pytest.mark.parametrize("modern", [False, True])
def test_approved_layer_activation_migrates_before_any_new_generation(
    base, protected_main, monkeypatch, modern
):
    monkeypatch.setenv("GEONEMO_COLLECTION_LAYERS_ACTIVATION_APPROVED", "1")
    for role in rollout.ROLES:
        base["services"][role]["environment"]["GEONEMO_COLLECTION_LAYERS_ENABLED"] = "0"
    docker = Docker(base, modern=modern)
    for role in rollout.ROLES:
        base["services"][role]["environment"]["GEONEMO_COLLECTION_LAYERS_ENABLED"] = "1"
    receipt = rollout.rollout(base, SHA, docker, sleep=lambda _: None)
    assert receipt["status"] == "serving"
    layer = docker.commands.index(next(c for c in docker.commands if "migrate-layers" in c))
    online = docker.commands.index(next(c for c in docker.commands if "--online" in c))
    first_new = next(
        i for i, c in enumerate(docker.commands) if c[0] == "compose" and c[1] in {"create", "up"}
    )
    assert online < layer < first_new


def test_failed_layer_migration_keeps_serving_routes(base, protected_main, monkeypatch):
    monkeypatch.setenv("GEONEMO_COLLECTION_LAYERS_ACTIVATION_APPROVED", "1")
    for role in rollout.ROLES:
        base["services"][role]["environment"]["GEONEMO_COLLECTION_LAYERS_ENABLED"] = "0"
    docker = Docker(base, failure="layer_migration")
    for role in rollout.ROLES:
        base["services"][role]["environment"]["GEONEMO_COLLECTION_LAYERS_ENABLED"] = "1"
    with pytest.raises(rollout.RolloutError, match="layer migration"):
        rollout.rollout(base, SHA, docker, sleep=lambda _: None)
    assert not any("reload" in command for command in docker.commands)
    assert not any(command[0] in {"kill", "stop", "rm"} for command in docker.commands)


def test_disabled_layers_do_not_run_the_layer_migration(base):
    docker = Docker(base)
    rollout.rollout(base, SHA, docker, sleep=lambda _: None)
    assert not any("migrate-layers" in command for command in docker.commands)


def test_layer_migration_output_matches_the_cli_emitter(monkeypatch, capsys):
    from geonemo.core import cli

    cli._emit({"applied": ["collection-layers"], "mode": "administration"})
    emitted = capsys.readouterr().out
    assert len(emitted.strip().splitlines()) > 1
    assert json.loads(emitted)["applied"] == ["collection-layers"]


@pytest.mark.parametrize("proposed", ["registry.test/vessel-worker-s1@sha256:" + "e" * 64, ""])
def test_a_rollout_cannot_change_the_s1_worker_image(base, monkeypatch, proposed):
    """No rollout admits a new S1 worker reference, not even on protected main."""
    for key, value in PROTECTED_MAIN.items():
        monkeypatch.setenv(key, value)
    key = rollout.S1_WORKER_KEY
    roles = [role for role in rollout.ROLES if role != "console"]
    for role in [*roles, "nemo-platform"]:
        base["services"][role]["environment"][key] = (
            "registry.test/vessel-worker-s1@sha256:" + "d" * 64
        )
    docker = Docker(base)
    for role in [*roles, "nemo-platform"]:
        base["services"][role]["environment"][key] = proposed
    with pytest.raises(rollout.RolloutError, match=key):
        rollout.rollout(base, SHA, docker, sleep=lambda _: None)


SPLIT_ENDPOINTS = json.dumps(
    {"agent-service": "http://agent-service-api:8000", "monitoring": "http://monitoring-api:8000"}
)


def api_command(role):
    return ["geonemo-services", "api", "--role", role, "--host", "0.0.0.0", "--port", "8000"]


def api_split_release(base):
    """Model the phase 7 release over a host whose services-api serves every route."""
    api = base["services"]["services-api"]
    api["command"] = ["geonemo-services", "api", "--host", "0.0.0.0", "--port", "8000"]
    docker = Docker(base)
    for role in rollout.API_SPLIT_ROLES:
        service = copy.deepcopy(api)
        service["command"] = api_command(role.removesuffix("-api"))
        del service["ports"]
        base["services"][role] = service
    api["command"] = api_command("toolkit")
    api["environment"][rollout.API_SPLIT_ENV] = SPLIT_ENDPOINTS
    base["services"]["health-monitor"]["environment"][rollout.API_SPLIT_ENV] = SPLIT_ENDPOINTS
    return docker


@pytest.fixture
def approved_api_split(protected_main, monkeypatch):
    monkeypatch.setenv("GEONEMO_API_SPLIT_CUTOVER_APPROVED", "1")


@pytest.mark.parametrize(
    "key",
    [
        "GEONEMO_API_SPLIT_CUTOVER_APPROVED",
        "CI_PROJECT_ID",
        "CI_COMMIT_BRANCH",
        "CI_COMMIT_REF_PROTECTED",
        "GEONEMO_DEPLOYMENT_LOCKED",
    ],
)
def test_api_split_introduction_requires_every_authorization_check(
    base, approved_api_split, monkeypatch, key
):
    docker = api_split_release(base)
    rollout.validate_serving_config(base, docker.rows)
    monkeypatch.delenv(key)
    with pytest.raises(rollout.RolloutError, match="reviewed API split cutover"):
        rollout.validate_serving_config(base, docker.rows)


def test_approved_api_split_forwards_within_its_own_generation(
    base, approved_api_split, monkeypatch
):
    docker = api_split_release(base)
    receipt = rollout.rollout(base, SHA, docker, sleep=lambda _: None)
    assert receipt["status"] == "serving"
    names = receipt["names"]
    model = next(m for m in docker.models if names["services-api"] in m["services"])
    api = model["services"][names["services-api"]]
    assert api["command"] == api_command("toolkit")
    assert json.loads(api["environment"][rollout.API_SPLIT_ENV]) == {
        "agent-service": f"http://live-agent-service-api-{SHA[:16]}:8000",
        "monitoring": f"http://live-monitoring-api-{SHA[:16]}:8000",
    }
    monitor = next(m for m in docker.models if names["health-monitor"] in m["services"])
    assert (
        monitor["services"][names["health-monitor"]]["environment"][rollout.API_SPLIT_ENV]
        == api["environment"][rollout.API_SPLIT_ENV]
    )
    for role in rollout.API_SPLIT_ROLES:
        assert names[role] == f"live-{role}-{SHA[:16]}"
        assert "ports" not in model["services"][names[role]]
        assert any(
            command[:2] == ("exec", names[role]) and "/v1/health/live" in command[-1]
            for command in docker.commands
        )
    # Once introduced, the processes are ordinary roles: routine rollouts need no approval.
    monkeypatch.delenv("GEONEMO_API_SPLIT_CUTOVER_APPROVED")
    assert rollout.rollout(base, "c" * 40, docker, sleep=lambda _: None)["status"] == "serving"


@pytest.mark.parametrize(
    "variant",
    [
        "image",
        "command",
        "extra-env",
        "changed-env",
        "missing-env",
        "volume",
        "network",
        "user",
        "pids-limit",
        "memory",
        "deploy-resources",
    ],
)
def test_api_split_processes_must_mirror_services_api(base, approved_api_split, variant):
    docker = api_split_release(base)
    service = base["services"]["agent-service-api"]
    if variant == "image":
        service["image"] = "registry.test/other:" + SHA
    elif variant == "command":
        service["command"] = [*service["command"], "--reload"]
    elif variant == "extra-env":
        service["environment"]["GEONEMO_AUTH_ENABLED"] = "0"
    elif variant == "changed-env":
        service["environment"]["GEONEMO_GKB_WRITER_SET_ID"] = "other"
    elif variant == "missing-env":
        del service["environment"]["GEONEMO_GKB_WRITER_SET_ID"]
    elif variant == "volume":
        service["volumes"] = [{"type": "bind", "source": "/srv/other", "target": "/data"}]
    elif variant == "network":
        service["networks"] = {"backend": None, "host": None}
    elif variant == "pids-limit":
        service["pids_limit"] = 64
    elif variant == "memory":
        service["mem_limit"] = "512m"
    elif variant == "deploy-resources":
        service["deploy"] = {"resources": {"limits": {"cpus": "0.5"}}}
    else:
        service["user"] = "0:0"
    with pytest.raises(rollout.RolloutError, match="must mirror services-api"):
        rollout.validate_serving_config(base, docker.rows)


@pytest.mark.parametrize("change", ["role", "image"])
def test_introduced_api_processes_still_mirror_services_api(base, approved_api_split, change):
    docker = api_split_release(base)
    assert rollout.rollout(base, SHA, docker, sleep=lambda _: None)["status"] == "serving"
    # A later candidate cannot repurpose an existing process.
    service = base["services"]["monitoring-api"]
    if change == "role":
        service["command"] = api_command("agent-service")
    else:
        service["image"] = "registry.test/other:" + SHA
    with pytest.raises(rollout.RolloutError, match="monitoring-api must mirror services-api"):
        rollout.validate_serving_config(base, docker.rows)


@pytest.mark.parametrize(
    ("variant", "match"),
    [
        ("no-endpoints", "introduced together"),
        ("no-toolkit-role", "introduced together"),
        ("one-process", "introduced together"),
        ("processes-only", "require services-api in the toolkit role"),
        ("monitor-only", "require the separate API processes"),
    ],
)
def test_api_split_parts_are_introduced_together(base, approved_api_split, variant, match):
    docker = api_split_release(base)
    api = base["services"]["services-api"]
    if variant in {"no-endpoints", "processes-only"}:
        del api["environment"][rollout.API_SPLIT_ENV]
    if variant in {"no-toolkit-role", "processes-only"}:
        api["command"] = ["geonemo-services", "api", "--host", "0.0.0.0", "--port", "8000"]
    if variant == "one-process":
        del base["services"]["monitoring-api"]
    if variant == "monitor-only":
        del api["environment"][rollout.API_SPLIT_ENV]
        api["command"] = ["geonemo-services", "api", "--host", "0.0.0.0", "--port", "8000"]
        for role in rollout.API_SPLIT_ROLES:
            del base["services"][role]
    with pytest.raises(rollout.RolloutError, match=match):
        rollout.validate_serving_config(base, docker.rows)


def test_retirement_keeps_the_previous_generations_api_processes(base, approved_api_split):
    docker = api_split_release(base)
    rollout.rollout(base, SHA, docker, sleep=lambda _: None)
    receipt = rollout.rollout(base, "c" * 40, docker, sleep=lambda _: None)
    before = len(docker.commands)
    rollout.retire(receipt, docker)
    retired = {value for command in docker.commands[before:] for value in command}
    for role in ("services-api", *rollout.API_SPLIT_ROLES):
        assert f"live-{role}-{SHA[:16]}" not in retired


def short_volume(volume):
    """Compose's short syntax "source:/target[:mode]"; a source may be "${NAME:-default}"."""
    source, _, rest = volume.partition(":/")
    return {"source": source, "target": "/" + rest.split(":")[0]}


@pytest.mark.parametrize(
    ("environment", "overlays"),
    [
        # deploy-production.sh's files, with Clay enabled.
        pytest.param(
            "production",
            (
                "deploy/production/compose.yml",
                "deploy/media.yml",
                "packs/clay/compose/production.yml",
            ),
            marks=needs("packs/clay"),
        ),
        # The CI smoke and upgrade rehearsal's files.
        (
            "disposable",
            (
                "deploy/gateway-poc.yml",
                "deploy/embedding-fixture.yml",
                "deploy/disposable/compose.yml",
            ),
        ),
        # dev.sh's stack and the lifecycle project.
        ("development", ("deploy/development/compose.yml",)),
        ("development", ("deploy/development/lifecycle.yml",)),
    ],
)
# The separate API processes (rollout.API_SPLIT_ROLES) are the reference parts'.
@needs("reference/application", "reference/orchestration")
def test_the_compose_files_api_processes_pass_the_introduction_check(
    approved_api_split, environment, overlays
):
    """The Compose files' API processes mirror services-api as the cutover admits them."""
    services = compose_stack.stack(environment, overlays)["services"]
    model = {"name": rollout.PROJECT, "services": {}, "volumes": {}}
    for role in ("services-api", *rollout.API_SPLIT_ROLES):
        service = copy.deepcopy(services[role])
        service["networks"] = dict.fromkeys(service["networks"])
        service["volumes"] = [short_volume(volume) for volume in service["volumes"]]
        for key in ("build", "ports", "depends_on", "healthcheck", "logging", "restart"):
            service.pop(key, None)
        model["services"][role] = service
    rollout.validate_api_split(model, (*rollout.ROLES, *rollout.API_SPLIT_ROLES))
    for role in rollout.API_SPLIT_ROLES:
        rollout.validate_api_split_introduction(model, role)


# --- The access records' own login (#95, decision P217).

ACCESS_URL = "postgresql://geonemo_access_runtime:access-secret@postgres:5432/geonemo_agents"
AGENTS_URL = "postgresql://geonemo_agents_runtime:agents-secret@postgres:5432/geonemo_agents"


def access_login_release(base):
    """Model a phase 7 host moving its processes to the access records' own login."""
    for role in rollout.ROLES:
        base["services"][role]["environment"][rollout.AGENTS_URL_ENV] = AGENTS_URL
    base["services"]["postgres"]["environment"]["POSTGRES_USER"] = "geonemo_admin"
    docker = Docker(base)
    for role in rollout.ROLES:
        base["services"][role]["environment"][rollout.ACCESS_URL_ENV] = ACCESS_URL
    del base["services"]["services-api"]["environment"][rollout.AGENTS_URL_ENV]
    # The serving PostgreSQL keeps its settings; the rollout provisions the login itself.
    base["services"]["postgres"]["environment"].update(
        {
            rollout.ACCESS_LOGIN_USER_ENV: "geonemo_access_runtime",
            rollout.ACCESS_LOGIN_PASSWORD_ENV: "access-secret",
        }
    )
    return docker


@pytest.fixture
def approved_agent_service_split(protected_main, monkeypatch):
    monkeypatch.setenv("GEONEMO_AGENT_SERVICE_SPLIT_CUTOVER_APPROVED", "1")


@pytest.mark.parametrize(
    "key",
    [
        "GEONEMO_AGENT_SERVICE_SPLIT_CUTOVER_APPROVED",
        "CI_PROJECT_ID",
        "CI_COMMIT_REF_PROTECTED",
        "GEONEMO_DEPLOYMENT_LOCKED",
    ],
)
def test_the_access_login_move_needs_its_reviewed_cutover(
    base, approved_agent_service_split, monkeypatch, key
):
    docker = access_login_release(base)
    rollout.validate_serving_config(base, docker.rows)
    monkeypatch.delenv(key)
    with pytest.raises(rollout.RolloutError, match="use a separate infrastructure cutover"):
        rollout.validate_serving_config(base, docker.rows)


def test_the_access_login_move_admits_nothing_else(base, approved_agent_service_split):
    docker = access_login_release(base)
    # Only the API processes that do not load the agent service part lose the agents URL.
    del base["services"]["agent-controller"]["environment"][rollout.AGENTS_URL_ENV]
    with pytest.raises(rollout.RolloutError, match="agent-controller configuration changed"):
        rollout.validate_serving_config(base, docker.rows)


def test_the_access_login_move_is_one_way(base, approved_agent_service_split):
    docker = access_login_release(base)
    assert rollout.rollout(base, SHA, docker, sleep=lambda _: None)["status"] == "serving"
    moved = Docker(base)
    base["services"]["services-api"]["environment"][rollout.AGENTS_URL_ENV] = AGENTS_URL
    with pytest.raises(rollout.RolloutError, match="services-api configuration changed"):
        rollout.validate_serving_config(base, moved.rows)


def test_the_rollout_provisions_the_access_login_before_migrating(
    base, approved_agent_service_split
):
    docker = access_login_release(base)
    assert rollout.rollout(base, SHA, docker, sleep=lambda _: None)["status"] == "serving"
    # Compose calls, in order, with what each sent on standard input.
    composed = [command for command in docker.commands if command[0] == "compose"]
    provision = next(i for i, c in enumerate(composed) if c[1:3] == ("exec", "-T"))
    migrate = next(i for i, c in enumerate(composed) if "--online" in c)
    assert provision < migrate
    assert composed[provision][1:5] == ("exec", "-T", "postgres", "psql")
    # The password goes on standard input, never as an argument.
    assert not any("access-secret" in value for value in composed[provision])
    assert "\\set login_password 'access-secret'" in docker.inputs[provision]
    assert "CREATE ROLE %I LOGIN" in docker.inputs[provision]


def test_without_an_access_login_nothing_is_provisioned(base):
    docker = Docker(base)
    assert not rollout.provision_access_login(base, docker)
    assert docker.commands == []


@pytest.mark.parametrize(
    ("key", "value"),
    [
        (rollout.ACCESS_LOGIN_PASSWORD_ENV, "with space"),
        (rollout.ACCESS_LOGIN_PASSWORD_ENV, "quote'd"),
        (rollout.ACCESS_LOGIN_USER_ENV, "Robert'); DROP"),
    ],
)
def test_the_access_login_must_be_a_plain_identifier_and_password(base, key, value):
    base["services"]["postgres"]["environment"].update(
        {rollout.ACCESS_LOGIN_PASSWORD_ENV: "access-secret", key: value}
    )
    with pytest.raises(rollout.RolloutError, match="access records login"):
        rollout.provision_access_login(base, Docker(base))


def test_only_the_agent_service_api_keeps_the_agents_login(base, approved_api_split):
    base["services"]["services-api"]["environment"][rollout.AGENTS_URL_ENV] = AGENTS_URL
    docker = api_split_release(base)
    del base["services"]["services-api"]["environment"][rollout.AGENTS_URL_ENV]
    base["services"]["monitoring-api"]["environment"].pop(rollout.AGENTS_URL_ENV, None)
    for role in ("agent-service-api", "agent-controller"):
        base["services"][role]["environment"][rollout.AGENTS_URL_ENV] = AGENTS_URL
    rollout.validate_api_split_mirror(base, "agent-service-api")
    base["services"]["agent-service-api"]["environment"][rollout.AGENTS_URL_ENV] = "other"
    with pytest.raises(rollout.RolloutError, match="agent-service-api must mirror"):
        rollout.validate_api_split_mirror(base, "agent-service-api")
    base["services"]["monitoring-api"]["environment"][rollout.AGENTS_URL_ENV] = AGENTS_URL
    with pytest.raises(rollout.RolloutError, match="monitoring-api must mirror"):
        rollout.validate_api_split_mirror(base, "monitoring-api")
    assert docker.rows


@pytest.mark.parametrize("value", [None, "", "bad host", "-leading.example.test"])
def test_production_host_comes_only_from_a_valid_environment_value(monkeypatch, value):
    if value is None:
        monkeypatch.delenv(rollout.PRODUCTION_HOST_ENV)
    else:
        monkeypatch.setenv(rollout.PRODUCTION_HOST_ENV, value)
    with pytest.raises(rollout.RolloutError, match=rollout.PRODUCTION_HOST_ENV):
        rollout.production_host()
    monkeypatch.setenv(rollout.PRODUCTION_HOST_ENV, "production.example.test")
    assert rollout.production_host() == "production.example.test"

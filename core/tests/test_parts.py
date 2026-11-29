# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Optional parts plug into core through the part registry (design rule R4).

These tests use fake parts or none. Each part's tests check what that part registers
(for example packs/clay/tests/test_clay_part.py), and deploy/tests/
test_default_parts_composition.py checks the order in which the shipped parts compose.
"""

from importlib.util import find_spec

import pytest

from geonemo.core import parts
from geonemo.core.api.app import create_app

PART_PATH_PREFIXES = (
    "/v1/agent",
    "/v1/conversations",
    "/v1/deployments",
    "/v1/inference-",
    "/v1/run-traces",
    "/v1/runs",
    "/v1/telemetry",
    "/v1/vessel-detection",
)


def part_path(path):
    """Paths of the agent service, monitoring, and the maritime and Sentinel packs."""
    return (
        path.startswith(PART_PATH_PREFIXES)
        or "/ship-visualization" in path
        or path.endswith("/product-manifest")
        or "/l1b-ortho" in path
    )


def _installed(name):
    """Whether a part module can be imported (its package may be absent altogether)."""
    try:
        return find_spec(name) is not None
    except ModuleNotFoundError:
        return False


# Fake parts, so these tests run without packs/ and reference/ (design section 2.7): an
# agent orchestration that serves the agent service and monitoring, and a pack.
FAKE_PARTS = {
    "geonemo_fake_agents": (
        "def register(registry):\n"
        "    registry.add_workload_check(lambda *args, **kwargs: None)\n"
        "    registry.add_router(70, lambda: None, service='agent-service')\n"
    ),
    "geonemo_fake_pack": (
        "def register(registry):\n"
        "    registry.add_router(20, lambda: None)\n"
        "    registry.add_runtime_slots('fake_store', 'fake_controller')\n"
        "    registry.add_retrieval_model('clay', 'geonemo_fake_pack')\n"
    ),
    "geonemo_fake_text_pack": (
        "def register(registry):\n"
        "    registry.add_retrieval_model('nemotron', 'geonemo_fake_text_pack')\n"
    ),
}


@pytest.fixture
def fake_parts(monkeypatch, tmp_path):
    """The fake part modules, importable by name."""
    for name, source in FAKE_PARTS.items():
        (tmp_path / f"{name}.py").write_text(source)
    monkeypatch.syspath_prepend(str(tmp_path))
    return tmp_path


ABSENT = "  - name: absent\n    module: geonemo_absent_part\n"
PARTS_LIST = """
schema: geonemo.parts/v1
parts:
  - name: absent
    module: geonemo_absent_part
  - name: agent-service
    module: geonemo_fake_agents
    services: [agent-service, monitoring]
  - name: pack
    module: geonemo_fake_pack
providers:
  agent_orchestration: nemo
  gpu_job_backend: nemo-platform-jobs
  detector_runtime: none
  model_gateways: deploy/configs/inference-gateways.yaml
  embedding_profiles: deploy/configs/embedding-models.yaml
"""


@pytest.mark.skipif(
    not parts.SOURCE_PARTS_FILE.is_file(), reason="the server is installed, not a source checkout"
)
def test_a_source_checkout_loads_its_development_parts_list(monkeypatch):
    """Without a list in the environment, tests and local commands load the development
    list (decision P135)."""
    import yaml

    monkeypatch.delenv(parts.PARTS_ENV, raising=False)
    monkeypatch.delenv(parts.PARTS_FILE_ENV, raising=False)
    listed = yaml.safe_load(parts.SOURCE_PARTS_FILE.read_text(encoding="utf-8"))["parts"]
    registry = parts.load_parts()
    present = [part["module"] for part in listed if _installed(part["module"])]
    assert registry.names == present
    if len(present) == len(listed):
        # Together, the parts that ship mount routers and attach at every runtime stage.
        assert [order for order, _ in registry.routers]
        assert all(registry.runtime_hooks[stage] for stage in ("knowledge", "services", "tools"))


def test_a_missing_part_is_skipped_only_in_a_source_checkout(monkeypatch, fake_parts):
    listed = fake_parts / "parts.yaml"
    listed.write_text(PARTS_LIST)
    monkeypatch.delenv(parts.PARTS_ENV, raising=False)
    monkeypatch.delenv(parts.PARTS_FILE_ENV, raising=False)
    monkeypatch.setattr(parts, "SOURCE_PARTS_FILE", listed)
    assert parts.load_parts().names == ["geonemo_fake_agents", "geonemo_fake_pack"]
    # A deployment's list is strict: a listed part that is not installed is an error.
    monkeypatch.setenv(parts.PARTS_FILE_ENV, str(listed))
    with pytest.raises(ModuleNotFoundError):
        parts.load_parts()


def test_a_process_serving_one_api_loads_the_parts_its_list_gives_it(monkeypatch, fake_parts):
    listed = fake_parts / "parts.yaml"
    listed.write_text(PARTS_LIST.replace(ABSENT, ""))
    monkeypatch.delenv(parts.PARTS_ENV, raising=False)
    monkeypatch.setenv(parts.PARTS_FILE_ENV, str(listed))
    agent = "geonemo_fake_agents"
    assert agent in parts.load_parts().names
    assert agent in parts.load_parts(role="all").names
    assert agent in parts.load_parts(role="monitoring").names
    assert parts.load_parts(role="toolkit").names == ["geonemo_fake_pack"]
    # GEONEMO_PARTS overrides the list.
    monkeypatch.setenv(parts.PARTS_ENV, "geonemo_fake_pack")
    assert parts.load_parts(role="agent-service").names == ["geonemo_fake_pack"]


@pytest.mark.parametrize(
    "change, message",
    [
        (("gpu_job_backend: nemo-platform-jobs", "gpu_job_backend: slurm"), "gpu_job_backend"),
        (("detector_runtime: none", "detector_runtime: local"), "detector_runtime"),
        (("schema: geonemo.parts/v1", "schema: geonemo.parts/v2"), "schema"),
        (("    services: [agent-service, monitoring]", "    services: [console]"), "services"),
        (("    services: [agent-service, monitoring]", "    services: []"), "services"),
        (
            ("    services: [agent-service, monitoring]", "    services: [monitoring, monitoring]"),
            "services",
        ),
    ],
)
def test_core_refuses_bindings_and_entries_it_does_not_support(tmp_path, change, message):
    listed = tmp_path / "parts.yaml"
    listed.write_text(PARTS_LIST.replace(*change))
    with pytest.raises(ValueError, match=message):
        parts.read_parts_list(listed)


def test_an_explicitly_listed_part_must_exist(monkeypatch):
    monkeypatch.setenv(parts.PARTS_ENV, "geonemo.packs.absent.part")
    with pytest.raises(ModuleNotFoundError):
        parts.load_parts()


def test_a_broken_part_is_not_mistaken_for_a_missing_one(monkeypatch):
    def broken(name, *args, **kwargs):
        raise ModuleNotFoundError("No module named 'some_dependency'", name="some_dependency")

    monkeypatch.setattr(parts.importlib, "import_module", broken)
    monkeypatch.delenv(parts.PARTS_ENV, raising=False)
    with pytest.raises(ModuleNotFoundError):
        parts.load_parts()


def test_runtime_hooks_need_a_known_stage():
    with pytest.raises(ValueError, match="unknown runtime stage"):
        parts.PartRegistry().on_runtime("later", lambda runtime: None)


def test_the_toolkit_api_serves_without_any_optional_part(monkeypatch):
    monkeypatch.setenv(parts.PARTS_ENV, "")
    toolkit = create_app().openapi()["paths"]
    monkeypatch.delenv(parts.PARTS_ENV)
    complete = create_app().openapi()["paths"]

    assert "/v1/health/live" in toolkit and "/v1/gkb/artifacts" in toolkit
    assert not [path for path in toolkit if part_path(path)]
    assert set(toolkit) <= set(complete)
    assert all(part_path(path) for path in set(complete) - set(toolkit))
    # The toolkit's tiers register routers in every registry (decision P131).
    if len(parts.load_parts().routers) > len(parts.load_parts(()).routers):
        assert set(toolkit) < set(complete)


def test_a_backup_without_parts_checks_no_part_directories(monkeypatch):
    from geonemo.knowledge.gkb.backup import S3KnowledgeBackup

    monkeypatch.setenv(parts.PARTS_ENV, "")
    assert S3KnowledgeBackup(bucket="test", client=object())._part_operations() == ()


def test_api_calls_run_directly_without_an_execution_service():
    from types import SimpleNamespace

    from geonemo.core import durable_calls

    runtime = SimpleNamespace()
    assert durable_calls.freeze_publication(runtime, "artifact", "key") == ("artifact", None)
    assert durable_calls.record_call(runtime, None, "detection", "run") is None
    assert durable_calls.page_identity(runtime, "catalog-page", "task", {}) is None
    assert durable_calls.replay_page(runtime, None, lambda: {"items": []}) == {"items": []}


def test_parts_name_their_workload_routes_and_operation_states():
    registry = parts.PartRegistry()

    def routes(request, runtime, principal, body):
        return None

    def state(runtime, operation, project_id, collections):
        return "complete"

    registry.add_workload_routes(routes)
    registry.add_operation_states(("detection", "report"), state)
    assert registry.workload_routes == [routes]
    assert registry.operation_states == {"detection": state, "report": state}
    with pytest.raises(ValueError, match="duplicate operation kind: report"):
        registry.add_operation_states(("report",), state)


def test_the_toolkit_names_its_own_routes_and_no_operation_states(monkeypatch):
    # Knowledge names the tools for the toolkit's routes (decision P212); the operations
    # durable tasks wait on and the checks of what they publish are the packs'.
    monkeypatch.setenv(parts.PARTS_ENV, "")
    registry = parts.load_parts()
    assert [routes.__module__ for routes in registry.workload_routes] == ["geonemo.knowledge.part"]
    assert registry.operation_states == {} and registry.publication_checks == []


def test_parts_check_what_durable_tasks_publish():
    registry = parts.PartRegistry()

    def check(runtime, workload, artifact):
        return artifact

    registry.add_publication_check(check)
    assert registry.publication_checks == [check]


def test_workload_credentials_are_refused_without_a_part_that_checks_them():
    import asyncio
    from types import SimpleNamespace

    from fastapi import HTTPException

    from geonemo.core.api import authorization

    principal = SimpleNamespace(deployment_id="deployment", user_id=None)
    runtime = SimpleNamespace(
        settings=SimpleNamespace(auth_enabled=True),
        access=SimpleNamespace(api_resource="api", authenticate=lambda token, audience: principal),
        parts=parts.load_parts(()),
    )
    request = SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(runtime=runtime)),
        url=SimpleNamespace(path="/v1/catalog/collections"),
        method="GET",
        headers={"authorization": "Bearer token"},
        state=SimpleNamespace(),
    )
    with pytest.raises(HTTPException) as refused:
        asyncio.run(authorization._authorize_request(request))
    assert refused.value.status_code == 403


def test_runtime_validators_take_precedence_over_the_environment(monkeypatch):
    from geonemo.knowledge.gkb.extensions import ExtensionSchemaRegistry

    seen = []
    registry = ExtensionSchemaRegistry()
    registry.part_validators = ((frozenset({"x.test/v1"}), seen.append),)
    monkeypatch.setenv(parts.PARTS_ENV, "")
    registry.inspect({"x.test/v1": {}})
    assert seen == [{"x.test/v1": {}}]


def test_a_toolkit_only_migrate_creates_core_tables(monkeypatch, capsys):
    import json
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from geonemo.core import cli

    calls = []
    core_only = [m for m in cli._CLI.migrations if m.name in {"gkb", "catalog"}]
    core_only = [
        cli.Migration(
            m.name,
            m.order,
            ensure=MagicMock(side_effect=lambda settings, name=m.name: calls.append(name)),
            verify=MagicMock(),
        )
        for m in core_only
    ]
    core = SimpleNamespace(
        ensure_status_schema=lambda settings: calls.append("ensure status"),
        ensure_access_schema=lambda settings: calls.append("ensure access"),
        verify_status_schema=lambda settings: calls.append("verify status"),
        verify_access_schema=lambda settings: calls.append("verify access"),
        grant_access_login=lambda settings: calls.append("grant access login"),
        ensure_event_feed_index=lambda settings: calls.append("event index"),
    )
    monkeypatch.setattr(cli._CLI, "migrations", core_only)
    monkeypatch.setattr(cli, "get_settings", MagicMock())
    monkeypatch.setattr(cli, "_core_schema", lambda: core)

    cli.database_migrate(online=False)
    emitted = json.loads(capsys.readouterr().out)
    assert emitted["applied"] == ["gkb", "catalog"]
    assert emitted["core_tables"] == ["status", "access", "events"]
    # The event feed's index follows the catalog program, which creates the outbox.
    assert calls == ["ensure status", "ensure access", "gkb", "catalog", "event index"]
    cli.database_migrate(online=True)
    # The access records' own login gains its privileges online too (decision P217).
    assert calls[5:] == ["verify status", "verify access", "grant access login", "event index"]


def test_parts_that_create_core_tables_verify_them_online(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from geonemo.core import cli

    covering = [
        cli.Migration("telemetry", 30, ensure=MagicMock(), verify=MagicMock(), covers=("status",)),
        cli.Migration("agents", 40, ensure=MagicMock(), covers=("access",)),
    ]
    core = SimpleNamespace(
        verify_status_schema=MagicMock(side_effect=AssertionError("covered")),
        verify_access_schema=MagicMock(side_effect=AssertionError("covered")),
        grant_access_login=MagicMock(),
        ensure_event_feed_index=MagicMock(),
    )
    monkeypatch.setattr(cli._CLI, "migrations", covering)
    monkeypatch.setattr(cli, "get_settings", MagicMock())
    monkeypatch.setattr(cli, "_core_schema", lambda: core)
    cli.database_migrate(online=True)
    covering[0].verify.assert_called_once()


def test_embeddings_and_retrieval_work_without_the_clay_part(monkeypatch):
    from types import SimpleNamespace

    from geonemo.knowledge import embedding_service
    from geonemo.knowledge.embedding_retrieval import composition

    toolkit = parts.load_parts(())
    assert set(embedding_service._adapters(toolkit)) == {"openai-text"}
    with pytest.raises(ValueError, match="needs its pack"):
        composition._retrieval_model(SimpleNamespace(parts=toolkit), "clay")


def test_retrieval_has_no_safe_products_without_the_sentinel_part():
    from types import SimpleNamespace

    from geonemo.knowledge.embedding_retrieval.catalog import _product_resolver

    assert _product_resolver(SimpleNamespace(parts=parts.load_parts(()))) is None


def test_restore_resolves_the_parts_before_writing_the_target(monkeypatch, tmp_path):
    from geonemo.knowledge.gkb.backup import S3KnowledgeBackup

    monkeypatch.setenv(parts.PARTS_ENV, "geonemo.packs.absent.part")
    target = tmp_path / "restored"
    with pytest.raises(ModuleNotFoundError):
        S3KnowledgeBackup(bucket="test", client=object()).restore(target)
    assert not target.exists()


def test_registered_gateways_serve_without_the_agent_service_connections():
    from types import SimpleNamespace

    from fastapi import HTTPException

    from geonemo.knowledge.inference_gateways import Gateway, InferenceGateways

    gateway = Gateway(
        id="operator",
        name="Operator",
        base_url="https://gateway.example",
        protocol="openai-compatible",
    )
    gateways = InferenceGateways(SimpleNamespace(store=None), [gateway])
    assert gateways.gateway("operator") is gateway
    with pytest.raises(HTTPException) as refused:
        gateways.snapshot_connection(SimpleNamespace(user_id="alice"), "connection")
    assert refused.value.status_code == 409


def _status_runtime(registry):
    from types import SimpleNamespace

    settings = SimpleNamespace(
        gkb_enabled=True,
        media_gateway_enabled=True,
        public_console_endpoint="/console",
        public_mcp_endpoint="/mcp",
        agents_enabled=True,
        vessel_detection_enabled=True,
        vessel_detection_s1_enabled=True,
        services_api_endpoint="http://api",
        mcp_endpoint="http://mcp",
        agent_platform_endpoint="http://platform",
        vessel_platform_endpoint="http://platform",
        phoenix_endpoint="http://phoenix",
    )
    return SimpleNamespace(
        settings=settings,
        parts=registry,
        artifact_catalog=None,
        spatial_catalog=None,
        status_store=None,
        telemetry_store=None,
        vessel_detection_store=None,
    )


def test_status_and_discovery_list_only_the_toolkit_without_parts():
    from geonemo.core.api.discovery import _capabilities
    from geonemo.core.api.health import runtime_service_probes

    runtime = _status_runtime(parts.load_parts(()))
    names = {capability.name for capability in _capabilities(runtime)}
    assert names.isdisjoint(
        {"telemetry", "vessel_detection", "agent_service", "inference_connections"}
    )
    probes = {probe.service_id for probe in runtime_service_probes(runtime)}
    assert not any(
        probe.startswith(("nemo-", "agent-", "vessel-", "telemetry-r")) for probe in probes
    )


def test_a_part_listed_twice_registers_once(monkeypatch, tmp_path):
    (tmp_path / "geonemo_fixture_part.py").write_text(
        "def register(registry):\n"
        "    registry.add_router(10, lambda: None)\n"
        "    registry.add_route_scope(('/v1/fixture',), 'tools:execute')\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv(parts.PARTS_ENV, "geonemo_fixture_part,geonemo_fixture_part")
    registry = parts.load_parts()
    # The toolkit's tiers register in every registry (decision P131); the part adds one each.
    toolkit = parts.load_parts(())
    assert registry.names == ["geonemo_fixture_part"]
    assert len(registry.routers) == len(toolkit.routers) + 1
    assert len(registry.route_scopes) == len(toolkit.route_scopes) + 1


def test_toolkit_routes_need_the_toolkits_change_scopes():
    from types import SimpleNamespace

    from geonemo.core.api.authorization import _change_scope

    toolkit = SimpleNamespace(parts=parts.load_parts(()))
    assert _change_scope(toolkit, "/v1/catalog/ingest") == "tools:execute"
    assert _change_scope(toolkit, "/v1/gkb/artifacts") == "gkb:publish"
    assert _change_scope(toolkit, "/v1/status/gpus/g/reset") == "gpu:manage"
    assert _change_scope(toolkit, "/v1/ontology/versions/v/publish") == "ontology:publish"
    registry = parts.PartRegistry()
    registry.add_route_scope(("/v1/fixture",), "agents:control")
    assert _change_scope(SimpleNamespace(parts=registry), "/v1/fixture/x") == "agents:control"


def test_profiles_declare_only_the_toolkits_input_types_without_parts(monkeypatch):
    from geonemo.knowledge.embedding_models import TOOLKIT_INPUT_TYPES, EmbeddingProfile

    profile = {
        "id": "text",
        "name": "Text",
        "model_id": "text",
        "model_identity": "text",
        "model_revision": "1",
        "preprocessing_revision": "1",
        "dimension": 4,
        "input_types": sorted(TOOLKIT_INPUT_TYPES),
        "adapter": "openai-text",
    }
    monkeypatch.setenv(parts.PARTS_ENV, "")
    assert EmbeddingProfile.model_validate(profile).input_types == ["image", "text"]
    with pytest.raises(ValueError, match="unsupported embedding input types: radar-chips"):
        EmbeddingProfile.model_validate({**profile, "input_types": ["radar-chips"]})


def test_settings_compose_the_toolkit_and_the_loaded_parts(monkeypatch, tmp_path):
    from geonemo.core.config import CoreSettings, compose_settings
    from geonemo.knowledge.settings import KnowledgeSettings
    from geonemo.tools.settings import ToolsSettings

    config = tmp_path / "services.yaml"
    config.write_text(
        "vessel_reports: {max_candidates: 11}\nstatus: {stale_after_seconds: 99}\n"
        "gkb: {compaction_target_mib: 7}\n"
    )
    monkeypatch.setenv("GEONEMO_SERVICES_CONFIG", str(config))
    monkeypatch.setenv("GEONEMO_VESSEL_DETECTION_ENABLED", "true")
    monkeypatch.setenv("GEONEMO_GPU_POOL_UUIDS", '["GPU-1"]')

    # Knowledge and tools register their settings like parts do (decision P131).
    toolkit = compose_settings(parts.load_parts(()))
    assert toolkit.__bases__ == (CoreSettings, KnowledgeSettings, ToolsSettings)
    assert not any(name.startswith(("vessel_", "clay_")) for name in toolkit.model_fields)
    assert not any(name.startswith(("gkb_", "gpu_pool")) for name in CoreSettings.model_fields)
    settings = toolkit()
    assert settings.status_stale_after_seconds == 99
    assert settings.gkb_compaction_target_mib == 7
    assert settings.gpu_pool_uuids == '["GPU-1"]'


def test_a_parts_capabilities_and_probes_take_their_order():
    from geonemo.client.discovery import ServiceCapability
    from geonemo.core.api.discovery import _capabilities
    from geonemo.core.api.health import runtime_service_probes
    from geonemo.core.health import ProbeState, ServiceProbe

    registry = parts.PartRegistry()
    registry.add_capability(80, lambda runtime: ServiceCapability(name="fixture", available=True))
    registry.add_service_probes(
        120,
        lambda runtime: [
            ServiceProbe(
                service_id="fixture-worker",
                display_name="Fixture worker",
                required=False,
                probe=lambda: (ProbeState.READY, "ok"),
            )
        ],
    )
    runtime = _status_runtime(registry)
    names = [capability.name for capability in _capabilities(runtime)]
    assert names[names.index("retrieval") :] == ["retrieval", "fixture", "status", "mcp"]
    probes = [probe.service_id for probe in runtime_service_probes(runtime)]
    assert probes[probes.index("health-monitor") + 1] == "fixture-worker"


def test_the_status_probes_are_enabled_without_any_part():
    """Core owns status history and heartbeats (#92), so the toolkit alone has their probes."""
    from geonemo.core.api.health import runtime_service_probes

    probes = {
        probe.service_id: probe
        for probe in runtime_service_probes(_status_runtime(parts.load_parts(())))
    }
    for name in (
        "telemetry-postgres",
        "health-monitor",
        "gkb-projection-worker",
        "gkb-maintenance",
    ):
        assert probes[name].enabled and probes[name].required == (name != "gkb-maintenance")
    assert probes["geonemo-services-api"].enabled and probes["catalog-postgres"].enabled


def test_a_part_may_keep_its_own_record_of_heartbeats():
    registry = parts.PartRegistry()
    assert registry.heartbeat_events == []

    def record(runtime, service_id, observed_at):
        return True

    def latest(runtime, service_id):
        return None

    registry.add_heartbeat_events(record, latest)
    assert registry.heartbeat_events == [(record, latest)]
    # The toolkit registers none: its heartbeats are in core's status store.
    assert parts.load_parts(()).heartbeat_events == []


def test_knowledge_and_tools_register_like_parts():
    """Core composes the toolkit's tiers from registrations (decision P131)."""
    registry = parts.load_parts(())
    assert registry.names == []
    assert {order for order, _ in registry.routers} == {41, 42, 43, 44, 45, 60, 82}
    for stage in ("gkb", "access", "embeddings", "retrieval", "layers"):
        assert registry.runtime_hooks[stage], stage
    assert len(registry.settings) == 2 and len(registry.middleware) == 1
    assert registry.cli_hooks


def test_a_parts_runtime_slots_are_its_own(fake_parts):
    """A part's runtime slots exist only where it is loaded (decision P132)."""
    from dataclasses import fields

    from geonemo.core.config import Settings
    from geonemo.core.runtime import ServiceRuntime

    slots = {"fake_store", "fake_controller"}
    assert not {field.name for field in fields(ServiceRuntime)} & slots
    pack = parts.load_parts(("geonemo_fake_pack",))
    assert slots <= set(pack.runtime_slots)
    settings = Settings(_env_file=None)
    runtime = ServiceRuntime(settings=settings, config=None, parts=pack)
    assert all(getattr(runtime, name) is None for name in slots)
    toolkit = ServiceRuntime(settings=settings, config=None, parts=parts.load_parts(()))
    with pytest.raises(AttributeError):
        toolkit.fake_store  # noqa: B018 - no loaded part owns it


def test_retrieval_model_arguments_belong_to_their_pack(fake_parts):
    """A model's retrieval settings come from its pack (decision P133)."""
    from types import SimpleNamespace

    from geonemo.knowledge.embedding_retrieval import composition, deployment

    toolkit = SimpleNamespace(parts=parts.load_parts(()))
    with pytest.raises(ValueError, match="the clay retrieval model needs its pack"):
        composition._model_arguments(toolkit, {"clay_profile_id": "clay-s2"})
    with pytest.raises(TypeError, match="unexpected keyword"):
        composition._model_arguments(toolkit, {"clay_grid_sets": [[]]})
    both = SimpleNamespace(parts=parts.load_parts(("geonemo_fake_text_pack", "geonemo_fake_pack")))
    models = composition._model_arguments(
        both, {"nemotron_profile_id": "n", "clay_profile_id": "c", "clay_grid_sets": [[]]}
    )
    assert list(models) == ["clay", "nemotron"]
    assert models["clay"] == {"profile_id": "c", "grid_sets": [[]]}
    assert "clay_profile_id" not in deployment.compose_config(parts.load_parts(())).model_fields


def test_the_deploy_time_check_refuses_parts_the_image_does_not_install(monkeypatch, fake_parts):
    """``parts check`` runs in the image before a deployment changes anything (P138)."""
    import json

    from typer.testing import CliRunner

    from geonemo.core import cli

    deployment = fake_parts / "parts.yaml"
    deployment.write_text(PARTS_LIST)
    monkeypatch.delenv(parts.PARTS_FILE_ENV, raising=False)
    result = CliRunner().invoke(cli.app, ["parts", "check", "--file", str(deployment)])
    assert result.exit_code == 1
    problems = json.loads(result.output)["problems"]
    assert problems == [
        "part 'absent' (geonemo_absent_part) is not installed: "
        "No module named 'geonemo_absent_part'"
    ]

    installed = PARTS_LIST.replace(ABSENT, "")
    deployment.write_text(installed)
    assert CliRunner().invoke(cli.app, ["parts", "check", "--file", str(deployment)]).exit_code == 0
    deployment.write_text(installed.replace("orchestration: nemo", "orchestration: none"))
    result = CliRunner().invoke(cli.app, ["parts", "check", "--file", str(deployment)])
    assert result.exit_code == 1 and "agent_orchestration is none" in result.output

    # The image must load the deployment's own list.
    image = fake_parts / "image-parts.yaml"
    image.write_text(installed)
    monkeypatch.setenv(parts.PARTS_FILE_ENV, str(image))
    result = CliRunner().invoke(cli.app, ["parts", "check", "--file", str(deployment)])
    assert result.exit_code == 1 and "which differs from" in result.output

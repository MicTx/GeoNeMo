# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline contract tests for native NeMo agent hosting."""

from __future__ import annotations

# The upgrade rehearsal (ci/server/upgrade_rehearsal.py) imports this module inside the
# previous release's image, which only has the old geonemo_services names. Keep them until
# the alias is removed (decision P63).
import io
import json
import tarfile
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from urllib.parse import unquote

import anyio
import httpx
import pytest
import yaml
from fastapi import HTTPException
from starlette.requests import Request

from geonemo_services.agents.admission import (
    MAX_AGENT_TREE_BYTES,
    AgentAdmissionError,
    AgentValidatorUnavailable,
    _read_tree,
)
from geonemo_services.agents.admission import (
    admit_agent_root as _admit_agent_root,
)
from geonemo_services.agents.controller import AgentController
from geonemo_services.agents.models import (
    AgentLifecycle,
    DeploymentStatus,
    MessageReference,
    MessageReferenceKind,
    RunStatus,
)
from geonemo_services.agents.platform import (
    NeMoPlatformDeploymentError,
    NeMoPlatformError,
    NeMoPlatformInvocationError,
    PlatformAgentRegistration,
    PlatformDeployment,
    PlatformDeploymentState,
    PlatformInvocation,
    PlatformSession,
    SdkNeMoPlatformClient,
)
from geonemo_services.agents.store import AgentConflictError, MemoryAgentStore
from geonemo_services.api.agent_definitions import (
    SaveAgentDefinitionRequest,
    download_agent_definition,
    get_agent_definition,
    save_agent_definition,
)
from geonemo_services.api.agents import AgUiRunRequest, run_ag_ui_turn
from geonemo_services.api.app import create_app
from geonemo_services.config import Settings
from geonemo_services_client import AGENT_SCOPE_SCHEMA_VERSION, AgentScopeV1

IMAGE_PREFIX = "registry.example.test/geonemo/agents"
IMAGE_REF = f"{IMAGE_PREFIX}/coast-observer@sha256:" + "a" * 64
REVISION = "b" * 40


class _AcceptingLockedValidator:
    def validate_definition(self, config):
        return config

    def register_release(self, release, agent_root):
        assert agent_root
        name = f"{release.config['name']}-r{release.sequence}-registered"
        return PlatformAgentRegistration(
            id=f"platform-{release.id}",
            name=name,
            fileset_name=f"{name}-ethos",
            workspace="default",
            config_digest=SdkNeMoPlatformClient._canonical_config_digest(release.config),
        )


LOCKED_VALIDATOR = _AcceptingLockedValidator()


class _InferenceFixture:
    access = SimpleNamespace(revoke_workload=lambda deployment_id: None)

    def workload(self, deployment, tools, **kwargs):
        return "default/workload-fixture"


def admit_agent_root(*args, **kwargs):
    kwargs.setdefault("validator", LOCKED_VALIDATOR)
    return _admit_agent_root(*args, **kwargs)


def _config() -> dict[str, object]:
    return {
        "config_format": "nemo-agents-spec-v1",
        "name": "coast-observer",
        "description": "Inspect approved coastal imagery.",
        "default_harness": "deepagents",
        "harnesses": {"deepagents": {"kind": "deepagents", "settings": {"deepagents": {}}}},
        "models": {
            "default": {
                "provider": "nvidia",
                "model": "vlm-default",
                "api_key_env": "NVIDIA_API_KEY",
                "temperature": 0.0,
            }
        },
        "skills": {"paths": ["./workspace/skills/geonemo-imagery-discovery"]},
        "mcp": {
            "servers": {
                "geonemo": {
                    "transport": "stdio",
                    "url": "geonemo-tools",
                    "args": ["--scope-file", "/tmp/nemo/geonemo-scope.json"],
                    "allowed_tools": ["catalog_search", "catalog_extent"],
                    "exposure": "harness_native",
                }
            }
        },
        "tools": {"blocked": ["task", "execute", "ls", "write_file", "edit_file", "glob", "grep"]},
        "runtime": {"timeout_seconds": 300, "max_turns": 24},
        "environment": {"workspace": "./workspace", "artifacts": "./artifacts"},
        "telemetry": {
            "enabled": True,
            "provider": "relay",
            "opentelemetry": {
                "enabled": True,
                "endpoints": [{"type": "openinference", "transport": "grpc"}],
            },
        },
    }


def _archive(
    *,
    config: dict[str, object] | None = None,
    extra: dict[str, bytes] | None = None,
    agent_path: str = "agent.yaml",
) -> bytes:
    files = {
        agent_path: yaml.safe_dump(config or _config(), sort_keys=False).encode(),
        "workspace/REVISION": f"{REVISION}\n".encode(),
        "workspace/skills/geonemo-imagery-discovery/SKILL.md": (
            b"---\n"
            b"name: geonemo-imagery-discovery\n"
            b"description: Discover imagery in the approved catalog.\n"
            b"---\n"
            b"# Discover imagery\n"
        ),
        **(extra or {}),
    }
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode="w:gz") as container:
        for name, payload in files.items():
            member = tarfile.TarInfo(name)
            member.size = len(payload)
            container.addfile(member, io.BytesIO(payload))
    return output.getvalue()


def test_runtime_source_tree_above_legacy_budget_remains_bounded():
    archive = _archive(extra={"src/runtime.py": b"#" * 800_001})
    assert len(_read_tree(archive)["src/runtime.py"]) == 800_001
    with pytest.raises(AgentAdmissionError, match="expanded agent_root"):
        _read_tree(_archive(extra={"src/runtime.py": b"#" * MAX_AGENT_TREE_BYTES}))


def _request(app, method: str, path: str, **kwargs):
    if method == "POST" and path.endswith("/deployments") and "json" in kwargs:
        kwargs["json"].setdefault("connection_id", "offline-fixture")
        kwargs["json"].setdefault("model_id", "exact-fixture-model")

    async def send():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return await client.request(method, path, **kwargs)

    return anyio.run(send)


def _ag_ui_request(body: dict[str, object], conversation_id: str, runtime: object) -> str:
    async def send() -> str:
        request = Request(
            {
                "type": "http",
                "method": "POST",
                "path": f"/v1/conversations/{conversation_id}/ag-ui",
                "headers": [],
                "query_string": b"",
                "server": ("testserver", 80),
                "client": ("testclient", 50000),
                "scheme": "http",
            }
        )
        response = await run_ag_ui_turn(
            conversation_id,
            AgUiRunRequest.model_validate(body),
            request,
            runtime,  # type: ignore[arg-type]
        )
        chunks = [chunk async for chunk in response.body_iterator]
        return "".join(chunk.decode() if isinstance(chunk, bytes) else chunk for chunk in chunks)

    return anyio.run(send)


def test_admission_derives_native_capabilities_and_canonical_digest() -> None:
    admitted = admit_agent_root(_archive(), image_ref=IMAGE_REF, allowed_prefixes=(IMAGE_PREFIX,))
    reordered = _archive(extra={"notes.txt": b"hello\n"})
    admitted_again = admit_agent_root(
        _archive(), image_ref=IMAGE_REF, allowed_prefixes=(IMAGE_PREFIX,)
    )

    assert admitted.agent_name == "coast-observer"
    assert admitted.skills_revision == REVISION
    assert admitted.skill_paths == ("./workspace/skills/geonemo-imagery-discovery",)
    assert admitted.allowed_tools == ("catalog_extent", "catalog_search")
    assert admitted.definition_digest == admitted_again.definition_digest
    assert (
        admit_agent_root(
            reordered, image_ref=IMAGE_REF, allowed_prefixes=(IMAGE_PREFIX,)
        ).definition_digest
        != admitted.definition_digest
    )


def test_source_bound_archive_gets_new_immutable_release_and_retries_deduplicate() -> None:
    store = MemoryAgentStore()

    def commit(revision):
        admitted = admit_agent_root(
            _archive(extra={"SOURCE_REVISION": f"{revision}\n".encode()}),
            image_ref=IMAGE_REF,
            allowed_prefixes=(IMAGE_PREFIX,),
        )
        imported = store.create_import(
            admitted,
            source_repository="https://gitlab.test/project",
            source_revision=revision,
            ci_provenance={"pipeline_id": "fixture"},
        )
        return store.commit_import(imported.id)

    first = commit("a" * 40)
    repeated = commit("a" * 40)
    next_revision = commit("c" * 40)
    assert repeated.id == first.id
    assert next_revision.id != first.id
    assert next_revision.sequence == first.sequence + 1
    assert next_revision.definition_digest != first.definition_digest
    assert next_revision.image_ref == first.image_ref == IMAGE_REF
    assert first.source_revision == "a" * 40
    assert next_revision.source_revision == "c" * 40
    assert store.get_release(first.agent_id, first.id).source_revision == "a" * 40


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"agent_path": "nested/agent.yaml"}, "archive root"),
        ({"extra": {"geonemo-scope.json": b"{}"}}, "deployment time"),
        ({"extra": {"nested.zip": b"text"}}, "nested archives"),
        ({"extra": {"binary.dat": b"\xff"}}, "valid UTF-8"),
    ],
)
def test_admission_rejects_non_native_or_unsafe_trees(kwargs, message) -> None:
    with pytest.raises(AgentAdmissionError, match=message):
        admit_agent_root(_archive(**kwargs), image_ref=IMAGE_REF, allowed_prefixes=(IMAGE_PREFIX,))


@pytest.mark.parametrize(
    ("skill_markdown", "message"),
    [
        (b"# Discover imagery\n", "must contain YAML frontmatter"),
        (b"---\nname: [unterminated\n---\nInstructions\n", "valid YAML frontmatter"),
        (b"---\n- not-a-mapping\n---\nInstructions\n", "frontmatter must be a mapping"),
        (
            b"---\nname: different-skill\ndescription: Discover imagery.\n---\nInstructions\n",
            "name must match its skill directory",
        ),
        (
            b"---\nname: geonemo-imagery-discovery\ndescription: '  '\n---\nInstructions\n",
            "must contain a non-empty description",
        ),
    ],
)
def test_admission_rejects_invalid_skill_frontmatter(skill_markdown, message) -> None:
    with pytest.raises(AgentAdmissionError, match=message):
        admit_agent_root(
            _archive(extra={"workspace/skills/geonemo-imagery-discovery/SKILL.md": skill_markdown}),
            image_ref=IMAGE_REF,
            allowed_prefixes=(IMAGE_PREFIX,),
        )


def test_admission_rejects_links_traversal_endpoints_and_unapproved_images() -> None:
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode="w:gz") as container:
        member = tarfile.TarInfo("../agent.yaml")
        payload = yaml.safe_dump(_config()).encode()
        member.size = len(payload)
        container.addfile(member, io.BytesIO(payload))
    with pytest.raises(AgentAdmissionError, match="normalized and relative"):
        admit_agent_root(output.getvalue(), image_ref=IMAGE_REF, allowed_prefixes=(IMAGE_PREFIX,))

    linked = io.BytesIO()
    with tarfile.open(fileobj=linked, mode="w:gz") as container:
        member = tarfile.TarInfo("agent.yaml")
        member.type = tarfile.SYMTYPE
        member.linkname = "/etc/passwd"
        container.addfile(member)
    with pytest.raises(AgentAdmissionError, match="links, devices"):
        admit_agent_root(linked.getvalue(), image_ref=IMAGE_REF, allowed_prefixes=(IMAGE_PREFIX,))

    config = _config()
    config["models"]["default"]["base_url"] = "https://provider.invalid/v1"  # type: ignore[index]
    with pytest.raises(AgentAdmissionError, match="base_url"):
        admit_agent_root(
            _archive(config=config), image_ref=IMAGE_REF, allowed_prefixes=(IMAGE_PREFIX,)
        )
    with pytest.raises(AgentAdmissionError, match="approved prefixes"):
        admit_agent_root(
            _archive(), image_ref=IMAGE_REF, allowed_prefixes=("registry.example.test/other",)
        )


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (
            lambda config: config["mcp"]["servers"]["geonemo"].update(  # type: ignore[index,union-attr]
                {"env": {"TOKEN": "inline"}}
            ),
            "source environment",
        ),
        (
            lambda config: config["mcp"]["servers"]["geonemo"].update(  # type: ignore[index,union-attr]
                {"allowed_tools": ["arbitrary_shell"]}
            ),
            "unsupported geonemo tools",
        ),
        (
            lambda config: config["models"]["default"].update(  # type: ignore[index,union-attr]
                {"provider": "unregistered"}
            ),
            "supported hosted protocol",
        ),
    ],
)
def test_admission_rejects_unmanaged_runtime_capabilities(mutate, message) -> None:
    config = _config()
    mutate(config)
    with pytest.raises(AgentAdmissionError, match=message):
        admit_agent_root(
            _archive(config=config),
            image_ref=IMAGE_REF,
            allowed_prefixes=(IMAGE_PREFIX,),
        )


def test_admission_rejects_generated_scope_at_any_depth_and_more_archives() -> None:
    with pytest.raises(AgentAdmissionError, match="deployment time"):
        admit_agent_root(
            _archive(extra={"workspace/geonemo-scope.json": b"{}"}),
            image_ref=IMAGE_REF,
            allowed_prefixes=(IMAGE_PREFIX,),
        )
    with pytest.raises(AgentAdmissionError, match="nested archives"):
        admit_agent_root(
            _archive(extra={"workspace/reference.tar.xz": b"text"}),
            image_ref=IMAGE_REF,
            allowed_prefixes=(IMAGE_PREFIX,),
        )


def _healthy_store():
    store = MemoryAgentStore()
    imported = store.create_import(
        admit_agent_root(_archive(), image_ref=IMAGE_REF, allowed_prefixes=(IMAGE_PREFIX,)),
        source_repository=None,
        source_revision=None,
        ci_provenance={},
    )
    release = store.commit_import(imported.id)
    agent = store.list_agents()[0]
    deployment = store.create_deployment(
        agent_id=agent.id,
        release_id=release.id,
        channel="candidate",
        owner_id="offline-development",
        inference_binding={
            "connection_revision": 1,
            "secret_ref": "default/private-fixture",
            "base_url": "https://gateway.test/v1",
            "provider": "openai-compatible",
            "model_id": "exact-fixture-model",
        },
        project_id="coast-project",
        collections=["coast-most-recent"],
        ttl_seconds=28_800,
    )
    deployment = store.update_deployment(deployment.id, status=DeploymentStatus.HEALTHY)
    return store, agent, release, deployment


def test_conversation_scope_and_active_run_are_immutable_and_serialized() -> None:
    store, agent, release, deployment = _healthy_store()
    with pytest.raises(AgentConflictError, match="another project"):
        store.create_conversation(
            agent_id=agent.id,
            deployment_id=deployment.id,
            project_id="other-project",
            title=None,
        )
    conversation = store.create_conversation(
        agent_id=agent.id,
        deployment_id=None,
        project_id="coast-project",
        title="Review",
    )
    assert conversation.deployment_id == deployment.id
    assert conversation.release_id == release.id
    assert conversation.collections == ["coast-most-recent"]

    first = store.create_run(conversation.id, "first")
    with pytest.raises(AgentConflictError, match="active run"):
        store.create_run(conversation.id, "duplicate")
    claimed = store.claim_run()
    assert claimed is not None
    snapshot = store.conversation_messages(conversation.id, through_sequence=claimed.input_sequence)
    assert [message.content for message in snapshot] == ["first"]
    store.complete_run(
        first.id,
        content="answer",
        platform_session_id="session-1",
        trace_id="trace-1",
        trace_url="http://phoenix.invalid/trace-1",
    )
    assert store.release_has_successful_canary(agent.id, release.id)
    second = store.create_run(conversation.id, "second")
    second_snapshot = store.conversation_messages(
        conversation.id, through_sequence=second.input_sequence
    )
    assert [message.content for message in second_snapshot] == [
        "first",
        "answer",
        "second",
    ]


def test_turn_idempotency_and_explicit_conversation_close() -> None:
    store, agent, _release, deployment = _healthy_store()
    conversation = store.create_conversation(
        agent_id=agent.id,
        deployment_id=deployment.id,
        project_id="coast-project",
        title=None,
    )
    first = store.create_run(conversation.id, "inspect", idempotency_key="turn-1")
    repeated = store.create_run(conversation.id, "inspect", idempotency_key="turn-1")
    assert repeated.id == first.id
    with pytest.raises(AgentConflictError, match="another message"):
        store.create_run(conversation.id, "different", idempotency_key="turn-1")
    store.request_run_cancel(first.id)
    closing = store.begin_conversation_close(conversation.id)
    assert closing.session_status.value == "closing"
    closed = store.complete_conversation_close(conversation.id)
    assert closed.session_status.value == "closed"
    with pytest.raises(AgentConflictError, match="closed"):
        store.create_run(conversation.id, "too late", idempotency_key="turn-2")


def test_failed_close_keeps_turn_admission_closed_and_close_claim_is_exclusive() -> None:
    store, agent, _release, deployment = _healthy_store()
    conversation = store.create_conversation(
        agent_id=agent.id,
        deployment_id=deployment.id,
        project_id="coast-project",
        title=None,
    )
    with pytest.raises(AgentConflictError, match="was not claimed"):
        store.complete_conversation_close(conversation.id)
    store.begin_conversation_close(conversation.id)
    with pytest.raises(AgentConflictError, match="already in progress"):
        store.begin_conversation_close(conversation.id)
    store.fail_conversation_session(conversation.id, "private upstream details")
    with pytest.raises(AgentConflictError, match="closing or closed"):
        store.create_run(conversation.id, "too late", idempotency_key="turn-after-close")
    retry = store.begin_conversation_close(conversation.id)
    assert retry.session_status.value == "closing"


def test_recovery_terminalizes_ambiguous_work() -> None:
    store, agent, release, healthy = _healthy_store()
    conversation = store.create_conversation(
        agent_id=agent.id,
        deployment_id=healthy.id,
        project_id="coast-project",
        title=None,
    )
    run = store.create_run(conversation.id, "inspect")
    assert store.claim_run().status == RunStatus.RUNNING  # type: ignore[union-attr]
    pending = store.create_deployment(
        agent_id=agent.id,
        release_id=release.id,
        channel="candidate",
        project_id="coast-project",
        collections=["coast-most-recent"],
        ttl_seconds=28_800,
    )
    assert store.claim_deployment().id == pending.id  # type: ignore[union-attr]

    recovered = store.recover_interrupted_work()
    assert recovered == {"runs": 1, "deployments": 1}
    assert store.get_run(run.id).error == "worker_interrupted"
    assert store.get_deployment(pending.id).error == "worker_interrupted"


def test_locked_platform_validator_accepts_known_version_metadata_bug_and_cleans_up() -> None:
    requests: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append((request.method, request.url.path))
        if request.url.path == "/cluster-info":
            return httpx.Response(
                200,
                json={
                    "platform_version": "0.0.0",
                    "revision": "a8b4f52ec31a993c8f4bdc0f0ce2f562a798da72",
                },
            )
        if request.method == "POST":
            payload = json.loads(request.content)
            return httpx.Response(201, json={"config": payload["config"]})
        return httpx.Response(204)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    platform = SdkNeMoPlatformClient(
        "http://platform.invalid",
        inference_service=_InferenceFixture(),
        services_endpoint="http://services.invalid",
        otlp_endpoint="http://phoenix.invalid:4317",
        public_phoenix_endpoint="http://phoenix.invalid:6006",
        client=client,
    )
    assert platform.validate_definition(_config())["name"] == "coast-observer"
    assert requests[0] == ("GET", "/cluster-info")
    assert requests[1][0] == "POST"
    assert requests[2][0] == "DELETE"


def test_platform_integral_runtime_normalization_is_canonicalized() -> None:
    class FloatNormalizingValidator:
        def validate_definition(self, config):
            normalized = json.loads(json.dumps(config))
            normalized["runtime"]["timeout_seconds"] = 300.0
            normalized["runtime"]["max_turns"] = 24.0
            return normalized

    admitted = admit_agent_root(
        _archive(config=_config()),
        image_ref=IMAGE_REF,
        allowed_prefixes=(IMAGE_PREFIX,),
        validator=FloatNormalizingValidator(),
    )
    assert admitted.config["runtime"] == {"timeout_seconds": 300, "max_turns": 24}


def test_platform_agent_comparison_accepts_only_integral_number_normalization() -> None:
    expected = _config()
    normalized = json.loads(json.dumps(expected))
    normalized["runtime"]["timeout_seconds"] = 300.0
    normalized["runtime"]["max_turns"] = 24.0

    assert SdkNeMoPlatformClient._configs_equivalent(expected, normalized)

    normalized["runtime"]["timeout_seconds"] = 300.5
    assert not SdkNeMoPlatformClient._configs_equivalent(expected, normalized)

    normalized = json.loads(json.dumps(expected))
    normalized["telemetry"]["enabled"] = 1
    assert not SdkNeMoPlatformClient._configs_equivalent(expected, normalized)


def test_expired_deployment_cannot_be_retried_without_a_fresh_lifetime() -> None:
    store, _agent, _release, deployment = _healthy_store()
    store.update_deployment(deployment.id, status=DeploymentStatus.EXPIRED)

    with pytest.raises(AgentConflictError, match="only failed or stopped"):
        store.retry_deployment(deployment.id)


def test_unlimited_deployment_survives_time_passing_and_can_be_stopped(monkeypatch) -> None:
    store, agent, release, fixed = _healthy_store()
    unlimited = store.create_deployment(
        agent_id=agent.id,
        release_id=release.id,
        channel="candidate",
        project_id="coast-project",
        collections=["coast-most-recent"],
        ttl_seconds=None,
    )
    assert unlimited.expires_at is None
    stopped: list[str] = []

    class Platform:
        def deploy(self, _release, deployment, _archive):
            assert deployment.expires_at is None
            return PlatformDeployment(id="native-unlimited", name="unlimited-agent")

        def logs(self, _deployment, *, tail):
            return []

        def stop(self, deployment):
            stopped.append(deployment.id)

    controller = AgentController(store, Platform())
    assert controller.process_once()["deployments"] == 1
    assert store.get_deployment(unlimited.id).status == DeploymentStatus.HEALTHY

    future = datetime.now(UTC) + timedelta(days=365)

    class FutureDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return future

    monkeypatch.setattr("geonemo_services.agents.store._now", lambda: future)
    monkeypatch.setattr("geonemo_services.agents.controller.datetime", FutureDatetime)
    assert controller.process_once()["deployments"] == 1
    assert store.get_deployment(fixed.id).status == DeploymentStatus.EXPIRED
    assert controller.process_once()["deployments"] == 0
    assert store.get_deployment(unlimited.id).status == DeploymentStatus.HEALTHY
    assert stopped == [fixed.id]

    store.update_deployment(unlimited.id, status=DeploymentStatus.STOPPING)
    assert controller.process_once()["deployments"] == 1
    assert store.get_deployment(unlimited.id).status == DeploymentStatus.STOPPED
    assert store.get_deployment(unlimited.id).expires_at is None
    assert stopped == [fixed.id, unlimited.id]


def test_runtime_projection_omits_fabric_unsupported_tool_filter_only() -> None:
    _store, _agent, release, _deployment = _healthy_store()
    platform = SdkNeMoPlatformClient(
        "http://platform.invalid",
        inference_service=_InferenceFixture(),
        services_endpoint="http://services.invalid",
        otlp_endpoint="http://phoenix.invalid:4317",
        public_phoenix_endpoint="http://phoenix.invalid:6006",
        client=httpx.Client(transport=httpx.MockTransport(lambda _request: httpx.Response(500))),
    )
    projected = yaml.safe_load(platform._render_config(release))
    assert "allowed_tools" not in projected["mcp"]["servers"]["geonemo"]
    assert "env" not in projected["mcp"]["servers"]["geonemo"]
    assert "base_url" not in projected["models"]["default"]
    assert release.config["mcp"]["servers"]["geonemo"]["allowed_tools"] == [
        "catalog_search",
        "catalog_extent",
    ]


def test_runtime_scope_round_trips_through_shared_agent_schema(tmp_path) -> None:
    _store, _agent, release, deployment = _healthy_store()
    deployment.datasets = ["conus-clay"]
    platform = SdkNeMoPlatformClient(
        "http://platform.invalid",
        inference_service=_InferenceFixture(),
        services_endpoint="http://services.invalid",
        otlp_endpoint="http://phoenix.invalid:4317",
        public_phoenix_endpoint="http://phoenix.invalid:6006",
        client=httpx.Client(transport=httpx.MockTransport(lambda _request: httpx.Response(500))),
    )
    scope_file = tmp_path / "geonemo-scope.json"
    scope_file.write_bytes(platform._render_scope(release, deployment))

    scope = AgentScopeV1.from_file(scope_file)
    assert scope.schema_version == AGENT_SCOPE_SCHEMA_VERSION
    assert scope.services_url == "http://services.invalid"
    assert scope.project_id == "coast-project"
    assert scope.allowed_collections == ("coast-most-recent",)
    assert scope.allowed_datasets == ("conus-clay",)
    assert scope.allowed_tools == ("catalog_extent", "catalog_search")
    assert scope.skills == ("geonemo-imagery-discovery",)
    assert scope.skills_revision == REVISION
    assert scope.agent_name == "coast-observer"
    assert scope.agent_revision == release.definition_digest
    assert set(json.loads(scope_file.read_text())) == {
        "schema_version",
        "services_url",
        "project_id",
        "allowed_collections",
        "allowed_datasets",
        "allowed_tools",
        "skills",
        "skills_revision",
        "skills_root",
        "agent_name",
        "agent_revision",
    }


def test_platform_0_5_capability_gate_exposes_named_environment_resources() -> None:
    platform = SdkNeMoPlatformClient(
        "http://platform.invalid",
        inference_service=_InferenceFixture(),
        services_endpoint="http://services.invalid",
        otlp_endpoint="http://phoenix.invalid:4317",
        public_phoenix_endpoint="http://phoenix.invalid:6006",
        client=httpx.Client(transport=httpx.MockTransport(lambda _request: httpx.Response(500))),
    )
    capabilities = platform.runtime_capabilities()
    assert capabilities.named_agent_environments is True
    assert capabilities.workload_secret_bindings is True
    assert capabilities.inline_environment_compute is True


def test_deploy_uses_named_native_binding_without_provider_hot_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, _agent, release, deployment = _healthy_store()
    deployment_payload: dict[str, object] = {}
    resource_payloads: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if "/secrets" in request.url.path or "/providers" in request.url.path:
            raise AssertionError("shared provider bootstrap must not run during deploy")
        if request.method == "POST" and request.url.path.endswith("/filesets"):
            return httpx.Response(201, json={})
        if request.method == "PUT" and "/filesets/" in request.url.path:
            return httpx.Response(204)
        if request.method == "POST" and request.url.path.endswith("/agents"):
            return httpx.Response(201, json={"id": "agent-id"})
        if request.method == "POST" and any(
            request.url.path.endswith(suffix)
            for suffix in ("/environment-specs", "/compute-specs", "/environments")
        ):
            resource_payloads.append(json.loads(request.content))
            return httpx.Response(201, json={})
        if request.method == "POST" and request.url.path.endswith("/deployments"):
            deployment_payload.update(json.loads(request.content))
            return httpx.Response(201, json={"id": "deployment-id", "name": "deployment-name"})
        if request.method == "GET" and "/deployments/" in request.url.path:
            return httpx.Response(200, json={"status": "running"})
        raise AssertionError(f"unexpected Platform request: {request.method} {request.url}")

    platform = SdkNeMoPlatformClient(
        "http://platform.invalid",
        inference_service=_InferenceFixture(),
        services_endpoint="http://services.invalid",
        otlp_endpoint="http://phoenix.invalid:4317",
        public_phoenix_endpoint="http://phoenix.invalid:6006",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    monkeypatch.setattr(platform.sdk.files.filesets, "create", lambda **_kwargs: None)
    monkeypatch.setattr(platform.sdk.files, "upload_content", lambda **_kwargs: None)
    result = platform.deploy(release, deployment, store.release_archive(release.id))

    assert result.id == "deployment-id"
    assert str(deployment_payload["environment"]).startswith("default/geonemo-environment-")
    assert len(resource_payloads) == 3
    environment_spec, compute_spec, environment = resource_payloads
    assert environment_spec["env"]["GEONEMO_MODEL_TIMEOUT_SECONDS"] == "120"
    assert environment_spec["secrets"]["NVIDIA_API_KEY"] == "default/private-fixture"
    assert environment_spec["secrets"]["GEONEMO_SERVICES_TOKEN"] == "default/workload-fixture"
    assert environment_spec["model_provider_override"]["base_url"] == "https://gateway.test/v1"
    assert environment_spec["metadata"]["project_id"] == "coast-project"
    assert compute_spec["resources"] == {
        "requests": {"cpu": "1", "memory": "1Gi"},
        "limits": {"cpu": "4", "memory": "8Gi"},
    }
    assert environment["environment_spec"].startswith("default/geonemo-envspec-")
    assert environment["compute_spec"].startswith("default/geonemo-compute-")
    serialized = json.dumps(deployment_payload)
    assert "must-not-be-used-by-deploy" not in serialized
    assert "http://services.invalid" not in serialized


def test_named_environment_reuse_fails_closed_on_content_conflict() -> None:
    methods: list[str] = []
    responses = iter(
        [
            httpx.Response(409),
            httpx.Response(
                200,
                json={
                    "name": "geonemo-compute-test",
                    "description": "different",
                    "resources": {},
                },
            ),
        ]
    )
    platform = SdkNeMoPlatformClient(
        "http://platform.invalid",
        inference_service=_InferenceFixture(),
        services_endpoint="http://services.invalid",
        otlp_endpoint="http://phoenix.invalid:4317",
        public_phoenix_endpoint="http://phoenix.invalid:6006",
        client=httpx.Client(
            transport=httpx.MockTransport(
                lambda request: methods.append(request.method) or next(responses)
            )
        ),
    )
    with pytest.raises(NeMoPlatformError, match="different content"):
        platform._ensure_named_resource(
            "compute-specs",
            {
                "name": "geonemo-compute-test",
                "description": "expected",
                "resources": {"limits": {"cpu": "4"}, "requests": {"cpu": "1"}},
            },
        )
    assert methods == ["POST", "GET"]


def test_named_environment_reuse_accepts_identical_content() -> None:
    payload = {
        "name": "geonemo-compute-test",
        "description": "bounded",
        "resources": {"limits": {"cpu": "4"}, "requests": {"cpu": "1"}},
    }
    methods: list[str] = []
    responses = iter([httpx.Response(409), httpx.Response(200, json=payload)])
    platform = SdkNeMoPlatformClient(
        "http://platform.invalid",
        inference_service=_InferenceFixture(),
        services_endpoint="http://services.invalid",
        otlp_endpoint="http://phoenix.invalid:4317",
        public_phoenix_endpoint="http://phoenix.invalid:6006",
        client=httpx.Client(
            transport=httpx.MockTransport(
                lambda request: methods.append(request.method) or next(responses)
            )
        ),
    )
    platform._ensure_named_resource("compute-specs", payload)
    assert methods == ["POST", "GET"]


def test_native_resource_names_are_canonical_and_content_addressed() -> None:
    first = {"description": "bounded", "resources": {"limits": {"cpu": "4"}}}
    reordered = {"resources": {"limits": {"cpu": "4"}}, "description": "bounded"}
    changed = {"description": "bounded", "resources": {"limits": {"cpu": "8"}}}

    assert SdkNeMoPlatformClient._content_name("compute", first) == (
        SdkNeMoPlatformClient._content_name("compute", reordered)
    )
    assert SdkNeMoPlatformClient._content_name("compute", first) != (
        SdkNeMoPlatformClient._content_name("compute", changed)
    )


def test_runtime_verifies_identity_without_shared_inference_bootstrap() -> None:
    requests: list[tuple[str, str, dict[str, object] | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content) if request.content else None
        requests.append((request.method, request.url.path, payload))
        if request.url.path == "/cluster-info":
            return httpx.Response(
                200,
                json={
                    "platform_version": "0.5.0",
                    "revision": "a8b4f52ec31a993c8f4bdc0f0ce2f562a798da72",
                },
            )
        if request.method == "POST":
            return httpx.Response(409)
        if request.method in {"PATCH", "PUT"}:
            return httpx.Response(200, json={})
        return httpx.Response(200, json={"status": "READY"})

    platform = SdkNeMoPlatformClient(
        "http://platform.invalid",
        inference_service=_InferenceFixture(),
        services_endpoint="http://services.invalid",
        otlp_endpoint="http://phoenix.invalid:4317",
        public_phoenix_endpoint="http://phoenix.invalid:6006",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    platform.prepare_runtime()
    platform.prepare_runtime()

    assert requests == [("GET", "/cluster-info", None)]


def test_runtime_refuses_provider_writes_before_locked_version_verification() -> None:
    methods: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        methods.append(request.method)
        return httpx.Response(
            200,
            json={"platform_version": "0.5.0", "revision": "unexpected"},
        )

    platform = SdkNeMoPlatformClient(
        "http://platform.invalid",
        inference_service=_InferenceFixture(),
        services_endpoint="http://services.invalid",
        otlp_endpoint="http://phoenix.invalid:4317",
        public_phoenix_endpoint="http://phoenix.invalid:6006",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    with pytest.raises(AgentValidatorUnavailable, match="cannot be verified"):
        platform.prepare_runtime()

    assert methods == ["GET"]


def test_controller_persists_failed_platform_projection_and_logs() -> None:
    store, _agent, _release, deployment = _healthy_store()
    failed = store.create_deployment(
        agent_id=deployment.agent_id,
        release_id=deployment.release_id,
        channel="candidate",
        project_id="coast-project",
        collections=["coast-most-recent"],
        ttl_seconds=3600,
    )

    class FailingPlatform:
        def deploy(self, *_args):
            raise NeMoPlatformDeploymentError(
                "startup failed",
                PlatformDeployment(id="platform-id", name="platform-name"),
            )

        def logs(self, _deployment, *, tail):
            assert tail == 500
            return ["specific workload error"]

    controller = AgentController(store, FailingPlatform())
    assert controller.process_once()["failures"] == 1
    stored = store.get_deployment(failed.id)
    assert stored.status == DeploymentStatus.FAILED
    assert stored.platform_deployment_id == "platform-id"
    assert stored.platform_deployment_name == "platform-name"
    assert any("specific workload error" in row.message for row in store.deployment_logs(failed.id))


def test_platform_stop_waits_until_async_deletion_is_confirmed() -> None:
    _store, _agent, _release, deployment = _healthy_store()
    deployment = deployment.model_copy(update={"platform_deployment_name": "platform-name"})
    requests: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request.method)
        if request.method == "DELETE":
            return httpx.Response(202)
        if requests.count("GET") == 1:
            return httpx.Response(200, json={"status": "deleting"})
        return httpx.Response(404)

    platform = SdkNeMoPlatformClient(
        "http://platform.invalid",
        inference_service=_InferenceFixture(),
        services_endpoint="http://services.invalid",
        otlp_endpoint="http://phoenix.invalid:4317",
        public_phoenix_endpoint="http://phoenix.invalid:6006",
        poll_seconds=0.001,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    platform.stop(deployment)
    assert requests == ["DELETE", "GET", "GET"]


@pytest.mark.parametrize(
    ("status_code", "payload", "expected"),
    [
        (200, {"status": "running"}, PlatformDeploymentState(status="running")),
        (
            200,
            {"status": "failed", "error": "backend disappeared"},
            PlatformDeploymentState(status="failed", detail="backend disappeared"),
        ),
        (
            404,
            {},
            PlatformDeploymentState(status="missing", detail="Platform deployment was not found"),
        ),
    ],
)
def test_platform_deployment_state_reports_routability(
    status_code: int, payload: dict[str, str], expected: PlatformDeploymentState
) -> None:
    _store, _agent, _release, deployment = _healthy_store()
    deployment = deployment.model_copy(update={"platform_deployment_name": "platform-deployment"})
    platform = SdkNeMoPlatformClient(
        "http://platform.invalid",
        inference_service=_InferenceFixture(),
        services_endpoint="http://services.invalid",
        otlp_endpoint="http://phoenix.invalid:4317",
        public_phoenix_endpoint="http://phoenix.invalid:6006",
        client=httpx.Client(
            transport=httpx.MockTransport(
                lambda _request: httpx.Response(status_code, json=payload)
            )
        ),
    )

    assert platform.deployment_state(deployment) == expected
    expected_routable = status_code == 200 and payload["status"] == "running"
    assert platform.deployment_state(deployment).routable is expected_routable


def test_controller_reuses_persistent_session_and_persists_only_final_output() -> None:
    store, agent, _release, deployment = _healthy_store()
    conversation = store.create_conversation(
        agent_id=agent.id,
        deployment_id=deployment.id,
        project_id="coast-project",
        title=None,
    )
    run = store.create_run(conversation.id, "inspect")
    session_creations: list[str] = []
    invoked_messages: list[list[str]] = []

    class FakePlatform:
        def ensure_session(self, _deployment, *, conversation_id):
            assert conversation_id == conversation.id
            session_creations.append(conversation_id)
            return PlatformSession(id="session-1", name="conversation-session")

        def invoke(
            self,
            _deployment,
            messages,
            *,
            run_id,
            session_id,
            session_name,
            cancelled,
        ):
            invoked_messages.append([message.content for message in messages])
            assert not cancelled()
            assert session_id == "session-1"
            assert session_name == "conversation-session"
            return PlatformInvocation(
                content="answer body",
                session_id="session-1",
                trace_id="trace-1",
                trace_url="http://phoenix.invalid/trace-1",
            )

        def deploy(self, release, deployment, agent_root):
            return PlatformDeployment(id="unused", name="unused")

        def stop(self, deployment):
            return None

        def logs(self, deployment, *, tail=500):
            return []

        def close(self):
            return None

        def close_run(self, run_id):
            return None

        def validate_definition(self, config):
            return config

    controller = AgentController(store, FakePlatform())
    counts = controller.process_once()
    assert counts == {"deployments": 0, "runs": 1, "failures": 0}
    completed = store.get_run(run.id)
    assert completed.status == RunStatus.SUCCEEDED
    assert completed.platform_session_id == "session-1"
    assert store.get_conversation(conversation.id).platform_session_id == "session-1"
    assert not any(event.event == "run.output.delta" for event in store.run_events(run.id))
    second = store.create_run(conversation.id, "inspect again")
    assert controller.process_once() == {"deployments": 0, "runs": 1, "failures": 0}
    assert store.get_run(second.id).platform_session_id == "session-1"
    assert session_creations == [conversation.id]
    assert invoked_messages == [["inspect"], ["inspect again"]]


def test_controller_refuses_to_invoke_terminal_platform_deployment() -> None:
    store, agent, _release, deployment = _healthy_store()
    conversation = store.create_conversation(
        agent_id=agent.id,
        deployment_id=deployment.id,
        project_id="coast-project",
        title=None,
    )
    run = store.create_run(conversation.id, "inspect")

    class FailedPlatform:
        def deployment_state(self, _deployment):
            return PlatformDeploymentState(status="failed", detail="GPU lease recovery failed")

        def invoke(self, *_args, **_kwargs):
            raise AssertionError("an unroutable deployment must not be invoked")

    counts = AgentController(store, FailedPlatform()).process_once()

    assert counts == {"deployments": 0, "runs": 1, "failures": 1}
    assert store.get_run(run.id).status == RunStatus.FAILED
    stored = store.get_deployment(deployment.id)
    assert stored.status == DeploymentStatus.FAILED
    assert "GPU lease recovery failed" in (stored.error or "")
    assert any(
        "GPU lease recovery failed" in row.message for row in store.deployment_logs(deployment.id)
    )


def test_streamed_fabric_error_preserves_detail_trace_and_activity() -> None:
    store, agent, _release, deployment = _healthy_store()
    conversation = store.create_conversation(
        agent_id=agent.id,
        deployment_id=deployment.id,
        project_id="coast-project",
        title=None,
    )
    run = store.create_run(conversation.id, "inspect")

    class FailingInvocationPlatform:
        def ensure_session(self, _deployment, *, conversation_id):
            return PlatformSession(id="session-failed", name=f"conversation-{conversation_id}")

        def invoke(self, *_args, run_id, **_kwargs):
            assert run_id == run.id
            raise NeMoPlatformInvocationError(
                "Inference provider authentication failed",
                trace_id="trace-failed",
                trace_url="http://phoenix.invalid/trace-failed",
            )

    counts = AgentController(store, FailingInvocationPlatform()).process_once()
    assert counts == {"deployments": 0, "runs": 1, "failures": 1}
    failed = store.get_run(run.id)
    assert failed.status == RunStatus.FAILED
    assert "Inference provider authentication failed" in failed.error
    assert failed.trace_id == "trace-failed"
    assert failed.trace_url == "http://phoenix.invalid/trace-failed"
    assert any(
        run.id in row.message and "Inference provider authentication failed" in row.message
        for row in store.deployment_logs(deployment.id)
    )


def test_platform_stream_parser_surfaces_openai_error_frame() -> None:
    _store, _agent, _release, deployment = _healthy_store()
    deployment = deployment.model_copy(
        update={
            "platform_deployment_id": "platform-id",
            "platform_deployment_name": "platform-name",
        }
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/sessions"):
            payload = json.loads(request.content)
            return httpx.Response(201, json={"id": "session-id", "name": payload["name"]})
        if request.url.path.endswith("/chat/completions"):
            return httpx.Response(
                200,
                text='data: {"error":{"message":"exact Fabric failure","type":"RuntimeError"}}\n\n',
            )
        return httpx.Response(204)

    platform = SdkNeMoPlatformClient(
        "http://platform.invalid",
        inference_service=_InferenceFixture(),
        services_endpoint="http://services.invalid",
        otlp_endpoint="http://phoenix.invalid:4317",
        public_phoenix_endpoint="http://phoenix.invalid:6006",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(NeMoPlatformInvocationError, match="exact Fabric failure") as raised:
        platform.invoke(deployment, [], run_id="run-id")
    assert len(raised.value.trace_id) == 32
    assert raised.value.trace_url is None


def test_platform_closes_session_when_session_callback_fails() -> None:
    _store, _agent, _release, deployment = _healthy_store()
    deployment = deployment.model_copy(
        update={
            "platform_deployment_id": "platform-id",
            "platform_deployment_name": "platform-name",
        }
    )
    requests: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append((request.method, request.url.path))
        if request.url.path.endswith("/sessions"):
            payload = json.loads(request.content)
            return httpx.Response(201, json={"id": "session-id", "name": payload["name"]})
        return httpx.Response(204)

    platform = SdkNeMoPlatformClient(
        "http://platform.invalid",
        inference_service=_InferenceFixture(),
        services_endpoint="http://services.invalid",
        otlp_endpoint="http://phoenix.invalid:4317",
        public_phoenix_endpoint="http://phoenix.invalid:6006",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    def fail_to_persist(_session_id: str) -> None:
        raise RuntimeError("persistence failed")

    with pytest.raises(RuntimeError, match="persistence failed"):
        platform.invoke(
            deployment,
            [],
            run_id="run-id",
            on_session=fail_to_persist,
        )
    assert requests == [
        ("POST", "/apis/agents/v2/workspaces/default/sessions"),
        ("POST", "/apis/agents/v2/workspaces/default/sessions/conversation-runrunid/close"),
    ]


def test_platform_closes_requested_session_name_after_malformed_create_response() -> None:
    _store, _agent, _release, deployment = _healthy_store()
    deployment = deployment.model_copy(
        update={
            "platform_deployment_id": "platform-id",
            "platform_deployment_name": "platform-name",
        }
    )
    requests: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append((request.method, request.url.path))
        if request.url.path.endswith("/sessions"):
            return httpx.Response(201, content=b"not-json")
        return httpx.Response(204)

    platform = SdkNeMoPlatformClient(
        "http://platform.invalid",
        inference_service=_InferenceFixture(),
        services_endpoint="http://services.invalid",
        otlp_endpoint="http://phoenix.invalid:4317",
        public_phoenix_endpoint="http://phoenix.invalid:6006",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(NeMoPlatformError, match="invalid session"):
        platform.invoke(deployment, [], run_id="run-id")
    assert requests == [
        ("POST", "/apis/agents/v2/workspaces/default/sessions"),
        ("POST", "/apis/agents/v2/workspaces/default/sessions/conversation-runrunid/close"),
    ]


def test_platform_chat_http_error_preserves_response_detail() -> None:
    _store, _agent, _release, deployment = _healthy_store()
    deployment = deployment.model_copy(
        update={
            "platform_deployment_id": "platform-id",
            "platform_deployment_name": "platform-name",
        }
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/sessions"):
            payload = json.loads(request.content)
            return httpx.Response(201, json={"id": "session-id", "name": payload["name"]})
        if request.url.path.endswith("/chat/completions"):
            return httpx.Response(
                502,
                headers={"content-type": "application/json"},
                stream=httpx.ByteStream(b'{"detail":"MCP child startup failed"}'),
            )
        return httpx.Response(204)

    platform = SdkNeMoPlatformClient(
        "http://platform.invalid",
        inference_service=_InferenceFixture(),
        services_endpoint="http://services.invalid",
        otlp_endpoint="http://phoenix.invalid:4317",
        public_phoenix_endpoint="http://phoenix.invalid:6006",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(NeMoPlatformInvocationError, match="MCP child startup failed") as raised:
        platform.invoke(deployment, [], run_id="run-id")
    assert raised.value.trace_url is None


def test_platform_registers_release_once_and_adopts_only_identical_agent() -> None:
    store, _, release, _ = _healthy_store()
    archive = store.release_archive(release.id)
    requests: list[tuple[str, str]] = []
    agent_name = SdkNeMoPlatformClient._release_agent_name(release)
    fileset_name = f"{agent_name}-ethos"
    config_digest = SdkNeMoPlatformClient._canonical_config_digest(release.config)
    staged = SdkNeMoPlatformClient._archive_files(archive)
    staged["agent.yaml"] = yaml.safe_dump(release.config, sort_keys=False).encode()
    staged.pop("AGENT-SPEC.md", None)

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append((request.method, request.url.path))
        if request.method == "POST" and request.url.path.endswith("/filesets"):
            return httpx.Response(409)
        if request.method == "GET" and request.url.path.endswith(f"/filesets/{fileset_name}"):
            return httpx.Response(
                200,
                json={
                    "custom_fields": {
                        "geonemo_definition_digest": release.definition_digest,
                        "geonemo_config_digest": config_digest,
                    }
                },
            )
        if request.method == "GET" and request.url.path.endswith(f"/{fileset_name}/files"):
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"path": name, "size": len(content)} for name, content in staged.items()
                    ]
                },
            )
        if request.method == "GET" and f"/{fileset_name}/-/" in request.url.path:
            name = unquote(request.url.path.split("/-/", 1)[1])
            return httpx.Response(200, content=staged[name])
        if request.method == "POST" and request.url.path.endswith("/agents"):
            return httpx.Response(409)
        if request.method == "GET" and "/agents/" in request.url.path:
            normalized = json.loads(json.dumps(release.config))
            normalized["runtime"]["timeout_seconds"] = 300.0
            normalized["runtime"]["max_turns"] = 24.0
            return httpx.Response(
                200,
                json={
                    "id": "platform-agent-1",
                    "config_format": "nemo-agents-spec-v1",
                    "config": normalized,
                },
            )
        raise AssertionError(f"unexpected Platform request: {request.method} {request.url}")

    platform = SdkNeMoPlatformClient(
        "http://platform.invalid",
        inference_service=_InferenceFixture(),
        services_endpoint="http://services.invalid",
        otlp_endpoint="http://phoenix.invalid:4317",
        public_phoenix_endpoint="http://phoenix.invalid:6006",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    registered = platform.register_release(release, archive)
    assert registered.id == "platform-agent-1"
    assert registered.name.startswith("coast-observer-r1-")
    assert registered.fileset_name == f"{registered.name}-ethos"
    assert registered.config_digest.startswith("sha256:")
    assert not any(method == "DELETE" for method, _ in requests)
    assert not any(method == "PUT" for method, _ in requests)


def test_platform_never_overwrites_a_conflicting_immutable_fileset() -> None:
    writes: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(409)
        if request.method == "GET" and request.url.path.endswith("/filesets/release-ethos"):
            return httpx.Response(
                200,
                json={
                    "custom_fields": {
                        "geonemo_definition_digest": "sha256:definition",
                        "geonemo_config_digest": "sha256:config",
                    }
                },
            )
        if request.method == "GET" and request.url.path.endswith("/files"):
            return httpx.Response(200, json={"data": [{"path": "agent.yaml", "size": 4}]})
        if request.method == "GET" and request.url.path.endswith("/-/agent.yaml"):
            return httpx.Response(200, content=b"evil")
        if request.method in {"PUT", "DELETE", "PATCH"}:
            writes.append(request.method)
            return httpx.Response(204)
        raise AssertionError(f"unexpected Platform request: {request.method} {request.url}")

    platform = SdkNeMoPlatformClient(
        "http://platform.invalid",
        inference_service=_InferenceFixture(),
        services_endpoint="http://services.invalid",
        otlp_endpoint="http://phoenix.invalid:4317",
        public_phoenix_endpoint="http://phoenix.invalid:6006",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(NeMoPlatformError, match="different package content"):
        platform._stage_immutable_fileset(
            "/apis/files/v2/workspaces/default/filesets",
            "release-ethos",
            {"agent.yaml": b"safe"},
            definition_digest="sha256:definition",
            config_digest="sha256:config",
        )
    assert writes == []


def test_late_registration_failure_cannot_clobber_completed_release() -> None:
    store = MemoryAgentStore()
    imported = store.create_import(
        admit_agent_root(_archive(), image_ref=IMAGE_REF, allowed_prefixes=(IMAGE_PREFIX,)),
        source_repository=None,
        source_revision=None,
        ci_provenance={},
    )
    release = store.commit_import(imported.id)
    completed = store.complete_release_registration(
        imported.id,
        release.id,
        workspace="default",
        platform_agent_id="platform-agent-1",
        platform_agent_name="coast-observer-r1-digest",
        platform_fileset_name="coast-observer-r1-digest-ethos",
        platform_config_digest="sha256:config",
    )
    after_late_failure = store.fail_release_registration(
        imported.id, release.id, "late concurrent failure"
    )
    assert after_late_failure == completed
    assert store.get_import(imported.id).status.value == "committed"


def test_commit_registration_failure_is_retryable_without_new_release() -> None:
    class FailingRegistration(_AcceptingLockedValidator):
        def register_release(self, release, agent_root):
            raise RuntimeError("registration unavailable")

    settings = Settings(
        _env_file=None,
        agent_allowed_image_prefixes=[IMAGE_PREFIX],
        gkb_projection_enabled=False,
    )
    store = MemoryAgentStore()
    runtime = SimpleNamespace(
        settings=settings,
        agent_store=store,
        agent_platform=FailingRegistration(),
    )
    app = create_app(settings=settings, runtime=runtime)  # type: ignore[arg-type]
    app.state.runtime = runtime
    imported = _request(
        app,
        "POST",
        "/v1/agent-imports",
        files={"agent_root": ("agent.tar.gz", _archive(), "application/gzip")},
        data={"image_ref": IMAGE_REF},
    ).json()
    failed = _request(app, "POST", f"/v1/agent-imports/{imported['id']}/commit")
    assert failed.status_code == 503
    assert failed.json() == {"detail": "private NeMo Platform registration failed"}
    assert store.get_import(imported["id"]).status.value == "registration_failed"
    release_id = store.get_import(imported["id"]).committed_release_id
    agent_id = store.get_release_by_id(release_id).agent_id
    registration = _request(
        app,
        "GET",
        f"/v1/agents/{agent_id}/releases/{release_id}/platform-registration",
    )
    assert registration.json()["error"] == "private NeMo Platform registration failed"
    assert "registration unavailable" not in registration.text

    runtime.agent_platform = LOCKED_VALIDATOR
    retried = _request(app, "POST", f"/v1/agent-imports/{imported['id']}/commit")
    assert retried.status_code == 200
    assert retried.json()["id"] == release_id
    assert store.get_release_by_id(release_id).platform_registration_status.value == "registered"


def test_definition_edit_creates_deployable_local_release_and_download() -> None:
    settings = Settings(
        _env_file=None,
        agent_allowed_image_prefixes=[IMAGE_PREFIX],
        agent_approved_model_ids=["vlm-default", "chat-default"],
        gkb_projection_enabled=False,
    )
    store = MemoryAgentStore()
    runtime = SimpleNamespace(
        settings=settings,
        agent_store=store,
        agent_platform=LOCKED_VALIDATOR,
    )
    imported = store.create_import(
        admit_agent_root(_archive(), image_ref=IMAGE_REF, allowed_prefixes=(IMAGE_PREFIX,)),
        source_repository="https://git.example.test/geonemo/agents",
        source_revision=REVISION,
        ci_provenance={"pipeline_id": "42"},
    )
    release = store.commit_import(imported.id)
    registration = LOCKED_VALIDATOR.register_release(release, store.release_archive(release.id))
    store.complete_release_registration(
        imported.id,
        release.id,
        workspace=registration.workspace,
        platform_agent_id=registration.id,
        platform_agent_name=registration.name,
        platform_fileset_name=registration.fileset_name,
        platform_config_digest=registration.config_digest,
    )
    agent = store.list_agents()[0]

    current = get_agent_definition(agent.id, runtime)  # type: ignore[arg-type]
    payload = SaveAgentDefinitionRequest.model_validate(
        {
            "description": "A locally customized coastal assistant.",
            "system_instructions": "Use only approved coastal imagery.",
            "task_instructions": "Summarize the evidence.",
            "model_id": "chat-default",
            "temperature": 0.25,
            "skills": ["./workspace/skills/geonemo-imagery-discovery"],
            "allowed_tools": ["catalog_search"],
            "timeout_seconds": 240,
            "max_turns": 12,
            "lifecycle": "active",
            "interaction_modes": ["chat"],
            "expected_definition_digest": current.definition_digest,
        }
    )
    preview = download_agent_definition(agent.id, payload, runtime)  # type: ignore[arg-type]
    assert len(store.list_releases(agent.id)) == 1
    assert preview.media_type == "application/yaml"
    assert "coast-observer-agent.yaml" in preview.headers["content-disposition"]
    assert b"# lifecycle: active" in preview.body
    exported = yaml.safe_load(preview.body)
    assert exported["description"] == "A locally customized coastal assistant."
    assert exported["default_harness"] == "deepagents"
    assert exported["models"]["default"]["api_key_env"] == "NVIDIA_API_KEY"

    saved = save_agent_definition(agent.id, payload, runtime)  # type: ignore[arg-type]
    assert saved.custom is True
    assert saved.release_id != release.id
    assert saved.definition_digest != release.definition_digest
    assert saved.model_id == "chat-default"
    assert saved.allowed_tools == ["catalog_search"]
    assert store.get_release(agent.id, saved.release_id).platform_registration_status.value == (
        "registered"
    )
    profile_only = payload.model_copy(
        update={
            "lifecycle": AgentLifecycle.DEPRECATED,
            "expected_definition_digest": saved.definition_digest,
        }
    )
    profile_saved = save_agent_definition(
        agent.id,
        profile_only,
        runtime,  # type: ignore[arg-type]
    )
    assert profile_saved.release_id == saved.release_id
    assert profile_saved.custom is True
    assert profile_saved.lifecycle == AgentLifecycle.DEPRECATED

    stale_payload = SaveAgentDefinitionRequest.model_validate(
        {
            "description": "A stale edit.",
            "system_instructions": "Stale.",
            "task_instructions": "",
            "model_id": "vlm-default",
            "temperature": 0,
            "skills": ["./workspace/skills/geonemo-imagery-discovery"],
            "allowed_tools": ["catalog_search"],
            "timeout_seconds": 240,
            "max_turns": 12,
            "lifecycle": "active",
            "interaction_modes": ["chat"],
            "expected_definition_digest": current.definition_digest,
        }
    )
    with pytest.raises(HTTPException, match="agent definition changed") as stale:
        save_agent_definition(agent.id, stale_payload, runtime)  # type: ignore[arg-type]
    assert stale.value.status_code == 409


def test_editor_options_scope_packaged_skills_and_only_approved_models() -> None:
    settings = Settings(
        _env_file=None,
        agent_allowed_image_prefixes=[IMAGE_PREFIX],
        agent_approved_model_ids=["chat-default"],
        gkb_projection_enabled=False,
    )
    store = MemoryAgentStore()
    runtime = SimpleNamespace(settings=settings, agent_store=store, agent_platform=LOCKED_VALIDATOR)

    def skill(name: str) -> bytes:
        return f"---\nname: {name}\ndescription: A packaged skill.\n---\n# Skill\n".encode()

    report = "./workspace/skills/geonemo-report-generation"
    imported = store.create_import(
        admit_agent_root(
            _archive(
                extra={
                    "workspace/skills/geonemo-report-generation/SKILL.md": skill(
                        "geonemo-report-generation"
                    ),
                    "workspace/skills/invalid-skill/SKILL.md": b"# Missing frontmatter\n",
                    "workspace/skills/nested/child/SKILL.md": skill("child"),
                }
            ),
            image_ref=IMAGE_REF,
            allowed_prefixes=(IMAGE_PREFIX,),
        ),
        source_repository=None,
        source_revision=None,
        ci_provenance={},
    )
    release = store.commit_import(imported.id)
    other_config = _config()
    other_config["name"] = "other-agent"
    other = store.create_import(
        admit_agent_root(
            _archive(
                config=other_config,
                extra={
                    "workspace/skills/other-only/SKILL.md": skill("other-only"),
                },
            ),
            image_ref=IMAGE_REF,
            allowed_prefixes=(IMAGE_PREFIX,),
        ),
        source_repository=None,
        source_revision=None,
        ci_provenance={},
    )
    store.commit_import(other.id)
    app = create_app(settings=settings, runtime=runtime)  # type: ignore[arg-type]
    app.state.runtime = runtime

    response = _request(app, "GET", f"/v1/agent-definitions/{release.agent_id}/editor-options")
    assert response.status_code == 200, response.text
    options = response.json()
    assert options["model_ids"] == []
    assert options["skills"] == ["./workspace/skills/geonemo-imagery-discovery", report]
    assert "gkb_search" in options["tools"]  # Supported, but not selected in the source.
    assert "render_report" in options["tools"]
    # No use case is configured, so only the agent service's own tools are offered; the
    # maritime use case's tools are tested with that part (reference/orchestration/maritime).
    assert "ship_analyze" not in options["tools"]
    assert "stage_raster" not in options["tools"]
    assert "execute" not in options["tools"]
    assert options["tool_skill_requirements"] == {"render_report": report}
    legacy = _request(app, "GET", "/v1/agent-definitions/editor-options")
    assert set(legacy.json()) == {"model_ids", "skills", "tools"}
    assert legacy.json()["model_ids"] == []
    missing = _request(app, "GET", "/v1/agent-definitions/missing/editor-options")
    assert missing.status_code == 404

    current = get_agent_definition(release.agent_id, runtime)  # type: ignore[arg-type]
    payload = {
        key: getattr(current, key)
        for key in SaveAgentDefinitionRequest.model_fields
        if key != "expected_definition_digest"
    }
    payload.update(
        expected_definition_digest=current.definition_digest,
        system_instructions="Use the selected packaged skills and approved tools.",
        model_id="chat-default",
        skills=[*current.skills, report],
        allowed_tools=["catalog_search", "render_report"],
    )
    saved = _request(app, "PUT", f"/v1/agent-definitions/{release.agent_id}", json=payload)
    assert saved.status_code == 200, saved.text
    assert saved.json()["skills"] == payload["skills"]
    assert saved.json()["allowed_tools"] == payload["allowed_tools"]
    assert saved.json()["model_id"] == "chat-default"


def test_editor_options_use_current_package_instead_of_historical_packages() -> None:
    store, agent, _release, _deployment = _healthy_store()
    settings = Settings(_env_file=None)
    runtime = SimpleNamespace(settings=settings, agent_store=store)
    imported = store.create_import(
        admit_agent_root(
            _archive(
                extra={
                    "workspace/skills/current-only/SKILL.md": (
                        b"---\nname: current-only\ndescription: Current package only.\n---\n"
                    ),
                }
            ),
            image_ref=IMAGE_REF,
            allowed_prefixes=(IMAGE_PREFIX,),
        ),
        source_repository=None,
        source_revision=None,
        ci_provenance={},
    )
    store.commit_import(imported.id)
    app = create_app(settings=settings, runtime=runtime)  # type: ignore[arg-type]
    app.state.runtime = runtime
    response = _request(app, "GET", f"/v1/agent-definitions/{agent.id}/editor-options")
    assert "./workspace/skills/current-only" in response.json()["skills"]
    # A subsequent release drops that unused package. It must disappear from options.
    config = _config()
    config["description"] = "A newer package without the unused skill."
    newest = store.create_import(
        admit_agent_root(
            _archive(config=config), image_ref=IMAGE_REF, allowed_prefixes=(IMAGE_PREFIX,)
        ),
        source_repository=None,
        source_revision=None,
        ci_provenance={},
    )
    store.commit_import(newest.id)
    response = _request(app, "GET", f"/v1/agent-definitions/{agent.id}/editor-options")
    assert response.json()["skills"] == ["./workspace/skills/geonemo-imagery-discovery"]


@pytest.mark.parametrize("deployment_id", [None, "another-deployment"])
def test_platform_refuses_to_adopt_unverifiable_or_mismatched_session(
    deployment_id: str | None,
) -> None:
    _store, _agent, _release, deployment = _healthy_store()
    deployment = deployment.model_copy(update={"platform_deployment_id": "platform-id"})

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(409)
        return httpx.Response(
            200,
            json={
                "id": "existing-session",
                "name": "conversation-conversationid",
                "deployment_id": deployment_id,
            },
        )

    platform = SdkNeMoPlatformClient(
        "http://platform.invalid",
        inference_service=_InferenceFixture(),
        services_endpoint="http://services.invalid",
        otlp_endpoint="http://phoenix.invalid:4317",
        public_phoenix_endpoint="http://phoenix.invalid:6006",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(NeMoPlatformError, match="deployment cannot be verified"):
        platform.ensure_session(deployment, conversation_id="conversation-id")


def test_platform_adopts_only_exact_deterministic_session_and_closes_idempotently() -> None:
    _store, _agent, _release, deployment = _healthy_store()
    deployment = deployment.model_copy(update={"platform_deployment_id": "platform-id"})
    requests: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append((request.method, request.url.path))
        if request.url.path.endswith("/sessions"):
            return httpx.Response(409)
        if request.method == "GET":
            return httpx.Response(
                200,
                json={
                    "id": "existing-session",
                    "name": "conversation-conversationid",
                    "deployment_id": "platform-id",
                },
            )
        return httpx.Response(404)

    platform = SdkNeMoPlatformClient(
        "http://platform.invalid",
        inference_service=_InferenceFixture(),
        services_endpoint="http://services.invalid",
        otlp_endpoint="http://phoenix.invalid:4317",
        public_phoenix_endpoint="http://phoenix.invalid:6006",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    session = platform.ensure_session(deployment, conversation_id="conversation-id")
    assert session == PlatformSession(id="existing-session", name="conversation-conversationid")
    platform.close_session(session.name)
    assert requests[-1] == (
        "POST",
        "/apis/agents/v2/workspaces/default/sessions/conversation-conversationid/close",
    )


def test_http_persistent_session_lifecycle_hides_private_identity_and_is_idempotent() -> None:
    settings = Settings(_env_file=None, gkb_projection_enabled=False)
    store, agent, _release, deployment = _healthy_store()
    closed: list[str] = []

    class FakePlatform:
        def ensure_session(self, _deployment, *, conversation_id):
            return PlatformSession(id="private-session-id", name=f"conversation-{conversation_id}")

        def close_session(self, session_name):
            closed.append(session_name)

    runtime = SimpleNamespace(
        settings=settings,
        agent_store=store,
        agent_platform=FakePlatform(),
    )
    app = create_app(settings=settings, runtime=runtime)  # type: ignore[arg-type]
    app.state.runtime = runtime
    created = _request(
        app,
        "POST",
        "/v1/conversations",
        json={
            "agent_id": agent.id,
            "deployment_id": deployment.id,
            "project_id": "coast-project",
        },
    )
    assert created.status_code == 201
    conversation_id = created.json()["id"]
    assert "platform_session_id" not in created.json()

    session = _request(app, "GET", f"/v1/conversations/{conversation_id}/session")
    assert session.status_code == 200
    assert session.json()["status"] == "ready"
    assert set(session.json()) == {
        "conversation_id",
        "status",
        "error",
        "created_at",
        "closed_at",
    }

    first = _request(
        app,
        "POST",
        f"/v1/conversations/{conversation_id}/turns",
        headers={"Idempotency-Key": "turn-1"},
        json={"message": "inspect"},
    )
    replay = _request(
        app,
        "POST",
        f"/v1/conversations/{conversation_id}/turns",
        headers={"Idempotency-Key": "turn-1"},
        json={"message": "inspect"},
    )
    assert replay.json()["run"]["id"] == first.json()["run"]["id"]
    conflict = _request(
        app,
        "POST",
        f"/v1/conversations/{conversation_id}/turns",
        headers={"Idempotency-Key": "turn-1"},
        json={"message": "different"},
    )
    assert conflict.status_code == 409
    assert _request(app, "POST", f"/v1/conversations/{conversation_id}/close").status_code == 409
    assert _request(app, "POST", f"/v1/runs/{first.json()['run']['id']}/cancel").status_code == 200

    close = _request(app, "POST", f"/v1/conversations/{conversation_id}/close")
    repeated_close = _request(app, "POST", f"/v1/conversations/{conversation_id}/close")
    assert close.status_code == repeated_close.status_code == 200
    assert close.json()["id"] == repeated_close.json()["id"]
    assert len(closed) == 1
    assert store.get_conversation(conversation_id).session_status.value == "closed"


def test_http_turn_rejects_and_persists_terminal_platform_deployment() -> None:
    settings = Settings(_env_file=None, gkb_projection_enabled=False)
    store, agent, _release, deployment = _healthy_store()
    conversation = store.create_conversation(
        agent_id=agent.id,
        deployment_id=deployment.id,
        project_id="coast-project",
        title=None,
    )

    class FailedPlatform:
        def deployment_state(self, _deployment):
            return PlatformDeploymentState(status="failed", detail="GPU lease recovery failed")

    runtime = SimpleNamespace(
        settings=settings,
        agent_store=store,
        agent_platform=FailedPlatform(),
    )
    app = create_app(settings=settings, runtime=runtime)  # type: ignore[arg-type]
    app.state.runtime = runtime

    response = _request(
        app,
        "POST",
        f"/v1/conversations/{conversation.id}/turns",
        headers={"Idempotency-Key": "terminal-platform-deployment"},
        json={"message": "inspect"},
    )

    assert response.status_code == 409
    assert response.json() == {"detail": "agent deployment is not routable"}
    stored = store.get_deployment(deployment.id)
    assert stored.status == DeploymentStatus.FAILED
    assert "GPU lease recovery failed" in (stored.error or "")
    assert not store.runs


def test_session_endpoint_redacts_private_failure_and_rejects_invalid_idempotency_key() -> None:
    settings = Settings(_env_file=None, gkb_projection_enabled=False)
    store, agent, _release, deployment = _healthy_store()

    class FailingPlatform:
        def ensure_session(self, _deployment, *, conversation_id):
            del conversation_id
            raise NeMoPlatformError("token=private-secret session=private-id")

    runtime = SimpleNamespace(
        settings=settings,
        agent_store=store,
        agent_platform=FailingPlatform(),
    )
    app = create_app(settings=settings, runtime=runtime)  # type: ignore[arg-type]
    app.state.runtime = runtime
    created = _request(
        app,
        "POST",
        "/v1/conversations",
        json={
            "agent_id": agent.id,
            "deployment_id": deployment.id,
            "project_id": "coast-project",
        },
    )
    conversation_id = created.json()["id"]
    session = _request(app, "GET", f"/v1/conversations/{conversation_id}/session")
    assert session.json()["error"] == "session_provisioning_failed"
    assert "private" not in session.text
    invalid = _request(
        app,
        "POST",
        f"/v1/conversations/{conversation_id}/turns",
        headers={"Idempotency-Key": " padded "},
        json={"message": "inspect"},
    )
    assert invalid.status_code == 422


def test_disposable_bff_instance_reuses_session_across_restart_failure_and_close() -> None:
    """Exercise three lifecycle passes against a deterministic Platform test backend."""

    settings = Settings(_env_file=None, gkb_projection_enabled=False)
    store, agent, _release, deployment = _healthy_store()

    class FakePlatformBackend:
        def __init__(self) -> None:
            self.sessions: dict[str, PlatformSession] = {}
            self.invocations: list[tuple[str, str]] = []
            self.fail_next = False
            self.closed: list[str] = []

        def ensure_session(self, _deployment, *, conversation_id):
            return self.sessions.setdefault(
                conversation_id,
                PlatformSession(
                    id=f"session-{conversation_id}", name=f"conversation-{conversation_id}"
                ),
            )

        def invoke(
            self,
            _deployment,
            messages,
            *,
            run_id,
            session_id,
            session_name,
            cancelled,
        ):
            del run_id
            assert not cancelled()
            assert session_id in {session.id for session in self.sessions.values()}
            self.invocations.append((session_name, messages[-1].content))
            if self.fail_next:
                self.fail_next = False
                raise NeMoPlatformError("deterministic gateway disconnect")
            return PlatformInvocation(
                content=f"answer:{messages[-1].content}",
                session_id=session_id,
                trace_id=f"trace-{len(self.invocations)}",
                trace_url=f"http://phoenix.invalid/trace-{len(self.invocations)}",
            )

        def close_session(self, session_name):
            self.closed.append(session_name)

    platform = FakePlatformBackend()
    runtime = SimpleNamespace(settings=settings, agent_store=store, agent_platform=platform)

    def new_bff():
        instance = create_app(settings=settings, runtime=runtime)  # type: ignore[arg-type]
        instance.state.runtime = runtime
        return instance

    # Pass 1: create and complete the first turn on the provisioned session.
    app = new_bff()
    created = _request(
        app,
        "POST",
        "/v1/conversations",
        json={
            "agent_id": agent.id,
            "deployment_id": deployment.id,
            "project_id": "coast-project",
        },
    )
    conversation_id = created.json()["id"]
    first = _request(
        app,
        "POST",
        f"/v1/conversations/{conversation_id}/turns",
        headers={"Idempotency-Key": "pass-1"},
        json={"message": "first"},
    )
    assert first.status_code == 202
    assert AgentController(store, platform).process_once()["runs"] == 1

    # Pass 2: reconstruct the BFF and complete another turn without a new session.
    app = new_bff()
    second = _request(
        app,
        "POST",
        f"/v1/conversations/{conversation_id}/turns",
        headers={"Idempotency-Key": "pass-2"},
        json={"message": "second"},
    )
    assert second.status_code == 202
    assert AgentController(store, platform).process_once()["runs"] == 1
    assert len(platform.sessions) == 1
    assert [message for _session, message in platform.invocations] == ["first", "second"]

    # Pass 3: a gateway disconnect fails only that turn; the session remains closable.
    platform.fail_next = True
    failed = _request(
        app,
        "POST",
        f"/v1/conversations/{conversation_id}/turns",
        headers={"Idempotency-Key": "pass-3"},
        json={"message": "disconnect"},
    )
    assert failed.status_code == 202
    assert AgentController(store, platform).process_once()["failures"] == 1
    assert store.get_conversation(conversation_id).session_status.value == "ready"
    closed = _request(app, "POST", f"/v1/conversations/{conversation_id}/close")
    assert closed.status_code == 200
    assert platform.closed == [f"conversation-{conversation_id}"]


@pytest.mark.parametrize("lifetime", [{}, {"ttl_seconds": 28_800}, {"ttl_seconds": None}])
def test_import_commit_deploy_converse_and_replay_events_over_http(lifetime) -> None:
    settings = Settings(
        _env_file=None,
        agent_allowed_image_prefixes=[IMAGE_PREFIX],
        gkb_projection_enabled=False,
    )
    store = MemoryAgentStore()
    runtime = SimpleNamespace(
        settings=settings,
        agent_store=store,
        agent_platform=LOCKED_VALIDATOR,
    )
    app = create_app(settings=settings, runtime=runtime)  # type: ignore[arg-type]
    app.state.runtime = runtime

    upload = {
        "agent_root": ("coast-observer.tar.gz", _archive(), "application/gzip"),
    }
    form = {
        "image_ref": IMAGE_REF,
        "source_repository": "https://git.example.test/geonemo/agents",
        "source_revision": "c" * 40,
        "ci_provenance": json.dumps({"pipeline_id": "42"}),
    }
    imported = _request(app, "POST", "/v1/agent-imports", files=upload, data=form)
    assert imported.status_code == 201, imported.text
    import_record = imported.json()
    assert import_record["status"] == "ready"
    assert import_record["allowed_tools"] == ["catalog_extent", "catalog_search"]

    repeated = _request(app, "POST", "/v1/agent-imports", files=upload, data=form)
    assert repeated.json()["id"] == import_record["id"]
    committed = _request(app, "POST", f"/v1/agent-imports/{import_record['id']}/commit")
    assert committed.status_code == 200
    release = committed.json()
    committed_again = _request(app, "POST", f"/v1/agent-imports/{import_record['id']}/commit")
    assert committed_again.json()["id"] == release["id"]

    agents = _request(app, "GET", "/v1/agents").json()["items"]
    assert [agent["name"] for agent in agents] == ["coast-observer"]
    agent_id = agents[0]["id"]
    registration = _request(
        app,
        "GET",
        f"/v1/agents/{agent_id}/releases/{release['id']}/platform-registration",
    )
    assert registration.status_code == 200
    assert registration.json()["status"] == "registered"
    assert registration.json()["agent_name"].startswith("coast-observer-r1-")
    deployment_response = _request(
        app,
        "POST",
        f"/v1/agents/{agent_id}/deployments",
        json={
            "release_id": release["id"],
            "channel": "candidate",
            **lifetime,
            "project_id": "coast-project",
            "collections": ["coast-most-recent"],
        },
    )
    assert deployment_response.status_code == 202, deployment_response.text
    deployment_record = deployment_response.json()
    if lifetime.get("ttl_seconds", 28_800) is None:
        assert deployment_record["expires_at"] is None
    else:
        expires_at = datetime.fromisoformat(deployment_record["expires_at"])
        created_at = datetime.fromisoformat(deployment_record["created_at"])
        assert (expires_at - created_at).total_seconds() == 28_800
    deployment_id = deployment_record["id"]
    store.update_deployment(deployment_id, status=DeploymentStatus.HEALTHY)

    conversation = _request(
        app,
        "POST",
        "/v1/conversations",
        json={
            "agent_id": agent_id,
            "deployment_id": deployment_id,
            "project_id": "coast-project",
            "title": "Coast review",
        },
    )
    assert conversation.status_code == 201
    run = _request(
        app,
        "POST",
        f"/v1/conversations/{conversation.json()['id']}/runs",
        json={"message": "Find recent imagery."},
    )
    assert run.status_code == 202
    run_id = run.json()["run"]["id"]
    events = _request(app, "GET", f"/v1/runs/{run_id}/events")
    assert events.status_code == 200
    assert events.headers["content-type"].startswith("text/event-stream")
    assert "event: run.queued" in events.text
    assert "id: 1" in events.text


def test_ag_ui_adapter_replays_durable_text_and_uses_client_run_id_for_idempotency() -> None:
    settings = Settings(_env_file=None, gkb_projection_enabled=False)
    store, agent, _release, deployment = _healthy_store()
    conversation = store.create_conversation(
        agent_id=agent.id,
        deployment_id=deployment.id,
        project_id="coast-project",
        title=None,
    )
    reference = MessageReference(
        kind=MessageReferenceKind.CATALOG_RECORD,
        reference_id="scene-123",
        collection="coast-most-recent",
    )
    durable = store.create_run(
        conversation.id,
        "new question",
        references=[reference],
        idempotency_key="client-run-1",
    )
    assert store.claim_run().id == durable.id
    store.append_run_event(durable.id, "assistant.delta", {"delta": "three "})
    store.append_run_event(durable.id, "private.provider.payload", {"secret": "do-not-send"})
    store.append_run_event(durable.id, "assistant.delta", {"delta": "images"})
    store.complete_run(
        durable.id,
        content="three images",
        platform_session_id="private-session",
        trace_id="private-trace",
        trace_url="http://private.invalid/trace",
    )
    runtime = SimpleNamespace(
        settings=settings,
        agent_store=store,
        agent_platform=LOCKED_VALIDATOR,
        catalog_for_collection=lambda _collection: SimpleNamespace(
            get_records=lambda _ids: [object()]
        ),
    )

    response = _ag_ui_request(
        {
            "threadId": conversation.id,
            "runId": "client-run-1",
            "messages": [
                {"id": "old", "role": "user", "content": "old question"},
                {"id": "answer", "role": "assistant", "content": "old answer"},
                {"id": "new", "role": "user", "content": "new question"},
            ],
            "state": {},
            "tools": [],
            "context": [],
            "forwardedProps": {
                "references": [
                    {
                        "type": "catalog_record",
                        "id": "scene-123",
                        "collection": "coast-most-recent",
                    }
                ]
            },
        },
        conversation.id,
        runtime,
    )

    events = [
        json.loads(line.removeprefix("data: "))
        for line in response.splitlines()
        if line.startswith("data: ")
    ]
    assert [event["type"] for event in events] == [
        "RUN_STARTED",
        "TEXT_MESSAGE_START",
        "TEXT_MESSAGE_CONTENT",
        "TEXT_MESSAGE_CONTENT",
        "TEXT_MESSAGE_END",
        "RUN_FINISHED",
    ]
    assert [event["delta"] for event in events if event["type"] == "TEXT_MESSAGE_CONTENT"] == [
        "three ",
        "images",
    ]
    assert events[0] == {
        "type": "RUN_STARTED",
        "threadId": conversation.id,
        "runId": "client-run-1",
    }
    assert events[-1] == {
        "type": "RUN_FINISHED",
        "threadId": conversation.id,
        "runId": "client-run-1",
    }
    assert "secret" not in response
    assert "private" not in response
    assert len(store.runs) == 1


def test_ag_ui_adapter_rejects_thread_mismatch_and_redacts_terminal_failure() -> None:
    settings = Settings(_env_file=None, gkb_projection_enabled=False)
    store, agent, _release, deployment = _healthy_store()
    conversation = store.create_conversation(
        agent_id=agent.id,
        deployment_id=deployment.id,
        project_id="coast-project",
        title=None,
    )
    runtime = SimpleNamespace(
        settings=settings,
        agent_store=store,
        agent_platform=LOCKED_VALIDATOR,
    )
    body = {
        "threadId": "another-conversation",
        "runId": "client-run-failed",
        "messages": [{"role": "user", "content": "question"}],
    }

    async def mismatch() -> None:
        await run_ag_ui_turn(
            conversation.id,
            AgUiRunRequest.model_validate(body),
            SimpleNamespace(),  # type: ignore[arg-type]
            runtime,  # type: ignore[arg-type]
        )

    with pytest.raises(HTTPException, match="threadId must match") as exc_info:
        anyio.run(mismatch)
    assert exc_info.value.status_code == 422
    assert not store.runs

    durable = store.create_run(
        conversation.id,
        "question",
        idempotency_key="client-run-failed",
    )
    store.fail_run(durable.id, "ProviderError: token=private-secret raw-prompt=classified")
    body["threadId"] = conversation.id
    failed = _ag_ui_request(body, conversation.id, runtime)
    assert '"type":"RUN_ERROR"' in failed
    assert '"code":"run_failed"' in failed
    assert "private-secret" not in failed
    assert "raw-prompt" not in failed


def test_ag_ui_adapter_detaches_without_cancelling_authoritative_run() -> None:
    settings = Settings(_env_file=None, gkb_projection_enabled=False)
    store, agent, _release, deployment = _healthy_store()
    conversation = store.create_conversation(
        agent_id=agent.id,
        deployment_id=deployment.id,
        project_id="coast-project",
        title=None,
    )
    runtime = SimpleNamespace(
        settings=settings,
        agent_store=store,
        agent_platform=LOCKED_VALIDATOR,
    )

    class DisconnectedRequest:
        async def is_disconnected(self) -> bool:
            return True

    async def send() -> None:
        response = await run_ag_ui_turn(
            conversation.id,
            AgUiRunRequest.model_validate(
                {
                    "threadId": conversation.id,
                    "runId": "client-run-disconnected",
                    "messages": [{"role": "user", "content": "question"}],
                }
            ),
            DisconnectedRequest(),  # type: ignore[arg-type]
            runtime,  # type: ignore[arg-type]
        )
        assert response.headers["x-geonemo-run-id"]
        _ = [chunk async for chunk in response.body_iterator]

    anyio.run(send)
    run = next(iter(store.runs.values()))
    assert run.status == RunStatus.QUEUED
    assert run.cancel_requested is False


def test_profile_sync_archives_without_deleting_history_and_stops_deployment() -> None:
    store, agent, release, deployment = _healthy_store()
    synchronized_at = datetime.now(UTC)

    profiles = store.sync_agent_profiles(
        [
            {
                "name": agent.name,
                "lifecycle": "archived",
                "interaction_modes": [],
            }
        ],
        source_revision="d" * 40,
        synchronized_at=synchronized_at,
    )

    assert profiles[0].lifecycle == AgentLifecycle.ARCHIVED
    assert profiles[0].interaction_modes == []
    assert profiles[0].source_revision == "d" * 40
    assert profiles[0].source_synchronized_at == synchronized_at
    assert store.get_deployment(deployment.id).status == DeploymentStatus.STOPPING
    assert store.get_release(agent.id, release.id).id == release.id
    assert any("archived" in row.message for row in store.deployment_logs(deployment.id))


def test_controller_streams_batched_deltas_and_renders_reference_envelope() -> None:
    store, agent, _release, deployment = _healthy_store()
    conversation = store.create_conversation(
        agent_id=agent.id,
        deployment_id=deployment.id,
        project_id="coast-project",
        title=None,
    )
    reference = MessageReference(
        kind=MessageReferenceKind.CATALOG_RECORD,
        reference_id="scene-123",
        collection="coast-most-recent",
        label="Recent scene",
    )
    run = store.create_run(conversation.id, "inspect", references=[reference])
    received: list[str] = []

    class StreamingPlatform:
        def ensure_session(self, _deployment, *, conversation_id):
            return PlatformSession(id="session-1", name=f"session-{conversation_id}")

        def invoke(self, _deployment, messages, *, on_delta, **_kwargs):
            received.extend(message.content for message in messages)
            on_delta("partial ")
            on_delta("answer")
            return PlatformInvocation(
                content="partial answer",
                session_id="session-1",
                trace_id="trace-1",
                trace_url="http://phoenix.invalid/trace-1",
            )

    assert AgentController(store, StreamingPlatform()).process_once() == {
        "deployments": 0,
        "runs": 1,
        "failures": 0,
    }
    assert '<geonemo-references schema="1">' in received[0]
    assert '"id":"scene-123"' in received[0]
    deltas = [event for event in store.run_events(run.id) if event.event == "assistant.delta"]
    assert [event.data["delta"] for event in deltas] == ["partial answer"]
    messages = store.conversation_messages(conversation.id)
    assert messages[0].references == [reference]
    assert messages[-1].content == "partial answer"
    assert messages[-1].references == []


@pytest.mark.parametrize(
    "run_id",
    [
        "3bde1876-8d53-4fee-beea-3091d2d313c9",
        "legacy-run-id",
        "00000000-0000-0000-0000-000000000000",
    ],
)
def test_hosted_runtime_body_uuid_matches_retained_trace(run_id, monkeypatch):
    import uuid

    _store, _agent, _release, deployment = _healthy_store()
    deployment = deployment.model_copy(
        update={
            "platform_deployment_id": "platform-id",
            "platform_deployment_name": "platform-name",
        }
    )
    requests = []

    def handler(request):
        if request.url.path.endswith("/sessions"):
            payload = json.loads(request.content)
            return httpx.Response(201, json={"id": "session-id", "name": payload["name"]})
        if request.url.path.endswith("/chat/completions"):
            body = json.loads(request.content)
            request_uuid = uuid.UUID(body["request_id"])
            assert "traceparent" not in request.headers  # Legacy calls have no actual root.
            requests.append(request_uuid)
            return httpx.Response(
                200, text='data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n\n'
            )
        return httpx.Response(204)

    platform = SdkNeMoPlatformClient(
        "http://platform.invalid",
        inference_service=_InferenceFixture(),
        services_endpoint="http://services.invalid",
        otlp_endpoint="http://phoenix.invalid:4317",
        public_phoenix_endpoint="http://phoenix.invalid:6006",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    # Resolve only after successful streaming/session teardown, using a distinct
    # private request that cannot forward Platform bearer credentials.
    platform.phoenix_endpoint = "http://phoenix.private:6006"
    lookups = []

    def project_lookup(url, **kwargs):
        assert url == "http://phoenix.private:6006/v1/projects/default"
        assert kwargs == {"timeout": 2}
        lookups.append(url)
        return httpx.Response(
            200,
            request=httpx.Request("GET", url),
            json={
                "data": {"id": "UHJvamVjdDox", "name": "default"},
            },
        )

    monkeypatch.setattr(httpx, "get", project_lookup)
    first = platform.invoke(deployment, [], run_id=run_id)
    second = platform.invoke(deployment, [], run_id=run_id)
    assert first.trace_id == second.trace_id == requests[0].hex == requests[1].hex
    assert first.trace_id != "0" * 32
    assert first.content == second.content == "ok"
    assert len(lookups) == 2
    assert first.trace_url == (
        f"http://phoenix.invalid:6006/projects/UHJvamVjdDox/traces/{first.trace_id}"
    )
    monkeypatch.setattr(
        httpx,
        "get",
        lambda *args, **kwargs: httpx.Response(
            503, request=httpx.Request("GET", "http://phoenix.private:6006")
        ),
    )
    unavailable = platform.invoke(deployment, [], run_id=run_id)
    assert unavailable.content == "ok"
    assert unavailable.trace_url is None
    if run_id.startswith("3bde"):
        assert first.trace_id == uuid.UUID(run_id).hex


def test_hosted_runtime_binds_grpc_even_if_definition_omits_protocol():
    _store, _agent, release, _deployment = _healthy_store()
    release.config["telemetry"]["opentelemetry"]["endpoints"][0].pop("transport", None)
    platform = SdkNeMoPlatformClient(
        "http://platform.invalid",
        inference_service=_InferenceFixture(),
        services_endpoint="http://services.invalid",
        otlp_endpoint="http://phoenix.invalid:4317",
        public_phoenix_endpoint="http://phoenix.invalid:6006",
        client=httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(500))),
    )
    projected = yaml.safe_load(platform._render_config(release))
    endpoint = projected["telemetry"]["opentelemetry"]["endpoints"][0]
    assert endpoint["endpoint"] == "http://phoenix.invalid:4317"
    assert endpoint["transport"] == "grpc"
    assert "transport" not in release.config["telemetry"]["opentelemetry"]["endpoints"][0]


@pytest.mark.parametrize("transport_failure", [True, False])
def test_failed_hosted_stream_retains_known_trace_identity(transport_failure):
    import uuid

    _store, _agent, _release, deployment = _healthy_store()
    deployment = deployment.model_copy(
        update={
            "platform_deployment_id": "platform-id",
            "platform_deployment_name": "platform-name",
        }
    )
    run_id = "3bde1876-8d53-4fee-beea-3091d2d313c9"

    def handler(request):
        if request.url.path.endswith("/sessions"):
            payload = json.loads(request.content)
            return httpx.Response(201, json={"id": "session-id", "name": payload["name"]})
        if request.url.path.endswith("/chat/completions"):
            assert json.loads(request.content)["request_id"] == run_id
            if transport_failure:
                raise httpx.ReadTimeout("private Authorization token=do-not-show")
            return httpx.Response(200, text="data: [DONE]\n\n")
        return httpx.Response(204)

    platform = SdkNeMoPlatformClient(
        "http://platform.invalid",
        inference_service=_InferenceFixture(),
        services_endpoint="http://services.invalid",
        otlp_endpoint="http://phoenix.invalid:4317",
        public_phoenix_endpoint="http://phoenix.invalid:6006",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(NeMoPlatformInvocationError) as raised:
        platform.invoke(deployment, [], run_id=run_id)
    assert raised.value.trace_id == uuid.UUID(run_id).hex
    assert raised.value.trace_url is None
    assert "do-not-show" not in str(raised.value)


def test_hosted_runtime_project_overrides_definition_resource_binding():
    _store, _agent, release, _deployment = _healthy_store()
    original = {"openinference.project.name": "definition-project", "fixture": "retained"}
    release.config["telemetry"]["opentelemetry"]["endpoints"][0]["resource_attributes"] = (
        original.copy()
    )
    platform = SdkNeMoPlatformClient(
        "http://platform.invalid",
        inference_service=_InferenceFixture(),
        services_endpoint="http://services.invalid",
        otlp_endpoint="http://phoenix.invalid:4317",
        public_phoenix_endpoint="http://phoenix.invalid:6006",
        phoenix_project="host-project",
        client=httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(500))),
    )
    projected = yaml.safe_load(platform._render_config(release))
    attributes = projected["telemetry"]["opentelemetry"]["endpoints"][0]["resource_attributes"]
    assert attributes == {"openinference.project.name": "host-project", "fixture": "retained"}
    assert release.config["telemetry"]["opentelemetry"]["endpoints"][0]["resource_attributes"] == (
        original
    )


def test_platform_stream_carries_the_run_uuid_used_by_relay_and_persisted_trace() -> None:
    _store, _agent, _release, deployment = _healthy_store()
    deployment = deployment.model_copy(
        update={"platform_deployment_id": "private-id", "platform_deployment_name": "private-name"}
    )
    run_id = "3bde1876-8d53-4fee-beea-3091d2d313c9"
    trace_id = run_id.replace("-", "")

    def handler(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content) == {"messages": [], "stream": True, "request_id": run_id}
        assert request.headers["X-Correlation-ID"] == run_id
        assert "traceparent" not in request.headers  # Request UUID correlation remains valid.
        return httpx.Response(
            200, text='data: {"choices":[{"delta":{"content":"verified"}}]}\n\ndata: [DONE]\n\n'
        )

    platform = SdkNeMoPlatformClient(
        "http://platform.invalid",
        services_endpoint="http://services.invalid",
        otlp_endpoint="http://phoenix.invalid:4317",
        public_phoenix_endpoint="http://phoenix.invalid:6006",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    invoked = platform.invoke(deployment, [], run_id=run_id, session_id="existing-session")
    assert invoked.trace_id == trace_id
    assert invoked.content == "verified"


def test_periodic_recovery_preserves_provisioning_and_terminal_results() -> None:
    store, agent, release, healthy = _healthy_store()
    conversation = store.create_conversation(
        agent_id=agent.id, deployment_id=healthy.id, project_id="coast-project", title=None
    )
    run = store.create_run(conversation.id, "active")
    pending = store.create_deployment(
        agent_id=agent.id,
        release_id=release.id,
        channel="candidate",
        project_id="coast-project",
        collections=["coast-most-recent"],
        ttl_seconds=28_800,
    )
    store.claim_deployment()
    with store.owned_run() as owned:
        assert owned.id == run.id
        assert store.recover_interrupted_work(recover_deployments=False) == {
            "runs": 0,
            "deployments": 0,
        }
    assert store.recover_interrupted_work(recover_deployments=False) == {
        "runs": 1,
        "deployments": 0,
    }
    assert store.get_deployment(pending.id).status.value == "deploying"
    before = store.get_run(run.id)
    assert store.fail_run(run.id, "late provider failure") == before
    assert store.cancel_running_run(run.id) == before
    assert store.get_run(run.id).error == "worker_interrupted"


def test_deployment_omits_only_skill_evaluation_fixtures_without_changing_archive():
    import io
    import tarfile

    from geonemo_services.agents.platform import SdkNeMoPlatformClient

    files = {
        "agent.yaml": b"config_format: nemo-agents-spec-v1\n",
        "workspace/skills/scene/SKILL.md": b"Runtime procedure",
        "workspace/skills/scene/references/contract.md": b"Required reference",
        "workspace/skills/scene/scripts/runtime.py": b"print('runtime')",
        "workspace/skills/scene/scripts/runtime.py.lock": b"frozen dependencies",
        "workspace/skills/scene/evals/scenarios.json": b"x" * 200000,
        "src/geonemo_agents/bridge.py": b"runtime bridge",
        "custom/evals/needed.txt": b"Not a skill evaluation fixture",
    }
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name, body in files.items():
            member = tarfile.TarInfo(name)
            member.size = len(body)
            archive.addfile(member, io.BytesIO(body))
    payload = buffer.getvalue()
    assert SdkNeMoPlatformClient._archive_files(payload) == files
    delivered = SdkNeMoPlatformClient._deployment_files(payload)
    assert delivered == {
        name: body
        for name, body in files.items()
        if name != "workspace/skills/scene/evals/scenarios.json"
    }
    assert SdkNeMoPlatformClient._archive_files(payload) == files

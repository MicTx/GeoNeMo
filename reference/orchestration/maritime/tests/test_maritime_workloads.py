# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The maritime tools' workloads behave as they did when the agent service named them.

The agent service names no maritime tool. This use case's tool-requirements.yaml says
which tool needs image input (``vision_tools``), which tools are retired
(``retired_tools``) and which toolkit routes its tools call (``route_grants``); the
maritime pack names the tools for its own routes and reports the state of its runs. These
tests configure both and check the admissions, grants and refusals the service had before.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from starlette.requests import Request

from geonemo.core import parts
from geonemo.core.access.security import SCOPES, Principal
from geonemo.core.config import Settings
from geonemo.reference.orchestration.agent_service.api.agents import _require_inference_inputs
from geonemo.reference.orchestration.agent_service.execution_operations import (
    ExecutionOperations,
)
from geonemo.reference.orchestration.agent_service.models import DeploymentStatus
from geonemo.reference.orchestration.agent_service.platform import SdkNeMoPlatformClient
from geonemo.reference.orchestration.agent_service.store import (
    AgentConflictError,
    MemoryAgentStore,
)
from geonemo.reference.orchestration.agent_service.tool_requirements import (
    AGENT_SERVICE,
    load_tool_requirements,
)
from test_agent_hosting import (
    IMAGE_PREFIX,
    IMAGE_REF,
    LOCKED_VALIDATOR,
    _archive,
    _config,
    _healthy_store,
    admit_agent_root,
)
from test_agent_private_access import (  # noqa: F401 - system is the fixture
    _workload,
    agents,
    system,
)

ROOT = Path(__file__).resolve().parents[1]
AGENT_SERVICE_ROOT = ROOT.parent / "agent-service"
MARITIME = load_tool_requirements((ROOT,))
MARITIME_PART = "geonemo.packs.maritime.vessel_detection.part"
OWN_TOOLS = sorted(MARITIME.tools - AGENT_SERVICE.tools)


def test_the_agent_service_names_no_maritime_tool():
    pattern = re.compile(r"\b(" + "|".join(OWN_TOOLS) + r")\b")
    found = [
        f"{path.relative_to(AGENT_SERVICE_ROOT)}:{number}"
        for path in sorted(AGENT_SERVICE_ROOT.rglob("*"))
        if path.is_file()
        and path.suffix in {".py", ".md", ".yaml", ".yml", ".json", ".toml", ".sql"}
        and not {"tests", "__pycache__"} & set(path.relative_to(AGENT_SERVICE_ROOT).parts)
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if pattern.search(line)
    ]
    assert found == []


# --- Image input: ship_analyze sends images to the deployment's model itself.


def test_ship_analyze_needs_a_model_that_accepts_images():
    assert MARITIME.vision_tools == {"ship_analyze"}
    binding = {"capabilities": {"images": False}}
    _require_inference_inputs(binding, ["catalog_search", "stage_raster"], MARITIME)
    with pytest.raises(HTTPException) as refused:
        _require_inference_inputs(binding, ["catalog_search", "ship_analyze"], MARITIME)
    assert refused.value.status_code == 422
    assert refused.value.detail == "gateway does not support required inputs: images"


@pytest.mark.parametrize("tools", [["catalog_search"], ["catalog_search", "ship_analyze"]])
def test_ship_analyze_gets_the_models_endpoint_and_key(tools):
    _, _, release, deployment = _healthy_store()
    release = release.model_copy(update={"allowed_tools": tools})
    vision = "ship_analyze" in tools
    platform = object.__new__(SdkNeMoPlatformClient)
    platform.tool_requirements = MARITIME
    platform.services_endpoint, platform.workspace = "http://services-api:8000", "default"
    platform.inference_service = SimpleNamespace(workload=lambda *args, **kwargs: "default/w")
    specifications = []
    platform._ensure_named_resource = lambda kind, payload: specifications.append((kind, payload))

    scope = json.loads(platform._render_scope(release, deployment))
    assert scope.get("vision_base_url") == ("https://gateway.test/v1" if vision else None)
    assert scope.get("vision_model") == ("exact-fixture-model" if vision else None)
    platform._ensure_deployment_environment(release, deployment)
    environment = next(payload for kind, payload in specifications if kind == "environment-specs")
    secrets = environment["mcp"]["geonemo"]["secrets"]
    assert ("NVIDIA_API_KEY" in secrets) == vision
    if vision:
        assert secrets["NVIDIA_API_KEY"] == "default/private-fixture"


# --- Retired tools: launch refuses a release that grants one.


def test_the_retired_tools_are_the_ones_launch_refused():
    assert MARITIME.retired(OWN_TOOLS) == [
        "collection_work_get",
        "regional_discover",
        "regional_report_publish",
    ]
    assert AGENT_SERVICE.retired(OWN_TOOLS) == []


def test_launch_refuses_a_release_with_a_retired_tool():
    from test_agent_instances import body, launch_instance

    config = _config()
    config["mcp"]["servers"]["geonemo"]["allowed_tools"].append("regional_discover")
    # The fixture's definition already packages geonemo-imagery-discovery.
    store = MemoryAgentStore()
    imported = store.create_import(
        admit_agent_root(
            _archive(config=config),
            image_ref=IMAGE_REF,
            allowed_prefixes=(IMAGE_PREFIX,),
            requirements=MARITIME,
        ),
        source_repository=None,
        source_revision=None,
        ci_provenance={},
    )
    release = store.commit_import(imported.id)
    runtime = SimpleNamespace(
        settings=Settings(
            _env_file=None,
            agent_allowed_image_prefixes=[IMAGE_PREFIX],
            agent_approved_model_ids=["vlm-default"],
            gkb_projection_enabled=False,
            agent_use_case_roots=[ROOT],
        ),
        agent_store=store,
        agent_platform=LOCKED_VALIDATOR,
        agent=store.list_agents()[0],
        release=release,
        catalog_collections=set,
        _vectors={},
        vector_store=None,
        spatial_catalog=SimpleNamespace(collection_counts=lambda **kw: {"north": 3, "south": 0}),
    )
    with pytest.raises(HTTPException) as refused:
        launch_instance(body(runtime), runtime, "retired-tool")
    assert refused.value.status_code == 409
    assert refused.value.detail == (
        "release uses retired specialized tools; select a rebuilt generic execution release"
    )


# --- Workload grants: the routes each maritime tool may call.

    # The agent service previously granted each maritime tool: (method, path, path
# parameters) and the maritime tools that may call that route. Every other maritime tool
# is refused there.
ROUTES = [
    (
        "GET",
        "/v1/catalog/collections/north/records/r1",
        {"collection": "north"},
        {"ship_finding_publish"},
    ),
    (
        "POST",
        "/v1/catalog/collections/north/records/batch",
        {"collection": "north"},
        {"ship_finding_publish"},
    ),
    ("GET", "/v1/catalog/collections/north/stats", {"collection": "north"}, set()),
    ("POST", "/v1/catalog/collections/north/scan", {"collection": "north"}, set()),
    ("GET", "/v1/media/north/r1/visual", {}, {"stage_raster", "ship_analyze"}),
    ("POST", "/v1/vessel-detection/sentinel-1/runs", {}, {"sentinel_1_vessel_detection_start"}),
    ("POST", "/v1/vessel-detection/sentinel-2/runs", {}, {"sentinel_2_vessel_detection_start"}),
    (
        "POST",
        "/v1/vessel-detection/runs/run/cancel",
        {"run_id": "run"},
        {"vessel_detection_cancel"},
    ),
    (
        "POST",
        "/v1/vessel-detection/runs/run/render-report",
        {"run_id": "run"},
        {"vessel_detection_render_report"},
    ),
    (
        "GET",
        "/v1/vessel-detection/runs/run/reports/map.png",
        {"run_id": "run"},
        {"vessel_detection_render_report"},
    ),
    (
        "GET",
        "/v1/vessel-detection/runs/run/result",
        {"run_id": "run"},
        {
            "vessel_detection_get_result",
            "ship_finding_publish",
        },
    ),
    (
        "GET",
        "/v1/vessel-detection/runs/run",
        {"run_id": "run"},
        {
            "vessel_detection_get_status",
            "ship_finding_publish",
        },
    ),
    ("POST", "/v1/gkb/artifacts", {}, {"ship_publish"}),
    (
        "POST",
        "/v1/gkb/artifacts/finding/ship-visualization",
        {"artifact_id": "finding"},
        {"ship_finding_publish"},
    ),
    (
        "GET",
        "/v1/gkb/artifacts/finding",
        {"artifact_id": "finding"},
        {
            "regional_report_publish",
            "regional_assessment_publish",
        },
    ),
    (
        "GET",
        "/v1/gkb/artifacts/finding/ship-visualization",
        {"artifact_id": "finding"},
        {
            "regional_report_publish",
            "regional_assessment_publish",
        },
    ),
    ("POST", "/v1/gkb/search", {}, set()),
]


def _artifact_body() -> dict:
    return {
        "draft": {
            "artifact_id": "gkb_finding_fixture",
            "document_type": "summary",
            "kind": "inference",
            "title": "Harbor",
            "summary": "Evidence",
            "finding": "None asserted.",
            "confidence": 0.7,
            "project_id": "coast",
            "source": {"name": "offline-test"},
            "created_at": datetime(2026, 10, 6, tzinfo=UTC).isoformat(),
        }
    }


def _request(method: str, path: str, params: dict) -> Request:
    return Request(
        {
            "type": "http",
            "method": method,
            "path": path,
            "query_string": b"",
            "headers": [(b"x-geonemo-project-id", b"coast")],
            "path_params": params,
        }
    )


@pytest.fixture
def workloads(system):  # noqa: F811 - the fixture
    from geonemo.packs.maritime.client.ship import DETECTION

    deployment = SimpleNamespace(id="owned", owner_id="alice", status=DeploymentStatus.HEALTHY)
    source = SimpleNamespace(collection="north")
    artifact = SimpleNamespace(
        metadata={
            "project_id": "coast",
            "extensions": {DETECTION: {"source": {"collection": "north"}}},
        }
    )
    system.runtime.agent_store = agents(deployment)
    system.runtime.vessel_detection_store = SimpleNamespace(
        get_run=lambda key, **kwargs: SimpleNamespace(source=source)
    )
    system.runtime.repository = SimpleNamespace(get=lambda key: artifact)
    system.runtime.agent_tool_requirements = MARITIME
    system.runtime.parts = parts.load_parts((MARITIME_PART,))
    return SimpleNamespace(runtime=system.runtime, source=source, artifact=artifact)


def _allowed(runtime, method, path, params, tool) -> bool:
    body = _artifact_body() if path == "/v1/gkb/artifacts" else {}
    if path.endswith(("/runs", "/records/batch")):
        body = {"source": {"collection": "north"}, "records": [{"collection": "north"}]}
    if path == "/v1/gkb/search":
        body = {"project_id": "coast"}
    grant = {"project_id": "coast", "collections": ["north"], "tools": [tool], "publication": True}
    try:
        _workload(
            _request(method, path, params),
            runtime,
            Principal("alice", frozenset(SCOPES), "owned", grant),
            body,
        )
    except HTTPException as refused:
        assert refused.status_code == 403
        assert refused.detail == "tool is outside workload authority", (path, tool)
        return False
    return True


@pytest.mark.parametrize(("method", "path", "params", "expected"), ROUTES)
def test_each_maritime_tool_calls_the_routes_it_did_before(
    workloads, method, path, params, expected
):
    allowed = {
        tool for tool in OWN_TOOLS if _allowed(workloads.runtime, method, path, params, tool)
    }
    assert allowed == expected


@pytest.mark.parametrize(("method", "path", "params", "expected"), ROUTES)
def test_without_the_maritime_parts_no_maritime_tool_calls_a_route(
    workloads, method, path, params, expected
):
    workloads.runtime.agent_tool_requirements = AGENT_SERVICE
    workloads.runtime.parts = parts.load_parts(())
    assert not any(_allowed(workloads.runtime, method, path, params, t) for t in OWN_TOOLS)


@pytest.mark.parametrize(
    ("method", "path", "params", "tool"),
    [
        (
            "GET",
            "/v1/catalog/collections/north/records/r1",
            {"collection": "north"},
            "ship_finding_publish",
        ),  # noqa: E501
        (
            "GET",
            "/v1/vessel-detection/sentinel-2/runs/run",
            {"run_id": "run"},
            "ship_finding_publish",
        ),  # noqa: E501
        (
            "GET",
            "/v1/vessel-detection/sentinel-2/runs/run/result",
            {"run_id": "run"},
            "ship_finding_publish",
        ),  # noqa: E501
        (
            "POST",
            "/v1/gkb/artifacts/finding/ship-visualization",
            {"artifact_id": "finding"},
            "ship_finding_publish",
        ),  # noqa: E501
        ("GET", "/v1/gkb/artifacts/finding", {"artifact_id": "finding"}, "regional_report_publish"),  # noqa: E501
        (
            "GET",
            "/v1/gkb/artifacts/finding/ship-visualization",
            {"artifact_id": "finding"},
            "regional_report_publish",
        ),
        (
            "GET",
            "/v1/gkb/artifacts/finding/ship-visualization",
            {"artifact_id": "finding"},
            "regional_assessment_publish",
        ),
    ],
)
def test_a_workload_reads_evidence_only_in_its_scope(workloads, method, path, params, tool):
    # Moved from the agent service's tests: the records a route names stay in the grant.
    request = _request(method, path, params)
    grant = {"project_id": "coast", "collections": ["north"], "tools": [tool], "publication": True}
    principal = Principal("alice", frozenset(SCOPES), "owned", grant)
    _workload(request, workloads.runtime, principal, {})
    if "artifact_id" in params and method == "GET":
        workloads.artifact.metadata["project_id"] = "outside"
        message = "outside workload project"
    elif "artifact_id" in params:
        workloads.artifact.metadata["extensions"] = {}
        message = "outside workload collections"
    elif "run_id" in params:
        workloads.source.collection = "outside"
        message = "outside workload collections"
    else:
        request.scope["path_params"]["collection"] = "outside"
        message = "outside workload collections"
    with pytest.raises(HTTPException) as denied:
        _workload(request, workloads.runtime, principal, {})
    assert (denied.value.status_code, denied.value.detail) == (403, message)


def test_queuing_a_ship_visualization_needs_publication_authority(workloads):
    request = _request(
        "POST", "/v1/gkb/artifacts/finding/ship-visualization", {"artifact_id": "finding"}
    )
    grant = {"project_id": "coast", "collections": ["north"], "tools": ["ship_finding_publish"]}
    with pytest.raises(HTTPException) as denied:
        _workload(request, workloads.runtime, Principal("a", frozenset(SCOPES), "owned", grant), {})
    assert denied.value.detail == "outside workload publication authority"
    reader = Principal("a", frozenset({"services:read"}), "owned", {**grant, "publication": True})
    with pytest.raises(HTTPException) as denied:
        _workload(request, workloads.runtime, reader, {})
    assert denied.value.detail == "insufficient_scope"


# --- Durable tasks: the state of the maritime work they wait on.


def _operations(instance_project="coast", collections=("north",)):
    runtime = SimpleNamespace(
        agent_store=SimpleNamespace(
            get_instance=lambda key: SimpleNamespace(
                project_id=instance_project, collections=list(collections)
            )
        ),
        parts=parts.load_parts((MARITIME_PART,)),
    )
    return runtime, ExecutionOperations(runtime)


@pytest.mark.parametrize(
    ("status", "state"),
    [
        ("queued", "waiting"),
        ("running", "waiting"),
        ("succeeded", "complete"),
        ("completed", "complete"),
        ("failed", "failed"),
        ("cancelled", "failed"),
    ],
)
def test_a_detection_operation_follows_its_run(status, state):
    runtime, operations = _operations()
    runtime.vessel_detection_store = SimpleNamespace(
        get_run=lambda key, project_id: SimpleNamespace(
            status=SimpleNamespace(value=status), source=SimpleNamespace(collection="north")
        )
    )
    operation = {"instance_id": "i", "kind": "detection", "resource_id": "run"}
    assert operations.state(operation) == state
    report = {**operation, "kind": "report"}
    assert operations.state(report) == "waiting"
    assert operations.state({**report, "receipt": {"artifact_id": "a"}}) == "complete"


def test_a_detection_outside_the_instances_collections_is_a_conflict():
    runtime, operations = _operations(collections=("south",))
    runtime.vessel_detection_store = SimpleNamespace(
        get_run=lambda key, project_id: SimpleNamespace(
            status="succeeded", source=SimpleNamespace(collection="north")
        )
    )
    for kind in ("detection", "report"):
        with pytest.raises(AgentConflictError, match="operation source is outside instance"):
            operations.state({"instance_id": "i", "kind": kind, "resource_id": "run"})


@pytest.mark.parametrize(
    ("status", "complete", "state"),
    [("failed", False, "failed"), ("queued", False, "waiting"), ("ready", True, "complete")],
)
def test_a_visualization_operation_follows_its_render(status, complete, state):
    runtime, operations = _operations()
    artifact = SimpleNamespace(artifact_id="finding", metadata={"project_id": "coast"})
    runtime.repository = SimpleNamespace(get=lambda key: artifact)
    runtime.ship_visualizations = SimpleNamespace(
        retain=lambda key: SimpleNamespace(status=status, visualization_complete=complete)
    )
    operation = {"instance_id": "i", "kind": "visualization", "resource_id": "finding"}
    assert operations.state(operation) == state
    artifact.metadata["project_id"] = "other"
    with pytest.raises(AgentConflictError, match="visualization is outside instance authority"):
        operations.state(operation)


def test_without_the_maritime_pack_its_operations_are_unsupported():
    runtime, operations = _operations()
    runtime.parts = parts.load_parts(())
    for kind in ("detection", "report", "visualization"):
        with pytest.raises(AgentConflictError, match="unsupported operation resource"):
            operations.state({"instance_id": "i", "kind": kind, "resource_id": "x"})
    assert operations.state({"instance_id": "i", "kind": "catalog-page"}) == "complete"



def test_the_maritime_pack_checks_every_extension_its_use_case_names():
    # The use case names the extensions whose durable publications need an evidence check;
    # the pack claims them with its publication check, so a deployment without the pack
    # refuses them (decision P213).
    assert MARITIME.evidence_extensions == {
        "geonemo.ship-detection/",
        "geonemo.regional-ship-assessment/",
    }
    claimed = parts.load_parts((MARITIME_PART,)).checked_extensions
    assert MARITIME.evidence_extensions <= set(claimed)
    assert parts.load_parts(()).checked_extensions == []

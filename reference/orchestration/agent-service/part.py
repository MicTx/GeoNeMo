# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The reference orchestration's agent service part.

Core loads this module from the parts list (``geonemo_services.parts``). It attaches the
agent store, wakes, execution and the NeMo Platform client, and mounts the agent service
API. It also attaches the toolkit's orchestration port over its store (decision P210),
which the toolkit's routes in the same process use, and serves that port under
``/v1/orchestration/`` for a toolkit in another process. The toolkit's API process does
not load this part (its parts-list entry names ``services: [agent-service]``).
"""

from __future__ import annotations

from typing import Any


def attach_agent_hosting(runtime: Any) -> None:
    if not runtime.settings.agents_enabled:
        return
    try:
        from .nemo_platform.job_capabilities import PlatformJobCapabilities
        from .platform import SdkNeMoPlatformClient
        from .postgres_store import PostgresAgentStore
        from .tool_requirements import configured

        # The configured use cases' tools; a missing or invalid file stops agent hosting.
        runtime.agent_tool_requirements = configured(runtime.settings)

        store = PostgresAgentStore(runtime.settings.resolve_agents_database_url())
        store.verify_schema()
        runtime.agent_job_capabilities = PlatformJobCapabilities.from_file(
            runtime.settings.agent_platform_job_capabilities_file,
            gpu_counts={"agent": 0},  # agents run on CPUs (decision P134)
        )
        token = (
            runtime.settings.agent_platform_api_key.get_secret_value()
            if runtime.settings.agent_platform_api_key
            else None
        )
        store.trace_environment = runtime.settings.environment_identity
        store.trace_project = runtime.settings.agent_phoenix_project
        runtime.agent_store = store

        from geonemo.reference.orchestration.agent_service.events.cursors import (
            PostgresCursorStore,
        )
        from geonemo.reference.orchestration.agent_service.events.store import PostgresEventStore
        from geonemo.reference.orchestration.agent_service.events.wakes import WakeService

        events = PostgresEventStore(store)
        events.verify_schema()
        runtime.agent_wakes = WakeService(
            runtime, events, feed=_event_feed(runtime), cursors=PostgresCursorStore(store)
        )
        from .execution import ExecutionService
        from .execution_operations import ExecutionOperations

        runtime.agent_execution = ExecutionService(runtime, events)
        runtime.execution_operations = ExecutionOperations(runtime)

        def platform_factory():
            return SdkNeMoPlatformClient(
                runtime.settings.agent_platform_endpoint,
                services_endpoint=runtime.settings.services_api_endpoint,
                otlp_endpoint=runtime.settings.otlp_endpoint,
                public_phoenix_endpoint=runtime.settings.public_phoenix_endpoint,
                phoenix_endpoint=runtime.settings.phoenix_endpoint,
                phoenix_project=runtime.settings.agent_phoenix_project,
                environment=runtime.settings.environment_identity,
                api_key=token,
                inference_service=runtime.inference,
                tool_requirements=runtime.agent_tool_requirements,
                workspace=runtime.settings.agent_platform_workspace,
                expected_version=runtime.settings.agent_platform_version,
                expected_revision=runtime.settings.agent_platform_revision,
                timeout_seconds=runtime.settings.agent_platform_timeout_seconds,
                poll_seconds=runtime.settings.agent_controller_poll_seconds,
            )

        runtime.agent_platform_factory = platform_factory
        runtime.agent_platform = platform_factory()
    except Exception as exc:  # noqa: BLE001 - readiness reports unavailable domain
        runtime.agent_store = None
        runtime.agent_platform = None
        runtime.agent_job_capabilities = None
        runtime.error_reporter.capture(
            exc,
            component="agents",
            operation="runtime:agent_hosting",
        )


def _event_feed(runtime: Any):
    """The toolkit's event feeds over HTTP (decision P93).

    With ``GEONEMO_EVENT_FEED_TOKEN``, the controller reads with that credential;
    otherwise it issues itself a short-lived read-only one from the shared access store,
    which core attaches after the parts. Wakes never fall back to reading the outboxes
    directly.
    """
    settings = runtime.settings
    token = getattr(settings, "event_feed_token", None)
    if token is not None and token.get_secret_value():
        from geonemo.client.events import EventsClient

        return EventsClient(settings.services_api_endpoint, token=token.get_secret_value())
    from .events.feed_access import SelfIssuedFeed

    return SelfIssuedFeed(lambda: getattr(runtime, "access", None), settings.services_api_endpoint)


def attach_inference_connections(runtime: Any) -> None:
    """User-owned provider connections on the toolkit's registered gateways."""
    gateways = getattr(runtime, "inference_gateways", None)
    if gateways is None:
        return
    from .connections import ConnectionService, PlatformSecretStore

    if runtime.agent_platform:
        sdk = runtime.agent_platform.sdk
    else:
        # The connections' secret store without the agent Platform client; core created
        # this SDK before the part owned it (decision P132).
        from .platform import create_sdk

        token = runtime.settings.agent_platform_api_key
        sdk = runtime.agent_identity_sdk = create_sdk(
            base_url=runtime.settings.agent_platform_endpoint,
            workspace=runtime.settings.agent_platform_workspace,
            access_token=token.get_secret_value() if token else None,
            timeout_seconds=30,
        )
    runtime.inference = ConnectionService.attach(
        gateways, PlatformSecretStore(sdk, runtime.settings.agent_platform_workspace)
    )
    if runtime.agent_platform:
        runtime.agent_platform.inference_service = runtime.inference


def _execution_router():
    from geonemo.reference.orchestration.agent_service.api.agent_execution import router

    return router


def _inference_router():
    from geonemo.reference.orchestration.agent_service.api.inference import router

    return router


def _agents_router():
    from geonemo.reference.orchestration.agent_service.api.agents import router

    return router


def _agent_definitions_router():
    from geonemo.reference.orchestration.agent_service.api.agent_definitions import router

    return router


def _agent_instances_router():
    from geonemo.reference.orchestration.agent_service.api.agent_instances import router

    return router


def _register_cli(cli) -> None:
    from .cli import register_cli

    register_cli(cli)


def _authorize_workload(request, runtime, principal, body) -> None:
    from .authorization import authorize_workload

    authorize_workload(request, runtime, principal, body)


def _authorize_control(request, runtime, principal, body) -> None:
    from .authorization import authorize_control

    authorize_control(request, runtime, principal, body)


def _durable_run_store(settings):
    from .postgres_store import PostgresAgentStore

    return PostgresAgentStore(settings.resolve_agents_database_url())


def attach_orchestration(runtime: Any) -> None:
    """The toolkit's orchestration port over this part's store (decision P210).

    The toolkit's routes in this process ask it to admit workload requests and to record
    durable calls; the same methods serve ``/v1/orchestration/`` for a toolkit that runs
    in its own process. Embeddings find a workload's binding and agent through it (P214).
    """
    from .orchestration import StoreOrchestration

    runtime.orchestration = StoreOrchestration(runtime)


def _agent_service_capability(runtime):
    """Discovery's marker that this deployment hosts agents (the console reads it)."""
    from geonemo.client.discovery import ServiceCapability

    return ServiceCapability(
        name="agent_service",
        available=getattr(runtime, "agent_store", None) is not None,
        routes=(
            "/v1/agent-definitions",
            "/v1/agent-instances",
            "/v1/deployments",
            "/v1/conversations",
            "/v1/runs",
        ),
        description="Agent definitions, deployments, conversations and runs.",
    )


def _inference_connections_capability(runtime):
    """Discovery's marker for users' private inference connections, also without agents."""
    from geonemo.client.discovery import ServiceCapability

    return ServiceCapability(
        name="inference_connections",
        available=getattr(runtime, "inference", None) is not None,
        routes=("/v1/inference-gateways", "/v1/inference-connections"),
        description="Each user's private inference gateway connections.",
    )


# Discovery's capabilities, with their order, also for a toolkit in another process (P216).
CAPABILITIES = (
    (110, _agent_service_capability),
    (120, _inference_connections_capability),
)


def _orchestration_router():
    from geonemo.reference.orchestration.agent_service.api.orchestration import router

    return router


def _service_probes(runtime):
    from .status_probes import service_probes

    return service_probes(runtime)


def _settings():
    from .settings import AgentSettings

    return AgentSettings


def _attach_service_reader(runtime: Any) -> None:
    from .service_reader import attach

    attach(runtime)


def register(registry) -> None:
    registry.add_settings(_settings)
    # The part's runtime services (decision P132). Core reads none of them since #95; the
    # toolkit asks the part through runtime.orchestration.
    registry.add_runtime_slots(
        "agent_store",
        "agent_platform",
        "agent_platform_factory",
        "agent_job_capabilities",
        "agent_wakes",
        "agent_execution",
        "execution_operations",
        "agent_identity_sdk",
        close=("agent_platform", "agent_identity_sdk"),
    )
    registry.add_cli(_register_cli)
    # Only the toolkit's own service credential reaches its operations (P211).
    # (geonemo.client.orchestration.DELEGATE_SCOPE; a part imports nothing as it registers)
    registry.add_route_scope(("/v1/orchestration",), "toolkit:delegate")
    registry.add_route_scope(("/v1/inference-connections",), "connections:manage")
    registry.add_route_scope(
        ("/v1/agent", "/v1/deployments", "/v1/conversations", "/v1/runs"), "agents:control"
    )
    for order, factory in CAPABILITIES:
        registry.add_capability(order, factory)
    registry.add_service_probes(130, _service_probes)
    registry.add_run_store(_durable_run_store)
    registry.add_workload_check(_authorize_workload)
    registry.add_control_check(_authorize_control)
    registry.on_runtime("services", attach_agent_hosting)
    registry.on_runtime("services", attach_orchestration)
    registry.on_runtime("services", _attach_service_reader)
    registry.on_runtime("tools", attach_inference_connections)
    registry.add_router(10, _execution_router, service="agent-service")
    registry.add_router(30, _inference_router, service="agent-service")
    registry.add_router(50, _agents_router, service="agent-service")
    registry.add_router(51, _agent_definitions_router, service="agent-service")
    registry.add_router(52, _agent_instances_router, service="agent-service")
    registry.add_router(53, _orchestration_router, service="agent-service")

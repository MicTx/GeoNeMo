# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The steps of the published flow diagrams, written by hand.

``published.py`` draws these and checks every name in them against the repository, so a
renamed route, tool, container, part or code symbol fails ``published.py --check``:

- ``R``: a REST operation, "METHOD /path", in ``contracts/openapi/v1.json``;
- ``T``: an MCP tool in ``contracts/mcp/tools-v1.json``;
- ``K``: an MCP resource (a skill), in the same file;
- ``C``: a container in the Compose stacks (``deploy/compose_files.py``);
- ``P``: a part in ``deploy/production/parts.yaml``;
- ``S``: a code symbol, "path/to/file.py:Name" (or "Class.method"), found with ``ast``;
- ``L``: a literal text that must appear in a file, "path/to/file:text".

Routes and tools are drawn under the step that uses them. Containers and parts are drawn in
the lane that names them. Symbols appear in the hover text only.

Standard library only.
"""

from __future__ import annotations

from dataclasses import dataclass, field

CLIENT = "contracts/client/src/geonemo/client/"
MCP = "core/mcp/src/geonemo/mcp/"
RETRIEVAL = "knowledge/embedding_retrieval/"
GKB = "knowledge/gkb/"
VESSEL = "packs/maritime/vessel_detection/"
SENTINEL = "packs/sentinel/"
AGENT = "reference/orchestration/agent-service/"


def R(operation: str) -> tuple[str, str]:
    return ("route", operation)


def T(name: str) -> tuple[str, str]:
    return ("tool", name)


def K(uri: str) -> tuple[str, str]:
    return ("resource", uri)


def C(name: str) -> tuple[str, str]:
    return ("container", name)


def P(name: str) -> tuple[str, str]:
    return ("part", name)


def S(symbol: str) -> tuple[str, str]:
    return ("symbol", symbol)


def L(literal: str) -> tuple[str, str]:
    return ("literal", literal)


@dataclass
class Lane:
    id: str
    label: str
    kind: str = "toolkit"
    sub: str = ""
    refs: tuple = ()


@dataclass
class Step:
    src: str
    dst: str
    text: str
    refs: tuple = ()
    kind: str = "call"  # call | reply | note


@dataclass
class Flow:
    name: str
    title: str
    intro: str
    lanes: list[Lane]
    steps: list[Step]
    footer: str = ""
    extra: dict = field(default_factory=dict)


def note(first: str, last: str, text: str, refs: tuple = ()) -> Step:
    return Step(first, last, text, refs, "note")


def reply(src: str, dst: str, text: str, refs: tuple = ()) -> Step:
    return Step(src, dst, text, refs, "reply")


FLOWS: list[Flow] = [
    Flow(
        "flow-client-rest",
        "Typed client to the REST API",
        "A call through the typed Python client: the request, the checks it passes and where "
        "the answer comes from.",
        [
            Lane("you", "Your code", "app", "script, notebook or service"),
            Lane(
                "client",
                "Typed client",
                "contracts",
                "geonemo-client",
                (S(CLIENT + "client.py:GeoNeMoClient"),),
            ),
            Lane("api", "Toolkit API", "toolkit", "/v1", (C("services-api"),)),
            Lane("router", "Router", "toolkit", "registered by the parts"),
            Lane("service", "Service", "toolkit", "on the server runtime"),
            Lane("store", "State", "state", "PostgreSQL, files, indexes"),
        ],
        [
            Step(
                "you",
                "client",
                "Create a client with the base URL, a bearer token and a project ID",
                (
                    S(CLIENT + "client.py:GeoNeMoClient"),
                    S(CLIENT + "transport.py:validate_project_id"),
                ),
            ),
            Step(
                "you",
                "client",
                "Call an API area, for example catalog search",
                (S(CLIENT + "catalog.py:CatalogClient.search"), R("POST /v1/catalog/search")),
            ),
            Step(
                "client",
                "api",
                "Send the request with the Authorization: Bearer and X-GeoNemo-Project-ID headers",
                (S(CLIENT + "transport.py:HttpTransport.request"),),
            ),
            Step(
                "api",
                "api",
                "Limit the body size, then authenticate the token and require the scope the "
                "route needs",
                (
                    S("core/api/authorization.py:authorize_request"),
                    S("core/api/body_limit.py:RequestBodyLimitMiddleware"),
                ),
            ),
            Step(
                "api",
                "router",
                "Match the route among the routers that core, knowledge, tools and the parts "
                "registered",
                (S("core/api/app.py:create_app"), S("core/parts.py:PartRegistry.add_router")),
            ),
            Step(
                "router",
                "service",
                "Validate the request model, then call the service on the runtime",
                (S("core/api/deps.py:get_runtime"), S("core/runtime.py:ServiceRuntime")),
            ),
            Step(
                "service",
                "store",
                "Read or write. A write that may be retried carries an Idempotency-Key",
                (S("core/idempotency.py:FilesystemIdempotencyStore.execute"),),
            ),
            reply("store", "service", "Rows, files or index hits"),
            reply("service", "api", "A response model"),
            reply(
                "api",
                "client",
                "JSON with X-Correlation-ID and Cache-Control: no-store",
                (S("core/api/app.py:create_app"),),
            ),
            reply(
                "client",
                "you",
                "A typed model, or a ServicesClientError subclass for a failure",
                (S(CLIENT + "errors.py:ServicesClientError"),),
            ),
            note(
                "api",
                "store",
                "Operations run in OpenTelemetry spans, which go to the OTLP endpoint the "
                "deployment configures.",
                (S("core/tracing.py:configure_tracing"),),
            ),
        ],
    ),
    Flow(
        "flow-client-mcp",
        "Agent harness to the MCP server",
        "A harness reaches the toolkit through MCP. The server limits each caller to its scope "
        "and calls the same REST API as any client. Skills are served as resources.",
        [
            Lane("harness", "Agent harness", "app", "any MCP client"),
            Lane(
                "mcp",
                "MCP server",
                "toolkit",
                "stdio or HTTP /mcp",
                (
                    C("services-mcp"),
                    S(MCP + "cli.py:stdio_main"),
                    S(MCP + "cli.py:http_main"),
                ),
            ),
            Lane(
                "scope",
                "Scope file",
                "state",
                "tools, collections, project",
                (S(MCP + "scope.py:ToolScope"),),
            ),
            Lane(
                "client",
                "Typed client",
                "contracts",
                "one per call",
                (S(MCP + "server.py:_ToolClient"),),
            ),
            Lane("api", "Toolkit API", "toolkit", "/v1", (C("services-api"),)),
            Lane(
                "skills",
                "Skill catalog",
                "toolkit",
                "reviewed skills",
                (S(MCP + "catalog.py:SkillCatalog"),),
            ),
        ],
        [
            Step(
                "harness",
                "mcp",
                "Connect over stdio with geonemo-mcp and a scope file, or over HTTP at /mcp "
                "with a bearer token",
                (S(MCP + "cli.py:stdio_main"), S(MCP + "cli.py:http_main")),
            ),
            Step(
                "mcp",
                "scope",
                "Read the scope: the tools, collections and project this caller may use",
                (S(MCP + "scope.py:ToolScope.from_file"),),
            ),
            Step(
                "mcp",
                "api",
                "HTTP only: have the toolkit verify the token for the MCP audience",
                (R("POST /v1/auth/mcp-delegate"), S(MCP + "auth.py:ServicesTokenVerifier")),
            ),
            reply("api", "mcp", "Subject, scopes and a toolkit token for this caller"),
            Step(
                "harness",
                "mcp",
                "Call a tool",
                (T("catalog_search"),),
            ),
            Step(
                "mcp",
                "mcp",
                "Refuse a tool or a collection outside the scope",
                (S(MCP + "server.py:_require_tool"), S(MCP + "server.py:_require_collection")),
            ),
            Step(
                "mcp",
                "client",
                "Build a client with the caller's token and project",
                (S(MCP + "server.py:_default_factory"),),
            ),
            Step(
                "client",
                "api",
                "Send the REST request",
                (R("POST /v1/catalog/search"),),
            ),
            reply("api", "client", "A typed response"),
            reply(
                "client",
                "mcp",
                "A result, or an error with a code and a retryable flag",
                (S(MCP + "server.py:_safe_tool_error"),),
            ),
            reply("mcp", "harness", "A structured tool result"),
            Step(
                "harness",
                "mcp",
                "Read a skill as a resource",
                (K("skill://geonemo-imagery-discovery/SKILL.md"),),
            ),
            Step(
                "mcp",
                "skills",
                "Read the skill from the catalog. Supporting files follow skill://{skill}/{+path}",
                (S(MCP + "server.py:_register_catalog"),),
            ),
            reply("skills", "harness", "The SKILL.md text"),
        ],
    ),
    Flow(
        "flow-tool-run",
        "An asynchronous tool run",
        "A durable tool run, shown with the maritime vessel-detection family. The API only "
        "records the run. A controller leases it, a worker does the GPU work, and the "
        "result comes back through the same record.",
        [
            Lane("caller", "Caller", "app", "client or agent"),
            Lane(
                "api",
                "Family API",
                "pack",
                "tool family",
                (P("maritime"), S(VESSEL + "part.py:register")),
            ),
            Lane(
                "store",
                "Run store",
                "state",
                "PostgreSQL, tools schema",
                (S(VESSEL + "postgres_store.py:PostgresVesselDetectionStore"),),
            ),
            Lane(
                "controller",
                "Run controller",
                "pack",
                "leases runs",
                (C("vessel-controller"), S("tools/runs/controller.py:RunController")),
            ),
            Lane(
                "gpu",
                "GPU admission",
                "toolkit",
                "tools",
                (S("tools/gpu_admission.py:GpuAdmissionStore"),),
            ),
            Lane("platform", "Platform jobs", "deploy", "NeMo Platform", (C("nemo-platform"),)),
            Lane(
                "worker",
                "Worker image",
                "pack",
                "GPU job",
                (S(VESSEL + "runtime_entrypoint.py:run"),),
            ),
        ],
        [
            Step(
                "caller",
                "api",
                "Start a run with an Idempotency-Key",
                (
                    R("POST /v1/vessel-detection/sentinel-2/runs"),
                    T("sentinel_2_vessel_detection_start"),
                ),
            ),
            Step(
                "api",
                "store",
                "Record the run as queued. The same key returns the same run",
                (S(VESSEL + "postgres_store.py:PostgresVesselDetectionStore.create_run"),),
            ),
            reply("api", "caller", "The run ID and its status"),
            Step(
                "controller",
                "store",
                "Claim the next run and hold a lease, renewed by a heartbeat",
                (S("tools/runs/controller.py:RunController.process_once"),),
            ),
            Step(
                "controller",
                "controller",
                "Resolve the input product from the catalog and build the worker manifest",
                (S(VESSEL + "controller.py:ProductionVesselController.resolve"),),
            ),
            Step(
                "controller",
                "platform",
                "Submit one GPU job for the run and keep its name on the run",
                (
                    S("tools/gpu_jobs.py:GpuJobBackend"),
                    S(VESSEL + "jobs.py:SdkNeMoPlatformVesselJobsClient"),
                ),
            ),
            Step(
                "platform",
                "worker",
                "Start the worker image with the request manifest",
                (S(VESSEL + "runtime_contract.py:VesselWorkerInput"),),
            ),
            Step(
                "worker",
                "gpu",
                "Ask for GPU admission before the model runs. A disabled GPU refuses",
                (
                    S("tools/gpu_control.py:worker_admission"),
                    S("tools/gpu_admission.py:GpuAdmissionStore.admit"),
                ),
            ),
            Step(
                "worker",
                "worker",
                "Verify the input assets, run the model and write the result file",
                (S(VESSEL + "runtime_entrypoint.py:run"),),
            ),
            Step(
                "controller",
                "platform",
                "Poll the job. A running job gives the lease back for the next pass",
                (S("tools/runs/controller.py:TERMINAL_JOB_STATUSES"),),
            ),
            reply("platform", "controller", "The job is completed; download its result"),
            Step(
                "controller",
                "controller",
                "Check the result against the product, then complete the run",
                (S(VESSEL + "controller.py:ProductionVesselController.validate_result"),),
            ),
            Step(
                "controller",
                "store",
                "Store the result. A failed run retries or fails with an error",
            ),
            Step(
                "caller",
                "api",
                "Poll the run and read the result",
                (
                    R("GET /v1/vessel-detection/runs/{run_id}"),
                    R("GET /v1/vessel-detection/runs/{run_id}/result"),
                    T("vessel_detection_get_status"),
                ),
            ),
            Step(
                "caller",
                "api",
                "Cancel: the run is marked, and the controller cancels the job",
                (R("POST /v1/vessel-detection/runs/{run_id}/cancel"), T("vessel_detection_cancel")),
            ),
        ],
    ),
    Flow(
        "flow-retrieval",
        "Embedding and retrieval",
        "A corpus, an embedding job and a search. The API queues work; a worker prepares, "
        "encodes, stores and indexes it; searches read the serving index.",
        [
            Lane("client", "Client or agent", "app", "REST or MCP"),
            Lane("api", "Retrieval API", "toolkit", "/v1/retrieval", (C("services-api"),)),
            Lane(
                "registry",
                "Job registry",
                "state",
                "PostgreSQL",
                (S(RETRIEVAL + "lifecycle.py:Lifecycle"),),
            ),
            Lane(
                "worker",
                "Retrieval worker",
                "toolkit",
                "leases jobs",
                (C("retrieval-worker"), S(RETRIEVAL + "worker.py:Worker")),
            ),
            Lane(
                "encoder",
                "Encoder",
                "pack",
                "model pack adapter",
                (S("core/parts.py:PartRegistry.add_embedding_adapter"),),
            ),
            Lane(
                "index",
                "Artifacts and index",
                "state",
                "vector files, Milvus",
                (S(RETRIEVAL + "milvus.py:MilvusBatchIndex"),),
            ),
        ],
        [
            Step(
                "client",
                "api",
                "Create a corpus from catalog sources",
                (R("POST /v1/retrieval/corpora"), T("retrieval_create_corpus")),
            ),
            Step(
                "api",
                "registry",
                "Record the corpus and the sources that belong to it",
                (
                    S(RETRIEVAL + "service.py:RetrievalService.create_corpus"),
                    S(RETRIEVAL + "lifecycle.py:Lifecycle.create_corpus"),
                ),
            ),
            Step(
                "client",
                "api",
                "Submit an embedding job for one source and one embedding space",
                (R("POST /v1/retrieval/corpora/{corpus_id}/jobs"), T("retrieval_submit")),
            ),
            Step(
                "api",
                "registry",
                "Queue the job with an idempotency key and a reference to the caller's model grant",
                (
                    S(RETRIEVAL + "service.py:RetrievalService.submit"),
                    S(RETRIEVAL + "lifecycle.py:Lifecycle.submit"),
                ),
            ),
            Step(
                "worker",
                "registry",
                "Find a runnable job and claim it with a lease",
                (
                    S(RETRIEVAL + "worker.py:Worker.run_once"),
                    S(RETRIEVAL + "lifecycle.py:Lifecycle.claim"),
                ),
            ),
            Step(
                "worker",
                "worker",
                "Prepare: read the source and make model inputs within the byte budget",
                (S(RETRIEVAL + "pipeline.py:Pipeline.run"), S(RETRIEVAL + "ports.py:Preparer")),
            ),
            Step(
                "worker",
                "encoder",
                "Encode the inputs, after GPU admission",
                (S(RETRIEVAL + "ports.py:Encoder"),),
            ),
            reply("encoder", "worker", "One vector per input"),
            Step(
                "worker",
                "index",
                "Write the vector artifacts, then record them on the job",
                (
                    S(RETRIEVAL + "ports.py:ArtifactStore"),
                    S(RETRIEVAL + "lifecycle.py:Lifecycle.persist"),
                ),
            ),
            Step(
                "worker",
                "index",
                "Build an index generation and wait until it can serve",
                (S(RETRIEVAL + "milvus.py:MilvusBatchIndex.build"),),
            ),
            Step(
                "worker",
                "registry",
                "Publish the generation atomically. The job is completed",
                (S(RETRIEVAL + "lifecycle.py:Lifecycle.publish"),),
            ),
            Step(
                "client",
                "api",
                "Poll the job. Its stages are queued, resolved, prepared, embedded, persisted, "
                "searchable and completed",
                (
                    R("GET /v1/retrieval/corpora/{corpus_id}/jobs/{job_id}"),
                    S(RETRIEVAL + "lifecycle.py:STAGES"),
                ),
            ),
            Step(
                "client",
                "api",
                "Search with text, content, a vector or a stored artifact",
                (R("POST /v1/retrieval/search"), T("retrieval_search")),
            ),
            Step(
                "api",
                "encoder",
                "Encode a text or content query with the same space",
                (
                    S(RETRIEVAL + "service.py:RetrievalService.search"),
                    S(RETRIEVAL + "query.py:QueryEncoder"),
                ),
            ),
            Step(
                "api",
                "index",
                "Search the serving index, with filters and an optional snapshot",
                (S(RETRIEVAL + "milvus.py:MilvusBatchIndex.search_corpus"),),
            ),
            reply("api", "client", "Ranked hits with their provenance"),
        ],
    ),
    Flow(
        "flow-sentinel-ingest",
        "Sentinel acquisition and ingest",
        "How Sentinel products reach the catalog and the media API. Acquisition runs on the "
        "host with the pack's commands; the toolkit only receives the verified records.",
        [
            Lane("operator", "Operator", "app", "on the host"),
            Lane(
                "cli",
                "Sentinel commands",
                "pack",
                "geonemo-services sentinel",
                (P("sentinel"), S(SENTINEL + "commands.py:app")),
            ),
            Lane("cdse", "Copernicus Data Space", "external", "STAC and S3"),
            Lane(
                "disk",
                "Managed destination",
                "state",
                "SAFE files and receipts",
                (S(SENTINEL + "state.py:StateStore"),),
            ),
            Lane("api", "Toolkit API", "toolkit", "/v1", (C("services-api"),)),
            Lane(
                "pipeline",
                "Ingest pipeline",
                "pack",
                "host-local GPU worker",
                (S(SENTINEL + "pipelines/ingest/cli.py:ingest"),),
            ),
        ],
        [
            Step(
                "operator",
                "cli",
                "plan: read a request file and write an immutable plan",
                (S(SENTINEL + "commands.py:plan_command"), S(SENTINEL + "workflow.py:build_plan")),
            ),
            Step(
                "cli",
                "cdse",
                "Discover products over STAC and read the exact file inventory over S3",
                (
                    S(SENTINEL + "cdse.py:CdseStacClient"),
                    S(SENTINEL + "cdse.py:CdseS3InventoryClient"),
                ),
            ),
            reply("cdse", "cli", "Items, objects and sizes"),
            Step(
                "cli",
                "disk",
                "Group the products, apply the request's rules and record the plan",
                (S(SENTINEL + "planner.py:plan_collection"),),
            ),
            Step(
                "operator",
                "cli",
                "sync: download the planned files",
                (S(SENTINEL + "commands.py:sync_command"), S(SENTINEL + "workflow.py:sync_plan")),
            ),
            Step(
                "cli",
                "cdse",
                "Fetch each planned object",
            ),
            Step(
                "cli",
                "disk",
                "Stage and hash each product, publish it atomically and write its receipt",
                (S(SENTINEL + "state.py:atomic_publish_directory"),),
            ),
            Step(
                "operator",
                "cli",
                "verify: check the files against their receipts",
                (S(SENTINEL + "workflow.py:verify_destination"),),
            ),
            Step(
                "operator",
                "cli",
                "catalog: publish verified metadata and media",
                (
                    S(SENTINEL + "commands.py:catalog_command"),
                    S(SENTINEL + "workflow.py:catalog_destination"),
                ),
            ),
            Step(
                "cli",
                "api",
                "Ingest records in batches, each with an Idempotency-Key",
                (R("POST /v1/catalog/ingest"), S(SENTINEL + "catalog.py:publish_catalog_via_api")),
            ),
            Step(
                "api",
                "api",
                "Catalog and media records are served by the toolkit. Product manifests come "
                "from the pack",
                (R("GET /v1/media/records/{collection}/{record_id}/product-manifest"),),
            ),
            Step(
                "pipeline",
                "disk",
                "Optional: read the SAFE files, cut chips, embed them and write the producer's "
                "own stores",
                (
                    S(SENTINEL + "pipelines/ingest/cli.py:chip"),
                    S(SENTINEL + "pipelines/ingest/cli.py:ingest"),
                ),
            ),
            Step(
                "pipeline",
                "api",
                "Import the producer's vectors; the toolkit does not publish them on its own",
                (R("POST /v1/retrieval/corpora/{corpus_id}/imports"),),
            ),
            note(
                "api",
                "pipeline",
                "Retrieval can also embed Sentinel-2 products itself: the pack registers the "
                "sentinel2 input type and a product resolver.",
                (
                    S("core/parts.py:PartRegistry.add_input_type"),
                    S("core/parts.py:PartRegistry.add_product_resolver"),
                ),
            ),
        ],
    ),
    Flow(
        "flow-agent-service",
        "Agents, deployments and runs",
        "From an agent definition to a run, and how a catalog or knowledge change wakes an "
        "agent. The API records intent; the controller makes it happen on NeMo Platform.",
        [
            Lane("user", "Operator or app", "app", "console or API client"),
            Lane("api", "Agent service API", "reforch", "own process", (C("agent-service-api"),)),
            Lane(
                "store",
                "Agent store",
                "state",
                "PostgreSQL, agents schema",
                (S(AGENT + "postgres_store.py:PostgresAgentStore"),),
            ),
            Lane(
                "controller",
                "Agent controller",
                "reforch",
                "one loop",
                (C("agent-controller"), S(AGENT + "controller.py:AgentController")),
            ),
            Lane("platform", "NeMo Platform", "deploy", "private", (C("nemo-platform"),)),
            Lane("toolkit", "Toolkit APIs", "toolkit", "REST and MCP", (C("services-api"),)),
        ],
        [
            Step(
                "user",
                "api",
                "Import an agent root. It is checked, then stored as ready",
                (R("POST /v1/agent-imports"), S(AGENT + "admission.py:admit_agent_root")),
            ),
            Step(
                "user",
                "api",
                "Commit the import. The definition gets a release",
                (R("POST /v1/agent-imports/{import_id}/commit"),),
            ),
            Step(
                "user",
                "api",
                "Promote the release",
                (R("POST /v1/agents/{agent_id}/releases/{release_id}/promote"),),
            ),
            Step(
                "user",
                "api",
                "Create a deployment of the release",
                (R("POST /v1/agents/{agent_id}/deployments"),),
            ),
            Step(
                "controller",
                "store",
                "Claim the pending deployment",
                (S(AGENT + "controller.py:AgentController.process_once"),),
            ),
            Step(
                "controller",
                "platform",
                "Project the release into NeMo Platform. The deployment becomes healthy",
                (S(AGENT + "nemo_platform/ports.py:AgentPlatformClient"),),
            ),
            Step(
                "user",
                "api",
                "Launch an instance with its scope: project, collections, tools and lifetime",
                (R("POST /v1/agent-instances"),),
            ),
            Step(
                "controller",
                "platform",
                "Open a session and start the instance's first run",
                (S(AGENT + "controller.py:AgentController._advance_launches"),),
            ),
            Step(
                "user",
                "api",
                "Send a message or add a task",
                (
                    R("POST /v1/conversations/{conversation_id}/runs"),
                    R("POST /v1/agent-instances/{instance_id}/tasks"),
                ),
            ),
            Step(
                "controller",
                "platform",
                "Run the work in the session and store its events",
                (S(AGENT + "controller.py:AgentController._execute_run"),),
            ),
            Step(
                "platform",
                "toolkit",
                "The agent reads and writes through the toolkit with its scoped credential",
                (T("catalog_search"), T("gkb_publish")),
            ),
            Step(
                "user",
                "api",
                "Follow the run",
                (R("GET /v1/runs/{run_id}/events"), R("POST /v1/runs/{run_id}/cancel")),
            ),
            Step(
                "controller",
                "toolkit",
                "Wake: read catalog and knowledge changes after the stored position",
                (
                    R("GET /v1/events/catalog/{collection}"),
                    R("GET /v1/events/gkb/{project}"),
                    S(AGENT + "events/wakes.py:WakeService.tick"),
                ),
            ),
            Step(
                "controller",
                "store",
                "Journal and route each event, store the new position, queue a continuation",
                (S(AGENT + "events/wakes.py:WakeService"),),
            ),
            Step(
                "user",
                "api",
                "Stop the deployment. The controller closes sessions and stops it",
                (R("POST /v1/deployments/{deployment_id}/stop"),),
            ),
        ],
    ),
    Flow(
        "flow-request",
        "A request inside the server",
        "What the toolkit API does with one request, in order: identify, authorize, route, "
        "run the handler, and record what happened.",
        [
            Lane("client", "Client", "app", "REST caller"),
            Lane(
                "mw",
                "Middleware",
                "toolkit",
                "request wrapper",
                (C("services-api"), S("core/api/app.py:create_app")),
            ),
            Lane(
                "access",
                "Access",
                "toolkit",
                "tokens and scopes",
                (S("core/access/security.py:AccessService"),),
            ),
            Lane(
                "router",
                "Router",
                "toolkit",
                "from the part registry",
                (S("core/parts.py:PartRegistry.routers_for"),),
            ),
            Lane("handler", "Handler and service", "toolkit", "on the runtime"),
            Lane("store", "State", "state", "PostgreSQL, files"),
            Lane("otel", "OTLP collector", "refapp", "any collector", (C("phoenix"),)),
        ],
        [
            Step(
                "client",
                "mw",
                "Request with Authorization, X-GeoNemo-Project-ID and, for a write, "
                "Idempotency-Key",
            ),
            Step(
                "mw",
                "mw",
                "Set a correlation ID, check the project ID, limit the body, apply CORS",
                (
                    S("core/api/app.py:create_app"),
                    S("core/api/body_limit.py:RequestBodyLimitMiddleware"),
                ),
            ),
            Step(
                "mw",
                "access",
                "Authenticate a bearer token for the API audience, or a console session",
                (
                    S("core/access/security.py:AccessService.authenticate"),
                    S("core/access/security.py:AccessService.browser"),
                ),
            ),
            reply("access", "mw", "The principal and its scopes"),
            Step(
                "mw",
                "mw",
                "A workload credential is admitted by the issuing orchestration and checked "
                "against its tool grants",
                (S("core/api/workloads.py:admit"), S("core/api/workloads.py:authorize_workload")),
            ),
            Step(
                "mw",
                "mw",
                "Require services:read, or for a change the scope its route names. Parts name "
                "their own",
                (
                    S("core/api/authorization.py:_change_scope"),
                    S("core/parts.py:PartRegistry.add_route_scope"),
                ),
            ),
            Step(
                "mw",
                "router",
                "Hand the request to the matching router. A path that belongs to another API "
                "role goes to that process",
                (
                    S("core/api/forwarding.py:ServiceForwarding"),
                    S("core/api/routing.py:service_for"),
                ),
            ),
            Step(
                "router",
                "handler",
                "Validate the body and call the handler",
                (S("core/api/deps.py:get_runtime"),),
            ),
            Step(
                "handler",
                "store",
                "Read or write. A repeated Idempotency-Key returns the recorded result",
                (S("core/idempotency.py:FilesystemIdempotencyStore.execute"),),
            ),
            Step(
                "handler",
                "otel",
                "Operation spans leave through OpenTelemetry",
                (S("core/tracing.py:configure_tracing"), S("core/run_registry.py:operation_span")),
            ),
            reply(
                "handler",
                "client",
                "The response, with X-Correlation-ID and Cache-Control: no-store",
            ),
        ],
    ),
    Flow(
        "flow-parts",
        "How parts load",
        "Packs and reference parts reach the server only through the parts list and the "
        "part registry. Core never imports an optional part directly.",
        [
            Lane(
                "list",
                "Parts list",
                "state",
                "deploy/<environment>/parts.yaml",
                (S("deploy/parts_list.py:parse"),),
            ),
            Lane(
                "compose",
                "Compose stack",
                "deploy",
                "deploy/compose_files.py",
                (S("deploy/compose_files.py:stack"),),
            ),
            Lane(
                "loader",
                "Part loader",
                "toolkit",
                "core/parts.py",
                (S("core/parts.py:load_parts"),),
            ),
            Lane(
                "part",
                "Part module",
                "pack",
                "register(registry)",
                (P("sentinel"), P("maritime"), P("clay"), P("nemotron")),
            ),
            Lane(
                "registry",
                "Part registry",
                "toolkit",
                "what parts add",
                (S("core/parts.py:PartRegistry"),),
            ),
            Lane(
                "server",
                "Server processes",
                "toolkit",
                "API, workers, CLI, MCP",
                (C("services-api"),),
            ),
        ],
        [
            Step(
                "compose",
                "list",
                "Read the list and add each part's compose/compose.yml to the stack",
                (S("deploy/compose_files.py:read_parts"),),
            ),
            Step(
                "list",
                "loader",
                "The server image carries the list; GEONEMO_PARTS_FILE names it",
                (S("core/parts.py:read_parts_list"), S("core/parts.py:parse_parts_list")),
            ),
            Step(
                "loader",
                "loader",
                "Load knowledge and tools first. They register the same way",
                (S("core/parts.py:TOOLKIT_PARTS"),),
            ),
            Step(
                "loader",
                "part",
                "Import each listed module. An API role skips the parts not meant for it",
                (S("core/parts.py:ListedPart.loads_in"),),
            ),
            Step(
                "part",
                "registry",
                "register(registry) adds routers, settings, runtime services, CLI groups, "
                "embedding adapters and input types",
                (
                    S("core/parts.py:PartRegistry.add_router"),
                    S("core/parts.py:PartRegistry.add_settings"),
                    S("core/parts.py:PartRegistry.on_runtime"),
                    S("core/parts.py:PartRegistry.add_cli"),
                    S("core/parts.py:PartRegistry.add_embedding_adapter"),
                    S("core/parts.py:PartRegistry.add_input_type"),
                ),
            ),
            Step(
                "registry",
                "server",
                "The app factory mounts the routers in order. The runtime attaches each "
                "service at a fixed stage",
                (
                    S("core/api/app.py:create_app"),
                    S("core/runtime.py:ServiceRuntime.from_environment"),
                    S("core/parts.py:RUNTIME_STAGES"),
                ),
            ),
            Step(
                "loader",
                "server",
                "The MCP server loads tool families by module name. The list's skills folders "
                "feed the skills catalog",
                (S(MCP + "families.py:load_families"), S("deploy/parts_list.py:parse")),
            ),
            note(
                "list",
                "server",
                "A part that is not listed adds no route, setting, command or container.",
            ),
        ],
    ),
    Flow(
        "flow-gkb",
        "Publishing to the knowledge base",
        "A write reaches canonical Markdown first. PostgreSQL holds a projection built from "
        "it, so the projection can be rebuilt.",
        [
            Lane("client", "Client or agent", "app", "REST or MCP"),
            Lane("api", "GKB API", "toolkit", "/v1/gkb", (C("services-api"),)),
            Lane(
                "sink",
                "Contribution sink",
                "toolkit",
                "writes in order",
                (S(GKB + "sink.py:RepositoryKnowledgeSink"),),
            ),
            Lane(
                "canon",
                "Canonical Markdown",
                "state",
                "one writer set per root",
                (S(GKB + "repository.py:FilesystemKnowledgeRepository"),),
            ),
            Lane(
                "pg",
                "PostgreSQL",
                "state",
                "catalog and outbox",
                (S(GKB + "catalog.py:PostgresArtifactCatalog"),),
            ),
            Lane(
                "worker",
                "GKB worker",
                "toolkit",
                "projects events",
                (C("gkb-worker"), S(GKB + "worker.py:ArtifactProjectionWorker")),
            ),
        ],
        [
            Step(
                "client",
                "api",
                "Publish an artifact with evidence, lineage and an Idempotency-Key",
                (R("POST /v1/gkb/artifacts"), T("gkb_publish")),
            ),
            Step(
                "api",
                "api",
                "Build the artifact and check it against its schemas and pack extensions",
                (
                    S(CLIENT + "artifacts.py:KnowledgeArtifact.from_draft"),
                    S("core/parts.py:PartRegistry.add_extension_validator"),
                ),
            ),
            Step(
                "api",
                "sink",
                "Contribute the artifact",
                (S(GKB + "sink.py:RepositoryKnowledgeSink.contribute"),),
            ),
            Step(
                "sink",
                "canon",
                "Hold the writer lease and reserve the key in the filesystem journal",
                (
                    S(GKB + "writer_lease.py:FilesystemWriterSetLease"),
                    S(GKB + "operations.py:FilesystemIdempotencyJournal"),
                ),
            ),
            Step(
                "sink",
                "canon",
                "Commit the Markdown file atomically. This is the durable commit",
                (S(GKB + "repository.py:FilesystemKnowledgeRepository.commit"),),
            ),
            Step(
                "sink",
                "pg",
                "Register the artifact and queue an outbox event in one transaction",
                (S(GKB + "catalog.py:PostgresArtifactCatalog.register"),),
            ),
            reply(
                "sink",
                "client",
                "A receipt: artifact ID, URI, content hash and projection state. If PostgreSQL "
                "is down the commit still stands and registration waits",
            ),
            Step(
                "worker",
                "pg",
                "Claim outbox events with a lease",
                (
                    S(GKB + "worker.py:ArtifactProjectionWorker.run_once"),
                    S(GKB + "catalog.py:PostgresArtifactCatalog.claim"),
                ),
            ),
            Step(
                "worker",
                "canon",
                "Read the artifact and verify its content hash",
                (S(GKB + "repository.py:KnowledgeRepository"),),
            ),
            Step(
                "worker",
                "pg",
                "Project it for search and review state, then complete the event",
                (
                    S(GKB + "projectors.py:ArtifactSearchProjector"),
                    S(GKB + "catalog.py:PostgresArtifactCatalog.complete"),
                ),
            ),
            Step(
                "client",
                "api",
                "Search, browse and read artifacts",
                (
                    R("POST /v1/gkb/search"),
                    R("GET /v1/gkb/artifacts/{artifact_id}"),
                    T("gkb_get_artifact"),
                ),
            ),
            note(
                "pg",
                "worker",
                "Host-local administration can register canonical artifacts again: the "
                "projection is rebuilt from the Markdown.",
                (S("knowledge/commands.py:gkb_reconcile"),),
            ),
        ],
    ),
]

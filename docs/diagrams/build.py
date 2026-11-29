#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate the toolkit-restructure engineering diagrams.

Every block in the diagrams is declared once in BLOCKS below: its tier, target home, the
code it is built from today, its interfaces, state and the changes it needs. Everything
numeric is measured from the working tree when the script runs:

- files and lines for each block's current code (tests excluded);
- third-party libraries, from each block's Python imports and PEP 723 script headers,
  with the pins declared by the environment that runs that code;
- OpenAPI operations and MCP tools per tier, from the committed contracts;
- Compose services per tier, from the production stack: deploy/compose.yml, the overlays
  of the parts deploy/production/parts.yaml lists, and the production overlay;
- imports that cross tier boundaries, from an AST scan of the Python packages.

The script also checks that every Python module in the services, client, MCP and agents
packages belongs to a block, so the diagrams cannot silently drift from the code. It also
renders the two level 0 concept diagrams from concept.py, so one run writes or checks every
SVG in the design. The design_diagrams CI job runs --check.

    python3 docs/diagrams/build.py           # write the SVGs
    python3 docs/diagrams/build.py --check   # fail on drift

Standard library only. The paths in BLOCKS describe main at the design baseline; when
code moves, update the block (the script fails on a missing path).
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import re
import sys
import tomllib
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from html import escape
from pathlib import Path

import concept

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
# The numeric (engineering) sheets stay with the design; they are not published.
DESIGN = ROOT / "docs/design/toolkit-restructure"
OUT = DESIGN / "diagrams"
# The dependency rules and tier map live with the blocking import-rule test in ci/.
sys.path.insert(0, str(ROOT))
import_rules = importlib.import_module("ci.import_rules")
BASELINE = "main 2140278"

CL = "contracts/client/src/geonemo/client/"
AG = "reference/orchestration/nemo/src/geonemo_agents/"

# --------------------------------------------------------------------------- tiers

TIERS = {
    "toolkit": dict(
        label="GEONEMO TOOLKIT",
        short="required in every deployment",
        sub="Required in every deployment: core (the serving code), knowledge, tools, skills and "
        "contracts. Offers geospatial knowledge, tools and skills through open APIs, and works "
        "with no pack and no reference implementation.",
        stroke="#1d5fa6",
        fill="#e9f2fc",
        ink="#123f73",
        dash=None,
    ),
    "pack": dict(
        label="PACK",
        short="optional sensor, domain or model extension",
        sub="Optional, reusable sensor, domain or model extension in `packs/`. Plugs in only "
        "through the core extension registry, and may require other packs as package "
        "dependencies.",
        stroke="#0f7d6c",
        fill="#e2f4f0",
        ink="#0b5247",
        dash=None,
    ),
    "refapp": dict(
        label="REFERENCE APPLICATION",
        short="optional, replaceable application",
        sub="Optional and replaceable: the operator console and all monitoring. It uses the "
        "toolkit APIs and the agent service API like any application. Delete it and the toolkit "
        "still works.",
        stroke="#3b8a2c",
        fill="#ecf6e6",
        ink="#245a19",
        dash="10 6",
    ),
    "reforch": dict(
        label="REFERENCE ORCHESTRATION",
        short="optional, replaceable agent orchestration",
        sub="Optional and replaceable: where agents run. The agent service, agent templates and "
        "the NeMo runtime. It serves the agent service API and uses the toolkit only through "
        "the agent APIs.",
        stroke="#3b8a2c",
        fill="#ecf6e6",
        ink="#245a19",
        dash="10 6",
    ),
    "contracts": dict(
        label="CONTRACTS",
        short="versioned APIs, schemas and client",
        sub="Required and versioned: the OpenAPI and MCP contracts, schemas and the typed "
        "client in `contracts/`. Every other part may depend on it.",
        stroke="#a87b00",
        fill="#fff7db",
        ink="#6b4e00",
        dash=None,
    ),
    "deploy": dict(
        label="DEPLOY / INFRA",
        short="compositions and shared infrastructure",
        sub="Support: the toolkit stack, shared images, development and disposable stacks, and "
        "the protected production overlay in `deploy/`.",
        stroke="#56616b",
        fill="#eff1f3",
        ink="#353d45",
        dash=None,
    ),
}
REF_TIERS = {"refapp", "reforch"}
SPLIT = "#b4361a"
PLANNED = "#8a949e"
TEXT = "#1d252c"
MUTED = "#5d6974"
SANS = "Inter, 'Segoe UI', 'Helvetica Neue', Arial, 'DejaVu Sans', sans-serif"
MONO = "'SFMono-Regular', Menlo, Consolas, 'Liberation Mono', 'DejaVu Sans Mono', monospace"

# ------------------------------------------------------------------ library metadata

IMPORT_DIST = {
    "PIL": "pillow",
    "yaml": "pyyaml",
    "pydantic_settings": "pydantic-settings",
    "upath": "universal-pathlib",
    "hydra": "hydra-core",
    "nvidia": "nvidia-nvimgcodec-cu12",
    "prometheus_client": "prometheus-client",
    "langchain_mcp_adapters": "langchain-mcp-adapters",
    "langchain_openai": "langchain-openai",
    "nemo_fabric_adapters": "nemo-fabric-adapters",
    "nemo_agents_plugin": "nemo-agents-plugin",
    "nemo_relay": "nemo-relay",
    "nemo_platform": "nemo-platform",
    "nemo_retriever": "nemo-retriever",
    "huggingface_hub": "huggingface-hub",
    "multipart": "python-multipart",
    # NeMo Platform internals, imported by the Platform image customisation.
    "nmp": "nemo-platform",
    "nemo_deployments_plugin": "nemo-platform",
    "nemo_platform_plugin": "nemo-platform",
    "triton_python_backend_utils": "triton-python-backend",
}
# Pin lookups for import names whose distribution is named differently.
PIN_ALIAS = {
    "opentelemetry": "opentelemetry-sdk",
    "cupy": "cupy-cuda13x",
    "cuvs": "cuvs-cu13",
    "cugeo": "cugeo-raster",
}
DISPLAY = {"opentelemetry": "opentelemetry-sdk", "cugeo": "cugeo-raster"}
# gpu_admission is tools/gpu_admission.py copied into the Platform image.
FIRST_PARTY = {
    "geonemo_services",
    "geonemo_services_client",
    "geonemo_tools",
    "geonemo_agents",
    "geonemo",
    "sitecustomize",
    "gpu_admission",
    # The repository's verified downloader in ci/, which the S1 bundle script imports.
    "download_verified_artifact",
    # The parts list reader in deploy/, which ci/split_openapi.py imports.
    "parts_list",
}
# Code in these environments also runs in, or is copied from, the services environment.
FALLBACK_ENVS = {"services", "clay", "workers", "tools"}

CATEGORIES = [
    ("api", "API, transport + auth"),
    ("schema", "Schemas, config + CLI"),
    ("data", "Data + storage"),
    ("geo", "Geospatial + imaging"),
    ("ml", "ML + GPU"),
    ("agents", "Agents, LLM + MCP"),
    ("obs", "Observability"),
    ("ui", "UI, docs + images"),
]
CATEGORY = {
    "fastapi": "api",
    "starlette": "api",
    "uvicorn": "api",
    "httpx": "api",
    "httpx2": "api",
    "authlib": "api",
    "python-multipart": "api",
    "pydantic": "schema",
    "pydantic-settings": "schema",
    "pyyaml": "schema",
    "jsonschema": "schema",
    "typer": "schema",
    "omegaconf": "schema",
    "hydra-core": "schema",
    "psycopg": "data",
    "pymilvus": "data",
    "pyarrow": "data",
    "boto3": "data",
    "botocore": "data",
    "pandas": "data",
    "lancedb": "data",
    "dulwich": "data",
    "universal-pathlib": "data",
    "numpy": "geo",
    "pillow": "geo",
    "rasterio": "geo",
    "pyproj": "geo",
    "shapely": "geo",
    "h3": "geo",
    "affine": "geo",
    "cugeo": "geo",
    "nvidia-nvimgcodec-cu12": "geo",
    "torch": "ml",
    "torchvision": "ml",
    "claymodel": "ml",
    "safetensors": "ml",
    "rslearn": "ml",
    "rslp": "ml",
    "xview3": "ml",
    "tensorrt": "ml",
    "cupy": "ml",
    "cuvs": "ml",
    "huggingface-hub": "ml",
    "nemo-retriever": "ml",
    "ray": "ml",
    "timm": "ml",
    "einops": "ml",
    "mcp": "agents",
    "nemo-platform": "agents",
    "deepagents": "agents",
    "langchain-mcp-adapters": "agents",
    "langchain-openai": "agents",
    "openai": "agents",
    "nemo-fabric-adapters": "agents",
    "nemo-agents-plugin": "agents",
    "nemo-relay": "agents",
    "geonemo-services-client": "api",
    "opentelemetry": "obs",
    "prometheus-client": "obs",
    "triton-python-backend": "ml",
    "docker": "api",
    "sphinx": "ui",
    "myst-parser": "ui",
    "nvidia-sphinx-theme": "ui",
    "sphinx-design": "ui",
}


NPM_CATEGORY = [
    ("openapi-fetch", "api"),
    ("@tanstack/", "api"),
    ("@ag-ui/", "agents"),
    ("@assistant-ui/", "agents"),
    ("maplibre-gl", "geo"),
    ("openseadragon", "geo"),
    ("uplot", "obs"),
]


def npm_category(name: str) -> str:
    return next((cat for prefix, cat in NPM_CATEGORY if name.startswith(prefix)), "ui")


@dataclass
class Env:
    label: str
    pyprojects: tuple[str, ...] = ()
    reqs: tuple[str, ...] = ()
    locks: tuple[str, ...] = ()  # uv.lock files: every locked package and its version
    pins: dict[str, str] = field(default_factory=dict)
    npm: str | None = None


ENVS = {
    "services": Env("geonemo-server env · uv.lock · Python 3.12-3.13", ("pyproject.toml",)),
    "tools": Env("geonemo-mcp env · MCP 2.2 · Python >=3.12", ("core/mcp/pyproject.toml",)),
    "client": Env("geonemo-client wheel · Python >=3.11", ("contracts/client/pyproject.toml",)),
    "agents": Env(
        "geonemo-agents · Platform 0.5.0 lock (nvidia-platform.lock.toml) · MCP 1.x",
        ("reference/orchestration/nemo/pyproject.toml",),
    ),
    "pipeline": Env(
        "cugeo-pipeline env · Python 3.12 · cuGeo main",
        ("packs/sentinel/pipelines/ingest/pyproject.toml",),
    ),
    "workers": Env(
        "vessel worker images · S1: hashed venv on pytorch 2.7.0-cuda12.8 · S2: AllenAI base image",
        locks=(
            "packs/maritime/images/s1-worker/uv.lock",
            "packs/maritime/images/s2-worker/uv.lock",
        ),
        reqs=("packs/maritime/images/requirements.txt",),
        pins={
            "rslearn": " (S2 base image)",
            "rslp": " (S2 base image)",
            "universal-pathlib": " (S2 base image)",
            "xview3": " (vendored model code)",
        },
    ),
    "clay": Env(
        "Clay image · tritonserver 26.09-py3 · Services code copied in",
        pins={
            "torch": "==2.8.0",
            "torchvision": "==0.23.0",
            "timm": "==1.0.22",
            "einops": "==0.8.1",
            "numpy": "==1.26.4",
            "claymodel": " (pinned source)",
        },
    ),
    "console": Env(
        "Node · Next.js · reference/application/console/package-lock.json",
        npm="reference/application/console/package.json",
    ),
    "skills": Env(
        "PEP 723 per-script envs · docs site: docs/pyproject.toml",
        ("docs/pyproject.toml",),
    ),
    "none": Env("no code yet"),
}

# --------------------------------------------------------------------------- blocks


@dataclass
class Code:
    path: str
    split: bool = False
    exclude: tuple[str, ...] = ()


@dataclass
class Block:
    id: str
    tier: str
    sheet: str
    title: str
    target: str
    brief: str
    does: str
    code: list[Code] = field(default_factory=list)
    env: str = "services"
    interfaces: list[str] = field(default_factory=list)
    state: list[str] = field(default_factory=list)
    change: list[str] = field(default_factory=list)
    libs: list[tuple[str, str]] = field(default_factory=list)  # (category, text)
    flags: list[str] = field(default_factory=list)
    planned: bool = False
    pack: str | None = None  # pack name for tier "pack"


def C(path: str, split: bool = False, exclude: tuple[str, ...] = ()) -> Code:
    return Code(path, split, exclude)


BLOCKS: list[Block] = [
    # ------------------------------------------- core/, knowledge/, tools/ (geonemo-server)
    Block(
        "core-api",
        "toolkit",
        "service",
        "Core · API process + state",
        "core/",
        "app factory, access, config, health, admin CLI",
        "The `/v1` FastAPI app factory and what every deployment needs: OIDC and API-token "
        "access, idempotency, health and per-service status, discovery, settings, PostgreSQL "
        "recovery and the `geonemo-services` admin CLI. Emits OpenTelemetry spans.",
        [
            C("core/api/app.py"),
            C("core/api/{__init__,auth,body_limit,deps,path_parameters,schemas,streaming}.py"),
            C("core/api/{authorization,discovery,health,routing,forwarding,workloads}.py"),
            C("core/access/"),
            C(
                "core/{__init__,version,tracing,error_reporting,idempotency,record_ids,health,heartbeats,monitor,conflicts,parts,durable_calls,core_schema,status_store,gpu_port,request_timing,workload_bindings,orchestration,orchestration_http}.py"
            ),
            C("core/config.py"),
            C("core/recovery/"),
            C("core/compat/"),
            C("core/runtime.py"),
            C("core/cli.py"),
        ],
        interfaces=[
            "`services-api` container: `geonemo-services api --role toolkit` on :8000; "
            "forwards the agent service's and monitoring's paths to their processes (phase 7)",
            "API: `/v1/auth`, `/v1/health`, `/v1/status`, `/v1/discovery` ({ops:/v1/auth,"
            "/v1/health,/v1/status,/v1/discovery} operations, including the GPU routes under "
            "`/v1/status/gpus`)",
            "`health-monitor` and `database-admin` containers",
            "Admin CLI: core groups `database`, `access`; `gkb` and `retrieval` come from "
            "knowledge blocks. `telemetry`, `traces`, `sentinel`, `vessel` and `agents` register "
            "through the extension registry",
        ],
        state=[
            "PostgreSQL connection settings and access records; DSNs, host paths and "
            "credentials stay backend-only (R8)"
        ],
        change=[
            "Phase 4 added the part registry (`parts.py`, R4). The agent service, monitoring, "
            "maritime and Sentinel parts attach their runtime services, API routers, admin "
            "commands and schema migrations from their own `part` modules.",
            "Phase 4: parts add their settings classes, discovery capabilities, readiness "
            "probes and route scopes through the registry (P43, P45). `config.py` keeps the "
            "settings two parts read.",
            "Phase 4: core defines the access-record and status-history tables "
            "(`core_schema.py`, P47), so a toolkit-only `database migrate` works.",
            "Phase 4 moved the status models, time-range helpers, sanitization and status "
            "pages into core. `api/health.py` reads status history through the `StatusStore` "
            "protocol. #92 moved the store into core (`status_store.py`), with the process "
            "heartbeats, so a toolkit-only deployment records status history (P225, P226).",
            "Phase 4 added core hooks: `durable_calls.py` for agents' replayable API calls, "
            "workload and control checks in `api/authorization.py`, and the trace-store links "
            "in `trace_links.py`.",
            "The toolkit moved the operational records, telemetry sanitization and trace-store links "
            "to the contracts client, so the reference parts need not import core for them.",
            "#95: core reaches the agent orchestration only through `orchestration.py`, in "
            "process or over HTTP (`orchestration_http.py`), and checks workload credentials "
            "on the toolkit's routes itself (`api/workloads.py`, P210 to P216).",
        ],
    ),
    Block(
        "catalog",
        "toolkit",
        "service",
        "Knowledge · catalog + spatial index",
        "knowledge/catalog/",
        "collections, records, PostGIS footprints, H3",
        "Collection and record catalog with PostGIS footprints and H3 spatial indexing, "
        "collection metadata and directory ingest. Sensor-neutral: product manifests arrive "
        "from packs.",
        [
            C(
                "knowledge/{__init__,catalog,collection_metadata,directory_ingest,part,settings,runtime,commands,inventory,workload_routes}.py"
            ),
            C("knowledge/api/__init__.py"),
            C("knowledge/spatial_catalog/"),
            C("knowledge/api/catalog.py"),
        ],
        interfaces=["API: `/v1/catalog` ({ops:/v1/catalog} operations)", "MCP: {tools:catalog_}"],
        state=["`catalog` schema (PostgreSQL 16 + PostGIS 3.4)"],
    ),
    Block(
        "layers",
        "toolkit",
        "service",
        "Knowledge · collection layers + ontology",
        "knowledge/layers/",
        "layer adapters, snapshots, ontology",
        "Operator-composed layer adapters, layer snapshots, corpus bindings, derived outputs "
        "and the ontology that describes collections. Adapters are composed by operators and "
        "never uploaded.",
        [C("knowledge/collection_layers/"), C("knowledge/api/layers.py")],
        interfaces=[
            "API: `/v1/ontology`, `/v1/layer-snapshots`, `/v1/layer-corpus-bindings`, "
            "`/v1/collection-descriptors`, `/v1/derived-outputs` ({ops:/v1/ontology,"
            "/v1/layer-,/v1/collection-descriptors,/v1/derived-outputs} operations)",
            "MCP: {tools:collection_layer,ontology_}",
        ],
        state=["Layer registry tables in the `catalog` schema"],
    ),
    Block(
        "gkb",
        "toolkit",
        "service",
        "Knowledge · GeoNeMo Knowledge Base (GKB)",
        "knowledge/gkb/",
        "validated reports, lineage, canonical Markdown",
        "Validated report publication with lineage into canonical GKB Markdown (one writer set "
        "per root), PostgreSQL projections for query and browse, compaction, summaries, "
        "pinned extensions and backup.",
        [
            C(
                "knowledge/gkb/{__init__,artifacts,backup,browse,catalog,compaction,connections,discovery,export,extensions,maintenance,operations,projectors,query,recovery,repository,reset,sink,summaries,worker,writer_lease}.py"
            ),
            C("knowledge/api/gkb.py"),
        ],
        interfaces=[
            "`gkb-worker`, `gkb-maintenance` and `gkb-backup` containers",
            "API: `/v1/gkb` ({opscore:/v1/gkb} toolkit operations)",
            "MCP: {tools:gkb_}",
        ],
        state=[
            "Canonical GKB Markdown root (authoritative, single writer set)",
            "`geonemo_gkb` projection schema",
            "Backup bucket through boto3 (host-local administration)",
        ],
        change=[
            "The commit API freezes a durable task's publication through core's "
            "`durable_calls.py`; the Ship evidence checks are the maritime pack's (#95, P213).",
            "Phase 4 moved the Ship visualization routes to the maritime pack's router, with "
            "the same paths. Backup and restore verify the `.operations/` directories that "
            "parts register, such as the retained Ship reports.",
            "Ship renderers still live in the maritime pack's own modules rather than a GKB "
            "renderer registry.",
        ],
    ),
    Block(
        "retrieval",
        "toolkit",
        "service",
        "Knowledge · shared retrieval",
        "knowledge/retrieval/",
        "corpora, Milvus indexes, search",
        "Dataset corpora, Milvus AiSAQ indexes, Parquet vector archives, exact and filtered "
        "search, retrieval jobs and the retrieval worker. Embeddings come from the model "
        "hosting framework; sources come through a sensor-neutral port.",
        [
            C("knowledge/embedding_retrieval/"),
            C("knowledge/api/retrieval.py"),
        ],
        interfaces=[
            "`retrieval-worker` container (Compose profile `retrieval`)",
            "API: `/v1/retrieval` ({ops:/v1/retrieval} operations)",
            "MCP: {count:retrieval_} `retrieval_*` tools",
        ],
        state=[
            "`geonemo_retrieval` schema",
            "Milvus AiSAQ collections (operator-provisioned)",
            "Parquet vector archives",
        ],
        change=[
            "`providers.py` checks workload deployments through core's workload bindings "
            "port, which the orchestration answers in process or over HTTP (P139, P214).",
            "Phase 4: `catalog.py` resolves SAFE products through the product resolver the "
            "Sentinel pack registers, and `composition.py` takes Clay's recipes from the "
            "registry. `catalog.py` still names the SAFE media type, and `models.py` holds "
            "the Nemotron codecs.",
        ],
    ),
    Block(
        "hosting",
        "toolkit",
        "service",
        "Knowledge · embeddings (model hosting)",
        "knowledge/embeddings/",
        "any encoder: profiles, gateways, adapters",
        "Hosts arbitrary embedding and encoder models. Model profiles (identity, revision, "
        "preprocessing, dimension, input types) and gateways are configuration (R3). Generic "
        "protocol adapters (OpenAI-compatible embeddings, Triton v2 tensors), the model-adapter "
        "registry and embedding setups. No model is named in code: Clay is just "
        "the model configured today.",
        [
            C(
                "knowledge/{embedding_service,embedding_models,embedding_setups,embedding_inputs,inference_gateways}.py"
            ),
            C("knowledge/api/embeddings.py"),
        ],
        interfaces=[
            "API: `/v1/embedding-setups`, `/v1/embedding-models`, `/v1/embedding-default` "
            "({ops:/v1/embedding-} operations)",
            "Model packs register their adapters through the part registry "
            "(`add_embedding_adapter`), so only parts in the parts list add them (R4)",
            "Profiles in `embedding-models.yaml` and gateways in `inference-gateways.yaml`: "
            "deployment configuration, not code",
            "Input-type registry: sensor packs add types such as `sentinel2`",
        ],
        state=["Embedding setups and defaults (access records)"],
        change=[
            "Phase 4: model packs register their adapters (`clay-triton`, `nemotron-vl`); the "
            "toolkit builds in only `openai-text` (P40). Adapters own their availability and "
            "GPU identity (P41), and input types are the toolkit's plus registered ones (P42).",
            "Phase 4: GPU admission is core's port, and the agent part attributes admissions to "
            "agents through a hook (P48).",
            "The `geonemo_services.embedding_adapters` and `inference_adapters` entry-point "
            "groups are no longer loaded: adapters come only from the parts list, and "
            "gateway protocol adapters are the toolkit's own (R4).",
        ],
    ),
    Block(
        "media",
        "toolkit",
        "service",
        "Knowledge · media + georeferencing",
        "knowledge/media/",
        "media records, inspection, georeferencing",
        "Media records and product manifests, raster inspection and generic georeferencing. "
        "Sensor-specific geolocation and display recipes plug in as adapters.",
        [
            C("knowledge/{media_inspection,manifest_media,media_service}.py"),
            C("knowledge/{media_georeferencing,media_inputs}.py"),
            C("knowledge/api/media.py"),
        ],
        interfaces=[
            "API: `/v1/media` ({opscore:/v1/media} toolkit operations)",
            "Adapter ports: georeferencing, display recipe, manifest resolver, media headers "
            "(`add_media_headers`)",
        ],
        state=["Media root and product manifests"],
        change=[
            "Phase 4: the Sentinel pack registers the annotation reader for Sentinel-1 "
            "geolocation grids (P44); the display recipe is generic.",
            "Phase 4: the media service layer (`media_service.py`) serves the media routes "
            "and Ship report staging alike (P46).",
            "The Sentinel pack serves the SAFE product-manifest route and adds the "
            "`X-GeoNemo-SAFE-*` headers to media responses through `add_media_headers` "
            ".",
        ],
    ),
    Block(
        "toolruns",
        "toolkit",
        "service",
        "Tools · async tool runs + GPU hosting",
        "tools/",
        "GPU tool runs, time sharing, GPU control",
        "Durable, idempotent asynchronous tool runs: admission, warm pools, preflight, "
        "staging and cleanup, result memory, the worker runtime contract and GPU worker "
        "launch. GPU time sharing through durable admission across controllers, and per-GPU "
        "status and control. Phase 4 extracted the lease and reconcile engine "
        "(`tools/runs/`) and the GPU job port (`gpu_jobs.py`); vessel detection is the "
        "maritime pack's tool family on them.",
        [
            C("tools/__init__.py"),
            C("tools/runs/"),
            C("tools/{gpu_admission,gpu_control,platform_jobs,gpu_jobs,part,settings}.py"),
            C("tools/platform/{__init__,errors,sdk}.py"),
            C("tools/api/{__init__,gpu}.py"),
        ],
        interfaces=[
            "The run controller runs in the maritime pack's `vessel-controller` container "
            "(`geonemo-services vessel controller`) for the vessel family",
            "API: `/v1/status/gpus` (GPU inventory; enable or disable a GPU)",
            "Launches GPU workers through the NeMo Platform Jobs API `/apis/jobs/v2`",
        ],
        state=["`geonemo_tools` schema (run records)", "Staging and input-cleanup queues"],
        change=[
            "Phase 4: the GPU job port (`gpu_jobs.py`) with NeMo Platform Jobs as its adapter, "
            "and the run controller (`tools/runs/controller.py`). NeMo Platform is shared "
            "infrastructure in `deploy/`.",
            "Run persistence stays with each family: the vessel tables are fingerprinted by "
            "the live rollout (P27), so generic run tables wait for a reviewed migration.",
        ],
    ),
    Block(
        "feeds",
        "toolkit",
        "service",
        "Core · event feeds",
        "core/events/",
        "replayable catalog and GKB event feeds",
        "Replayable event feeds for catalog and GKB changes, plus the tracing helpers that GKB "
        "operations use. Any application or agent orchestration can subscribe.",
        [
            C("core/events/{__init__,catalog,feed,gkb,models}.py"),
            C("core/api/events.py"),
            C("core/run_registry.py"),
        ],
        interfaces=[
            "API: read-only, cursor-based `/v1/events/catalog/{collection}` and "
            "`/v1/events/gkb/{project}` ({ops:/v1/events} operations), 410 `CURSOR_EXPIRED` "
            "past the seven-day retention",
            "The origin of a publication, which GKB events carry",
            "Consumed today by the reference orchestration's wakes, over HTTP with a read-only "
            "service credential",
        ],
        state=[
            "Catalog outbox in the `catalog` schema, read by collection and revision",
            "GKB event intents and per-project sequences under the canonical root's "
            "`.operations/knowledge-events/`",
        ],
        change=[
            "Phase 4 split the wake models into `events/wake_models.py` and moved managed "
            "publication to `agents/publication.py`, which #91 removed with the retired "
            "sweeps. Feeds still carry the run-trace relation from the agent service contract.",
            "Phase 7: consumers read the feeds through the API after their own position; "
            "nothing claims or acknowledges an event, and both feeds are pruned by age.",
            "The toolkit moved the source event models to the contracts client (`source_events.py`) "
            "and the event selectors, which only wakes use, to the agent service.",
        ],
    ),
    Block(
        "extensions",
        "toolkit",
        "service",
        "Core · extension registry",
        "core/extensions/",
        "the only way packs and extra routers plug in",
        "One registration point for packs and reference parts, and for links between "
        "knowledge and tools. Enabled by the deployment's operator-reviewed parts list (R4); "
        "never auto-loaded or uploaded. Packs declare the packs they require as package "
        "dependencies.",
        [],
        env="none",
        interfaces=[
            "Tool families: MCP tools, schemas, preflight, worker digests, GPU class",
            "Sensor adapters: georeferencing, display recipes, manifest resolvers, "
            "retrieval sources, embedding models",
            "API routers; each names the service whose process serves it (phase 7)",
            "GKB extensions and renderers (Ship visual reports)",
            "Admin CLI groups (`sentinel`, `vessel`, `agents`, `telemetry`, `traces`)",
            "Health checks, settings, discovery capabilities and media headers. Event "
            "consumers read the HTTP feed API instead (phase 7)",
            "Services that knowledge and tools offer each other, such as GPU admission for "
            "embedding hosting, and GKB maintenance and recovery jobs that core runs",
        ],
        state=["Registry checked against `contracts/mcp/tools-v1.json` in CI"],
        planned=True,
    ),
    # --------------------------------------------------------- toolkit components
    Block(
        "contracts",
        "contracts",
        "components",
        "Contracts",
        "contracts/",
        "OpenAPI, MCP catalog, schemas",
        "Required and versioned: OpenAPI, the scoped MCP tool catalog and the toolkit's JSON "
        "schemas, plus the typed client. What consumers and optional parts depend on. Pack "
        "contracts stay in their pack. Each contract exists once; readers use it here.",
        [
            C("contracts/{openapi/v1.json,openapi/core-v1.json,openapi/agent-service-v1.json}"),
            C("contracts/mcp/tools-v1.json"),
            C("contracts/schemas/"),
            C("contracts/{README.md,copies.toml}"),
            C("skills/contracts/geonemo-services-tools.json"),
            C("core/{openapi_baseline,agent_service_reader}.py"),
            C(CL + "agent_records.py"),
            # The orchestration port's models and the gateway model the toolkit and the agent
            # service share (#95, P210, P215).
            C(CL + "{orchestration,inference_gateways}.py"),
            C("ci/{split_openapi,check_recipes,collect_policy}.py"),
            C("contracts/tools/{check-openapi-compatibility,fetch_openapi_baseline}.py"),
        ],
        interfaces=[
            "OpenAPI v1 today: {paths} paths, {opsall} operations = {opstier:toolkit} toolkit + "
            "{opstier:refapp} reference application + {opstier:reforch} reference "
            "orchestration + {opspack:maritime} maritime pack + {opspack:sentinel} Sentinel pack",
            "MCP catalog today: {mcpall} tools = {mcptier:toolkit} toolkit + {mcptier:reforch} "
            "reference orchestration + {mcptier:pack} maritime pack",
            "Readers use `contracts/openapi/v1.json` and `mcp/tools-v1.json` there (phase 5); "
            "the GKB review schema keeps a copy for the extension manifest",
            "The agent scope schemas (`schemas/agent-scope/agent-scope-v1` to `v3`) are "
            "generated from the client's scope models",
            "Phase 6: `ci/split_openapi.py` cuts `core-v1.json` (the toolkit APIs) and "
            "`agent-service-v1.json` (with the shared run models) from `v1.json`, the union "
            "of every process's routes; since phase 7 each process serves its own (P97)",
            "The same script cuts each other part's operations into "
            "`<part folder>/openapi/<part name>-v1.json`; every operation is in exactly one "
            "file (P180, P181)",
            "The agent service contract's records, which monitoring also returns, are "
            "`geonemo.client.agent_records`",
            "Phase 6: the workflow recipe and grant policy schemas (`schemas/{recipe,policy}/`)",
        ],
        change=[
            "The GKB review schema's copy goes when the extension manifest moves to "
            "`knowledge/gkb/` with the server split.",
            "`skills/contracts/geonemo-services-tools.json` is a pinned snapshot the skills "
            "contracts test against, not a copy; merging it is #5.",
            "The agent bridge's own tool catalog is pinned in "
            "`reference/orchestration/nemo/contracts/` with the "
            "reference orchestration, not here.",
        ],
    ),
    Block(
        "mcp",
        "toolkit",
        "components",
        "Core · MCP server (geonemo-mcp)",
        "core/mcp/",
        "scoped HTTP + stdio MCP server",
        "Scoped MCP tool server over streamable HTTP and stdio. Each caller sees only the tools "
        "its injected scope grants. Also serves the tool catalog the console reads.",
        [
            C("core/mcp/src/geonemo/mcp/"),
            C("core/mcp/src/geonemo_tools/"),
            C("core/mcp_server/"),
            C("core/api/mcp_catalog.py"),
        ],
        env="tools",
        interfaces=[
            "`services-mcp` container: `geonemo-services-mcp` on :8200 `/mcp`",
            "`geonemo-tools`: scoped stdio entry point",
            "API: `/v1/console/mcp` ({ops:/v1/console} operations)",
            "{mcpall} tools: {mcptier:toolkit} toolkit, {mcptier:pack} from the maritime pack, "
            "{mcptier:reforch} agent task tools from the reference orchestration",
            "Release tags `mcp-v*` (`tools-v*` for one more release)",
        ],
        state=["Stateless; scope comes from the injected scope file"],
        change=[
            "Phase 4: the agent task tools and the vessel tools are tool families "
            "(`families.py`) that the server loads by module name and skips when missing; the "
            "tool list is unchanged.",
            "`geonemo-agents` ships a second `geonemo-tools` script (MCP 1.x). Both must read "
            "one catalog contract.",
            "Renamed `geonemo-mcp` (`geonemo.mcp`, tags `mcp-v*`). `geonemo-tools` stays an "
            "alias for one release.",
        ],
    ),
    Block(
        "client",
        "toolkit",
        "components",
        "Contracts · typed client (geonemo-client)",
        "contracts/client/",
        "typed Python client, transport, fakes",
        "Typed Python client, transport, errors and in-memory fakes for every toolkit API. Used "
        "by the MCP server, skills, the tool-run engine, the reference implementations and "
        "customer code.",
        [
            C(
                CL + "{_base,_models,_moved,agent_runs,artifacts,catalog,catalog_scan,cli,client,"
                "credentials,discovery,embedding,errors,events,fakes,gkb,gpu,layers,media,models,"
                "operational_records,retrieval,source_events,status,telemetry_sanitization,"
                "trace_links,transport}.py"
            ),
            C(CL + "__init__.py"),
            C("contracts/client/src/geonemo_services_client/__init__.py", split=True),
        ],
        env="client",
        interfaces=[
            "`geonemo` CLI",
            "Release tags `client-v*`; wheel pinned by Agents and Skills",
            "Top-level `__init__` exports the toolkit areas; the compatibility package "
            "re-exports every old name",
        ],
        change=[
            "Renamed `geonemo-client` (`geonemo.client`, class `GeoNeMoClient`). Phase 4: it "
            "attaches and exports only the toolkit's API areas, apart from `inference` "
            "(open item).",
            "The optional areas (agent, inference, workflow and wake modules; telemetry and "
            "traces; `ship`, `vessel_detection`, `sentinel`) stay modules of `geonemo-client` "
            "(P83, #99). Their target is each part's own area client on the same transport.",
            "Complete-product checks come from the `geonemo.client.complete_products` entry "
            "point; the Sentinel area provides `complete-safe`.",
            "The compatibility `geonemo_services_client` package rebuilds "
            "`GeoNemoServicesClient` with every installed area for one release.",
        ],
    ),
    Block(
        "agent-sdk",
        "reforch",
        "reference",
        "NeMo runtime · agent SDK + stdio bridge",
        "reference/orchestration/nemo/agent-sdk/",
        "agent.yaml specs, scope, stdio bridge",
        "Producer tooling for native NeMo agents: `agent.yaml` specs, scope configuration, skill "
        "loading, the stdio MCP bridge to the toolkit's agent APIs, and service and retrieval "
        "helpers for agents.",
        [
            C(
                AG
                + "{__init__,native,config,bridge,mcp_server,mcp_sessions,mcp_credentials,services,"
                "skills,retrieval,retrieval_catalog,providers}.py"
            ),
            C(AG + "cli.py"),
        ],
        env="agents",
        interfaces=[
            "`geonemo-agent new | validate | export` (the SDK half of the CLI)",
            "`geonemo-agent-tree`",
            "`geonemo-tools` stdio bridge inside agent images (MCP 1.x)",
        ],
        change=[
            "`mcp_sessions.py` and `mcp_credentials.py` lazily import "
            "`nemo_fabric_adapters` and `langchain_mcp_adapters`. Move them to the harness "
            "or behind an optional extra.",
            "`cli.py` mixes SDK commands with `package`, `publish`, `release` and `invoke`.",
        ],
    ),
    Block(
        "skills",
        "toolkit",
        "components",
        "Skills catalog",
        "skills/",
        "capability skills, OCI catalog, docs",
        "Portable Agent Skills procedures for credentials, imagery discovery, change analysis, "
        "GKB research and publishing, and report generation; validated and published as an OCI "
        "catalog; the docs site lists them. Any harness can load them. All are sensor-neutral.",
        [
            C(
                "skills/skills/geonemo-{api-credentials,mcp-credentials,imagery-discovery,"
                "change-analysis,gkb-research,gkb-publish,report-generation}/"
            ),
            C("skills/{catalog,ci,docs}/"),
        ],
        env="skills",
        interfaces=[
            "OCI catalog artifact built by `skills/catalog/Dockerfile`",
            "Validation gates: `skills-ref validate`, `skillspector scan`",
            "Pinned by Agents through `agents/skills.commit`",
            "`npx skills add <repo>` installs only these. Pack and reference skills live in "
            "their part and install from its path.",
            "The catalog image is built from `skills/` plus the deployment's parts",
        ],
        libs=[("ui", "sphinx==9.1.1"), ("ui", "OCI catalog image")],
    ),
    Block(
        "generic-agents",
        "reforch",
        "reference",
        "Reference orchestration · agent templates",
        "reference/orchestration/templates/",
        "generic roles, recipes, agent-execution skill",
        "Domain-neutral agent roles and examples, the declarative recipe and policy templates "
        "that applications fill in, and the agent-execution skill that hosted agents use for "
        "durable tasks. Only single-agent specs exist today.",
        [
            C("reference/orchestration/templates/agents/"),
            C("reference/orchestration/templates/examples/"),
            C("reference/orchestration/templates/skills/"),
        ],
        env="agents",
        interfaces=[
            "Native `agent.yaml` specs validated by the SDK",
            "New recipe and policy documents validated against `contracts/schemas/`",
        ],
        change=[
            "Phase 5 split the single catalog: the templates and the maritime agents each "
            "keep a `catalog.yaml`, and the release tooling merges them in the old order."
        ],
    ),
    # ------------------------------------------------------------- Sentinel pack
    Block(
        "sentinel-acq",
        "pack",
        "packs",
        "Sentinel pack · acquisition",
        "packs/sentinel/acquisition/",
        "CDSE planning, S3 transfer, manifests",
        "Plans and requests Sentinel-1 and Sentinel-2 products from the Copernicus Data Space "
        "(CDSE), transfers them over S3, georeferences them and installs product manifests "
        "into the toolkit catalog.",
        [
            C(
                "packs/sentinel/",
                exclude=(
                    "packs/sentinel/chips.py",
                    "packs/sentinel/products.py",
                    "packs/sentinel/manifests.py",
                    "packs/sentinel/annotation.py",
                    "packs/sentinel/resolver.py",
                    "packs/sentinel/api.py",
                    "packs/sentinel/product_manifest.py",
                    "packs/sentinel/pipelines/",
                    "packs/sentinel/client/",
                    "packs/sentinel/ci/",
                ),
            )
        ],
        interfaces=[
            "Admin CLI group `geonemo-services sentinel ...`, registered through the "
            "extension registry",
            "Host-local only; no public API route",
        ],
        state=[
            "Product manifests in the toolkit's `catalog` schema",
            "Staged products on the media root",
        ],
        change=["Phase 4: the Sentinel part registers the collector commands."],
        pack="sentinel",
    ),
    Block(
        "sentinel-media",
        "pack",
        "packs",
        "Sentinel pack · product, media + encoder input",
        "packs/sentinel/media/",
        "SAFE resolver, S1 geolocation, S2 inputs",
        "Sensor-specific handling that the toolkit calls through ports: resolving catalog records "
        "into Sentinel-1 GRD and Sentinel-2 L2A SAFE manifests, Sentinel-1 annotation geolocation "
        "grids, the Sentinel display recipe, the Sentinel-2 SAFE retrieval source, and the "
        "`sentinel2` encoder input type (L2A SAFE chip preparation) that any registered encoder "
        "can consume.",
        [
            C("packs/sentinel/resolver.py"),
            C("packs/sentinel/{chips,products,manifests,annotation}.py"),
            C("packs/sentinel/client/{__init__,sentinel}.py"),
            C("packs/sentinel/{api,product_manifest}.py"),
        ],
        interfaces=[
            "Registers georeferencing adapters, display recipes, the manifest resolver, "
            "retrieval sources and the `sentinel2` input type",
            "Media type `application/vnd.sentinel-2.safe`",
            "API: `GET /v1/media/records/{collection}/{record_id}/product-manifest` "
            "({opspack:sentinel} operation), mounted at router position 59; pinned in "
            "`packs/sentinel/openapi/sentinel-v1.json`",
            "The `X-GeoNemo-SAFE-*` media headers (`add_media_headers`), and the client's "
            "`complete-safe` checks (`geonemo.client.complete_products`)",
        ],
        change=[
            "The resolver lives under `tools/vessel_detection/` today and uses private "
            "`manifest_media` helpers.",
            "Phase 4: chip preparation is the registered `sentinel2` input type "
            "(`sentinel/chips.py`); each model supplies its chip recipe, so the Clay and "
            "Sentinel packs no longer import each other. The sensor enum is the client's "
            "`sentinel` module.",
            "Phase 4: `sentinel/annotation.py` reads Sentinel-1 annotation grids as the media "
            "service's registered annotation reader (P44).",
            "The SAFE product-manifest route, its paging and the SAFE headers moved here from "
            "knowledge's media service, and the client's SAFE checks to its `sentinel` area "
            ". Some client wire names still say SAFE.",
        ],
        pack="sentinel",
    ),
    Block(
        "clay",
        "pack",
        "packs",
        "Clay pack · Clay encoder (model integration)",
        "packs/clay/",
        "the encoder configured today; swappable",
        "The Clay v1.5 encoder as one model integration of the hosting framework: resident "
        "encoder, request adapter, Clay's per-sensor band metadata and normalisation, the Triton "
        "model and serving image. Selected by configuration; any other encoder can replace it. "
        "Services never imports Torch.",
        [
            C(
                "packs/clay/{__init__,encoder,adapter,profile,preparation,retrieval,retrieval_settings,part,settings}.py"
            ),
            C("packs/clay/images/"),
            C("packs/clay/compose/"),
            C("packs/clay/configs/"),
            C("packs/clay/ci/"),
            C("deploy/configs/clay-gateway-poc.yaml"),
            C("packs/clay/examples/"),
        ],
        env="clay",
        interfaces=[
            "Registers the `clay-triton` adapter through the part registry",
            "Triton model `clay_s2` on `tritonserver:26.09-py3`; gateway routes",
            "Configured today as profile `clay-s2` (Sentinel-2 L2A tensors) in "
            "`embedding-models.yaml`",
            "Compose overlays `packs/clay/compose/{development,poc,production}.yml`",
        ],
        change=[
            "Phase 4: the Clay part registers the adapter and the retrieval model. "
            "`preparation.py` is Clay's chip recipe for the registered `sentinel2` input "
            "type, so Clay imports no pack. `adapter.py` still accepts only that input type.",
            "`profile.py` pins one Sentinel-2 band profile. Keep Clay's band metadata per "
            "input type in this pack.",
        ],
        libs=[
            ("ml", "torchvision==0.23.0"),
            ("ml", "timm==1.0.22"),
            ("ml", "einops==0.8.1"),
            ("ui", "tritonserver:26.09-py3"),
            ("ui", "agentgateway v1.6.0 (gateway PoC)"),
        ],
        pack="clay",
    ),
    Block(
        "nemotron",
        "pack",
        "packs",
        "Nemotron pack · Nemotron VL (model integration)",
        "packs/nemotron/",
        "multimodal text and image embeddings",
        "Nemotron VL as one model integration of the hosting framework: its OpenAI-compatible "
        "embedding adapter and its shared-retrieval model, with text chunking and raster "
        "image preparation. Served by a provider gateway; selected by configuration.",
        [
            C(
                "packs/nemotron/{__init__,adapter,part,retrieval,retrieval_settings,text,raster_images}.py"
            )
        ],
        interfaces=[
            "Registers the `nemotron-vl` adapter and the `nemotron` retrieval model",
            "Configured as a profile in `embedding-models.yaml`, served through an "
            "inference gateway",
        ],
        change=[
            "Phase 4: moved out of the toolkit's embedding service and retrieval models (P40).",
        ],
        pack="nemotron",
    ),
    Block(
        "pipeline",
        "pack",
        "packs",
        "Sentinel pack · ingest pipeline (cugeo-pipeline)",
        "packs/sentinel/pipelines/ingest/",
        "batch L1B/L2A ingest, embeddings, vector stores",
        "Batch Sentinel-2 L1B and L2A ingestion, chipping, rasterisation, its own Clay "
        "embedding with Torch or TensorRT, and vector-store loading with NeMo Retriever, cuVS "
        "and LanceDB.",
        [
            C("packs/sentinel/pipelines/ingest/"),
            C("packs/sentinel/pipelines/images/ingest/"),
            C("packs/sentinel/ci/"),
        ],
        env="pipeline",
        interfaces=[
            "`cugeo-pipeline` CLI",
            "Separate environment (R6); builds from cuGeo main",
        ],
        change=[
            "Its Clay embedding (`clay_embed.py`, `clay_torch.py`, `clay_tensorrt.py`) is a "
            "mode-specific integration with its own tooling. It stays separate from the Clay "
            "pack and the hosting framework."
        ],
        libs=[
            ("geo", "cugeo-proj + cugeo-raster main"),
            ("ui", "nvidia/cuda:13.0.2 runtime image"),
        ],
        pack="sentinel",
    ),
    # ------------------------------------------------------------- maritime pack
    Block(
        "maritime-pack",
        "pack",
        "packs",
        "Maritime pack · vessel tool family + Ship",
        "packs/maritime/",
        "vessel tool family, Ship schemas + renderers",
        "Everything vessel- and ship-specific that other applications could reuse: the vessel "
        "tool family, Ship v4 schemas, Ship GKB renderers and visual reports, client models and "
        "the maritime skills.",
        [
            C(
                "packs/maritime/gkb/{__init__,ship_assets,ship_media,ship_tiles,ship_visualization}.py"
            ),
            C(
                "packs/maritime/vessel_detection/{__init__,visual_report,part,cli,controller,jobs,warm_jobs,store,postgres_store,memory,preflight,input_cleanup,worker,models,schema,runtime_contract,settings,status_probes,workload,publication,regional_evidence}.py"
            ),
            C("packs/maritime/__init__.py"),
            C("packs/maritime/api/{__init__,vessel_detection}.py"),
            C("packs/maritime/api/ship_visualization.py"),
            C("packs/maritime/schemas/"),
            C("packs/maritime/client/{__init__,ship,vessel_detection}.py"),
            C("packs/maritime/mcp/{__init__,vessel_tools}.py"),
            C("packs/maritime/skills/"),
            C("packs/maritime/compose/"),
        ],
        interfaces=[
            "API: `/v1/vessel-detection` ({ops:/v1/vessel-detection} operations), "
            "generated from the tool-family registry, plus the Ship visualization routes "
            "under `/v1/gkb/artifacts/{artifact_id}/ship-visualization` ({opspack:maritime} "
            "operations in all), pinned in `packs/maritime/openapi/maritime-v1.json`",
            "`vessel-controller` and `vessel-storage-init` containers, in the pack's Compose "
            "overlay `packs/maritime/compose/compose.yml`",
            "MCP: {mcptier:pack} vessel tools",
            "Package dependency on the Sentinel pack; its GKB extension manifest pins the Ship "
            "schema digests",
        ],
        change=[
            "Phase 4: `ship_media.py` reads media through the media service layer (P46).",
            "`ship_*` modules import private helpers such as `_sha256_file` from "
            "`visual_report.py`.",
        ],
        pack="maritime",
    ),
    Block(
        "detectors",
        "pack",
        "packs",
        "Maritime pack · S1/S2 vessel detectors",
        "packs/maritime/models/detectors/",
        "SAR and optical detector runtimes + images",
        "GPU detector runtimes: Sentinel-1 SAR (xView3-derived reference model) and Sentinel-2 "
        "(vendored AllenAI pipeline), with preprocessing, tiling, calibration, post-processing, "
        "the worker images and S1 release tooling. They run as tool runs of the vessel family.",
        [
            C(
                "packs/maritime/vessel_detection/runtime_*.py",
                exclude=("packs/maritime/vessel_detection/runtime_contract.py",),
            ),
            C("packs/maritime/vessel_detection/vendor/"),
            C("packs/maritime/images/"),
            C("packs/maritime/ci/"),
            C(
                "packs/maritime/scripts/{s1_release,s1_acceptance,prepare-s1-bundle,"
                "convert-s1-checkpoint}.py"
            ),
        ],
        env="workers",
        interfaces=[
            "Images `vessel-worker-s1` (tags `s1-worker-v*`) and the S2 worker, run as "
            "GPU jobs by the toolkit's tool-run engine",
            "Release tooling: `s1_release.py promote-worker`, S1 acceptance",
            "Requires the Sentinel pack: the S1 runtime imports `sentinel.georeferencing`",
        ],
        libs=[
            ("ui", "pytorch:2.7.0-cuda12.8-cudnn9-runtime"),
            ("ui", "allenai/sentinel2-vessel-detection"),
        ],
        pack="maritime",
    ),
    # --------------------------------------------------------------- reference
    Block(
        "control",
        "reforch",
        "reference",
        "Reference orchestration · agent service",
        "reference/orchestration/agent-service/",
        "definitions, releases, deployments, runs, tasks",
        "Agent definitions, imports and profiles, releases, deployments, instances, "
        "conversations, runs, execution tasks and inference connections: the service behind "
        "the agent service API.",
        [
            C(
                "reference/orchestration/agent-service/{__init__,admission,authorization,connections,store,postgres_store,instance_store,schema,models,failures,scope,execution,orchestration,trace_export,part,cli,legacy_workflows,settings,status_probes,service_reader,tool_requirements}.py"
            ),
            C("reference/orchestration/agent-service/mcp/{__init__,agent_tools}.py"),
            C(
                "reference/orchestration/agent-service/api/{__init__,agents,agent_definitions,agent_instances,"
                "agent_execution,inference,orchestration}.py"
            ),
            C(
                "reference/orchestration/agent-service/client/"
                "{__init__,event_wakes,agent_execution,agent_scope,inference}.py"
            ),
        ],
        interfaces=[
            "API: `/v1/agents`, `/v1/agent-definitions`, `/v1/agent-imports`, "
            "`/v1/agent-profiles`, `/v1/agent-instances` (with execution tasks), "
            "`/v1/conversations`, `/v1/deployments`, `/v1/runs`, `/v1/inference-*` "
            "({opstier:reforch} operations)",
            "MCP: {mcptier:reforch} agent task tools",
            "Contract: `contracts/openapi/agent-service-v1.json` (phase 6)",
            "Monitoring's reads: `runtime.agent_service_reader`, over HTTP where monitoring "
            "runs in its own process (`/v1/runs` filters, `/v1/run-traces`), in process in "
            "the combined role",
            "`agent-service-api` container: `geonemo-services api --role agent-service`, "
            "mounting its routers through the router extension (phase 7)",
            "Discovery capabilities `agent_service` and `inference_connections`",
            "The toolkit's operations under `/v1/orchestration/`: workload admission, durable "
            "call records, connection resolution (#95, P210)",
            "Use cases' tool requirements from `agents.use_case_roots` "
            "(`GEONEMO_AGENT_USE_CASE_ROOTS`)",
        ],
        state=[
            "`geonemo_agents` schema: releases, deployments, conversations, instances, "
            "workflow leases, wakes",
            "Inference connections and launch bindings (access records)",
        ],
        change=[
            "Phase 4: the shared run identities are in `client.agent_runs`, and the records "
            "that monitoring also returns are in `client.agent_records` (contracts). The "
            "service emits run traces through OpenTelemetry (`agents/trace_export.py`). Since "
            "#95 the toolkit's API process does not load it: it answers the toolkit's "
            "orchestration port, in process or over HTTP, and checks workload credentials "
            "only on its own routes.",
            "The maritime tools' requirements come from the maritime use case's "
            "`tool-requirements.yaml`. Some maritime names remain: route grants (P30), "
            "the retired sweeps (#91) and `ship_analyze`'s image input.",
        ],
        flags=["PHASE 7 DEFERRED"],
    ),
    Block(
        "local",
        "reforch",
        "reference",
        "NeMo runtime · controller + schedulers",
        "reference/orchestration/nemo/controller/",
        "headless NeMo Platform, scheduler, wakes",
        "Today's execution path: agent deployments on a private headless NeMo Platform, "
        "durable execution tasks, and event wakes.",
        [
            C(
                "reference/orchestration/agent-service/{platform,jobs,controller,execution_operations}.py"
            ),
            C(
                "reference/orchestration/agent-service/nemo_platform/"
                "{__init__,ports,models,compatibility,gateway_stream,errors,sdk,job_capabilities}.py"
            ),
            C(
                "reference/orchestration/agent-service/events/"
                "{__init__,wakes,store,wake_models,cursors,feed_access,selectors}.py"
            ),
            C("reference/orchestration/compose/"),
        ],
        interfaces=[
            "`agent-controller` container (`geonemo-services agents controller`)",
            "Platform APIs called here: `/apis/agents`, `/apis/files`, `/apis/inference-gateway`",
        ],
        state=["Workflow leases and wakes in `geonemo_agents`"],
        change=[
            "Uses the shared NeMo Platform in `deploy/`, which also runs the toolkit's GPU tool "
            "runs (`/apis/jobs`)."
        ],
    ),
    Block(
        "providers",
        "reforch",
        "reference",
        "Helix runtime",
        "reference/orchestration/helix/",
        "planned; not in this repository",
        "Runs reference agents on Helix instead of the local NeMo Platform. Scope is to be "
        "agreed with its owners.",
        [],
        env="none",
        interfaces=[
            "Serves the same agent service API",
            "Chosen by deployment configuration, never by code changes (R3)",
        ],
        planned=True,
        flags=["HELIX DEFERRED"],
    ),
    Block(
        "harness",
        "reforch",
        "reference",
        "NeMo runtime · Fabric, DeepAgents, Relay",
        "reference/orchestration/nemo/runtime/",
        "runtime images, Fabric/DeepAgents, Relay",
        "Locked Platform 0.5 toolchain and agent runtime images, Fabric and DeepAgents "
        "compatibility, Relay trace context, direct inference, and the `package`, `publish`, "
        "`release` and `invoke` commands.",
        [
            C(
                AG + "{packaging,package_compat,fabric_compat,deepagents_compat,native_entrypoint,"
                "direct_inference,trace_context,runtime,remote}.py"
            ),
            C("reference/orchestration/nemo/src/sitecustomize.py"),
            C("reference/orchestration/nemo/platform/"),
            C("reference/orchestration/nemo/nvidia-platform.lock.toml"),
            C("reference/orchestration/nemo/skills.commit"),
            C("reference/orchestration/nemo/scripts/"),
        ],
        env="agents",
        interfaces=[
            "`geonemo-runtime` entry point inside role images",
            "`geonemo-agent package | publish | release | invoke`",
            "Runtime images built from `reference/orchestration/nemo/platform/Dockerfile`",
        ],
        libs=[("ui", "nmp-api:0.5.0 base image")],
    ),
    Block(
        "monitoring",
        "refapp",
        "reference",
        "Reference application · monitoring",
        "reference/application/monitoring/",
        "telemetry, traces, fleet monitoring, run reports",
        "Telemetry and error intake and query, OpenTelemetry trace storage with Phoenix links "
        "and repair, agent fleet and per-instance monitoring, and trace backfill. Reads the "
        "toolkit's OpenTelemetry spans and open APIs, and the agent service API.",
        [
            C(
                "reference/application/monitoring/",
                exclude=("reference/application/monitoring/docs/",),
            ),
            C("reference/application/compose/"),
        ],
        interfaces=[
            "`monitoring-api` container: `geonemo-services api --role monitoring` (phase 7)",
            "`telemetry-retention`, `agent-monitor`, `dcgm-exporter` and `phoenix` "
            "containers, in `reference/application/compose/compose.yml` with the console",
            "API: `/v1/telemetry`, `/v1/agent-traces`, `/v1/agent-monitoring` "
            "({opstier:refapp} operations), pinned in `openapi/monitoring-v1.json`",
            "OTLP export to Phoenix",
            "Admin CLI groups `telemetry` and `traces`",
        ],
        state=["`geonemo_telemetry` schema (name configurable)", "Phoenix trace store"],
        change=[
            "Phase 4: monitoring imports the agent records (now `client.agent_records`) and gets "
            "the run store from the agent part, so it no longer imports the agent service. "
            "Phase 6: it reads agents, deployments and runs only through the agent service's "
            "reader port, with the API's operations and models. Phase 7 runs its API in its "
            "own process, and #96 gives that process an HTTP reader with a self-issued, "
            "read-only credential.",
        ],
    ),
    Block(
        "console",
        "refapp",
        "reference",
        "Reference application · Agent Console",
        "reference/application/console/",
        "Next.js operator console",
        "Next.js operator console with a backend-for-frontend allowlist: catalog maps, GKB "
        "browse, embeddings, ingest, runs, telemetry, agents and chat.",
        [
            C(
                "reference/application/console/app/{agents,api,catalog,embeddings,gkb,ingest,login,runs,settings,"
                "skills-tools,status,telemetry}/"
            ),
            C("reference/application/console/app/vessel-reports/"),
            C("reference/application/console/app/{layout,page}.tsx"),
            C("reference/application/console/{components,lib,plugins}/"),
            C("reference/application/console/ci/"),
            C("reference/application/console/proxy.ts"),
            C("reference/application/console.Dockerfile"),
            C("reference/application/console/compose.yml"),
        ],
        env="console",
        interfaces=[
            "`console` container",
            "Typed API calls generated from OpenAPI (`openapi-typescript`, `openapi-fetch`)",
            "AG-UI chat stream to agents",
        ],
        change=[
            "Navigation comes from capability discovery (`lib/navigation.ts`); a page whose "
            'capability is missing shows "Not available in this deployment".',
            "Vessel reports are the first plugin (`plugins/`), enabled by the "
            "`vessel_detection` capability. In-page links to gated pages and the GKB Ship view "
            "are not gated yet.",
        ],
    ),
    Block(
        "maritime-agents",
        "reforch",
        "reference",
        "Reference orchestration · maritime agents",
        "reference/orchestration/maritime/",
        "vessel roles, sweeps, missions, grants",
        "Today's use case on the reference orchestration: vessel observer and fusion roles, "
        "and the collection sweeps, regional missions and grants bound to them. Its console "
        "view is part of the reference application.",
        [
            C("reference/orchestration/maritime/agents/"),
            C("reference/orchestration/maritime/recipes/"),
            C("reference/orchestration/maritime/tool-requirements.yaml"),
        ],
        env="none",
        interfaces=[
            "Needs the `maritime` and `sentinel` packs in the deployment's parts list",
            "Recipes for the live collection sweep and regional mission roles (phase 6); the "
            "code-driven schedulers were already retired and #91 removes them",
            "`tool-requirements.yaml` (`geonemo.tool-requirements/v1`): the skills and tools "
            "each maritime tool needs. The agent service loads it from `agents.use_case_roots`; "
            "the server image copies it to `/app/orchestration/maritime/`",
        ],
        change=["Role release archives must stay byte-identical after the move."],
    ),
    Block(
        "deploy",
        "deploy",
        "reference",
        "Compositions + production",
        "deploy/",
        "toolkit stack, images, environments",
        "`compose.yml` for the toolkit stack, shared state images, the `development/` and "
        "`disposable/` stacks, and the protected `production/` overlay with its parts list and "
        "rollout, canary and cleanup tooling. Packs and reference parts bring their own Compose "
        "overlays.",
        [
            C("deploy/*.yml"),
            C("deploy/registry-auth.empty.json"),
            C("deploy/compose_files.py"),
            C("deploy/{development,disposable,production}/"),
            C("deploy/images/"),
            C("deploy/configs/gateway-poc.yaml"),
        ],
        interfaces=[
            "{compose} Compose services in production today: {composetier:toolkit} toolkit, "
            "{composetier:pack} maritime pack, {composetier:refapp} reference application, "
            "{composetier:reforch} reference orchestration, {composetier:deploy} infrastructure",
            "Each deployment's `parts.yaml` picks its packs and reference parts. "
            "`deploy/compose_files.py` adds their Compose overlays; a listed part that is "
            "missing fails a production deployment. Core loads the same list (P135).",
            "Server processes extend the shared environment in `deploy/templates.yml`",
            "Production: protected `main` pipeline, immutable digests, host and lease checks. "
            "The Compose project, volumes and registry paths keep their names.",
        ],
        libs=[
            ("ui", "postgres 16 + PostGIS 3.4"),
            ("ui", "milvusdb/milvus"),
            ("ui", "arizephoenix/phoenix:version-19.4.0"),
            ("ui", "nginx"),
            ("ui", "dcgm-exporter 4.4.1"),
            ("ui", "nemo-platform/nmp-api:0.5.0 image"),
        ],
        flags=["SHARED PLATFORM"],
    ),
]

# Packs and the packs they may import (declared as package dependencies). Acyclic.
PACKS = {
    "clay": dict(
        requires=[],
        title="PACK · packs/clay/ · model",
        sub="A model integration for knowledge's embedding hosting: the encoder configured today. "
        "Swappable by configuration; requires no other pack.",
    ),
    "nemotron": dict(
        requires=[],
        title="PACK · packs/nemotron/ · model",
        sub="A model integration for knowledge's embedding hosting: Nemotron VL text and image "
        "embeddings. Requires no other pack.",
    ),
    "sentinel": dict(
        requires=[],
        title="PACK · packs/sentinel/",
        sub="Sentinel-1 and Sentinel-2: CDSE acquisition, SAFE product and media adapters, the "
        "`sentinel2` encoder input and the batch ingest pipeline. Requires no other pack.",
    ),
    "maritime": dict(
        requires=["sentinel"],
        title="PACK · packs/maritime/",
        sub="Vessels and ships: the vessel tool family, S1/S2 detectors, Ship v4 schemas and "
        "renderers, maritime skills. Requires the `sentinel` pack.",
    ),
}

BY_ID = {b.id: b for b in BLOCKS}

# Contract and runtime classification. Unknown entries fail the build.
API_TIER = [
    ("/v1/agent-traces", "refapp"),
    ("/v1/agent-instance-monitoring", "reforch"),
    ("/v1/agent-monitoring", "refapp"),
    ("/v1/agent", "reforch"),
    ("/v1/conversations", "reforch"),
    ("/v1/deployments", "reforch"),
    ("/v1/runs", "reforch"),
    ("/v1/run-traces", "reforch"),
    ("/v1/vessel-detection", "pack"),
    ("/v1/auth", "toolkit"),
    ("/v1/catalog", "toolkit"),
    ("/v1/collection-descriptors", "toolkit"),
    ("/v1/console", "toolkit"),
    ("/v1/derived-outputs", "toolkit"),
    ("/v1/discovery", "toolkit"),
    ("/v1/embedding-", "toolkit"),
    ("/v1/events", "toolkit"),
    ("/v1/gkb/artifacts/{artifact_id}/ship-visualization", "pack"),
    ("/v1/gkb", "toolkit"),
    ("/v1/health", "toolkit"),
    ("/v1/inference-", "reforch"),
    ("/v1/layer-", "toolkit"),
    ("/v1/media/records/{collection}/{record_id}/product-manifest", "pack"),
    ("/v1/media", "toolkit"),
    ("/v1/ontology", "toolkit"),
    ("/v1/retrieval", "toolkit"),
    ("/v1/status", "toolkit"),
    ("/v1/telemetry", "refapp"),
]
# Which pack serves each pack operation.
API_PACK = [
    ("/v1/vessel-detection", "maritime"),
    ("/v1/gkb/artifacts/{artifact_id}/ship-visualization", "maritime"),
    ("/v1/media/records/{collection}/{record_id}/product-manifest", "sentinel"),
]
TOOL_TIER = [
    ("vessel_detection_", "pack"),
    ("sentinel_", "pack"),
    ("agent_task_", "reforch"),
    ("catalog_", "toolkit"),
    ("collection_layer", "toolkit"),
    ("gkb_", "toolkit"),
    ("ontology_", "toolkit"),
    ("retrieval_", "toolkit"),
]
COMPOSE = {
    "services-api": ("toolkit", "core-api"),
    "agent-service-api": ("reforch", "control"),
    "monitoring-api": ("refapp", "monitoring"),
    "services-mcp": ("toolkit", "mcp"),
    "gkb-worker": ("toolkit", "gkb"),
    "gkb-maintenance": ("toolkit", "gkb"),
    "gkb-backup": ("toolkit", "gkb"),
    "retrieval-worker": ("toolkit", "retrieval"),
    "health-monitor": ("toolkit", "core-api"),
    "telemetry-retention": ("refapp", "monitoring"),
    "database-admin": ("toolkit", "core-api"),
    "vessel-controller": ("pack", "maritime-pack"),
    "vessel-storage-init": ("pack", "maritime-pack"),
    "agent-controller": ("reforch", "local"),
    "agent-monitor": ("refapp", "monitoring"),
    "console": ("refapp", "console"),
    "nemo-platform": ("deploy", "deploy"),
    "postgres": ("deploy", "deploy"),
    "phoenix": ("refapp", "monitoring"),
    "dcgm-exporter": ("refapp", "monitoring"),
    "web-ingress": ("deploy", "deploy"),
}

# ------------------------------------------------------------------ measurement


def brace(pattern: str) -> list[str]:
    m = re.search(r"\{([^{}]*)\}", pattern)
    if not m:
        return [pattern]
    out = []
    for alt in m.group(1).split(","):
        out.extend(brace(pattern[: m.start()] + alt + pattern[m.end() :]))
    return out


SKIP_DIRS = {
    "tests",
    "test",
    "script_tests",
    "node_modules",
    "__pycache__",
    ".next",
    "e2e",
    "fixtures",
    "generated",
    "site",
}
CODE_EXT = {".py", ".ts", ".tsx", ".js", ".mjs", ".sh"}


def is_test(p: Path) -> bool:
    n = p.name
    return (
        n.startswith("test_")
        or n == "conftest.py"
        or ".test." in n
        or ".spec." in n
        or n.endswith("_test.py")
    )


def files_for(code: Code) -> list[Path]:
    found: list[Path] = []
    for pat in brace(code.path):
        hits = sorted(ROOT.glob(pat)) if any(c in pat for c in "*?[") else [ROOT / pat]
        hits = [h for h in hits if h.exists()]
        if not hits:
            raise SystemExit(f"diagram data is stale: {pat} does not exist")
        for h in hits:
            if h.is_dir():
                for f in sorted(h.rglob("*")):
                    rel = f.relative_to(h).parts
                    if (
                        f.is_file()
                        and not any(p in SKIP_DIRS for p in rel[:-1])
                        and not is_test(f)
                        and not f.name.startswith(".")
                    ):
                        found.append(f)
            elif not is_test(h):
                found.append(h)
    excluded = {ROOT / e for e in code.exclude if not e.endswith("/")}
    folders = [ROOT / e for e in code.exclude if e.endswith("/")]
    return [f for f in found if f not in excluded and not any(d in f.parents for d in folders)]


def line_count(f: Path) -> int:
    if f.suffix not in CODE_EXT and f.name != "Dockerfile" and not f.name.endswith(".Dockerfile"):
        return 0
    try:
        return len(f.read_text(encoding="utf-8").splitlines())
    except UnicodeDecodeError:
        return 0


def py_imports(f: Path) -> set[str]:
    """Top-level absolute imports, excluding sibling modules of a script directory."""
    tree = ast.parse(f.read_text(encoding="utf-8"))
    mods = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and n.level == 0 and n.module:
            mods.add(n.module.split(".")[0])
        elif isinstance(n, ast.Import):
            mods.update(a.name.split(".")[0] for a in n.names)
    return {
        m
        for m in mods
        if not (f.parent / f"{m}.py").exists() and not (f.parent / m / "__init__.py").exists()
    }


def pep723(f: Path) -> list[str]:
    text = f.read_text(encoding="utf-8")
    m = re.search(r"^# /// script\n(.*?)^# ///", text, re.S | re.M)
    if not m:
        return []
    body = "\n".join(line[2:] for line in m.group(1).splitlines())
    return tomllib.loads(body).get("dependencies", [])


REQ = re.compile(r"^\s*([A-Za-z0-9_.-]+)(\[[^\]]*\])?\s*(.*?)\s*(;.*)?$")


def norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def parse_req(spec: str) -> tuple[str, str]:
    if " @ " in spec:
        name, url = spec.split(" @ ", 1)
        sha = re.search(r"@([0-9a-f]{7,40})", url)
        return norm(name), f" @{sha.group(1)[:7]}" if sha else " @git"
    m = REQ.match(spec)
    return norm(m.group(1)), (m.group(3) or "").replace(" ", "")


def env_pins(env: Env) -> dict[str, str]:
    pins: dict[str, str] = {}
    for p in env.pyprojects:
        data = tomllib.loads((ROOT / p).read_text())["project"]
        specs = list(data.get("dependencies", []))
        for group in data.get("optional-dependencies", {}).values():
            specs.extend(group)
        for s in specs:
            name, pin = parse_req(s)
            pins.setdefault(name, pin)
    for lock in env.locks:
        for package in tomllib.loads((ROOT / lock).read_text())["package"]:
            source = package.get("source", {})
            if "virtual" in source or "editable" in source:
                continue
            reference = source.get("url") or source.get("git") or ""
            sha = re.search(r"([0-9a-f]{40})", reference)
            pin = f" @{sha.group(1)[:7]}" if sha else f"=={package['version']}"
            pins.setdefault(norm(package["name"]), pin)
    for r in env.reqs:
        for line in (ROOT / r).read_text().splitlines():
            line = line.split("#")[0].strip().rstrip("\\").strip()
            if line and not line.startswith("-"):
                name, pin = parse_req(line)
                pins.setdefault(name, pin)
    pins.update(env.pins)
    return pins


LOCK = tomllib.loads((ROOT / "reference/orchestration/nemo/nvidia-platform.lock.toml").read_text())
ENVS["agents"].pins.update(
    {
        "nemo-fabric-adapters": f"=={LOCK['fabric_version']}",
        "deepagents": f" (Fabric adapter {LOCK['fabric_deepagents_adapter_version']})",
        "nemo-relay": f"=={LOCK['relay_version']}",
        "nemo-agents-plugin": f" (Platform {LOCK['platform_release']})",
        "langchain-mcp-adapters": f" (Platform {LOCK['platform_release']})",
        "fastapi": f" (Platform {LOCK['platform_release']} image)",
    }
)


@dataclass
class Measured:
    files: int
    lines: int
    per_code: list[tuple[int, int]]
    libs: dict[str, list[str]]  # category -> rendered library strings
    py_files: list[Path]


def measure(block: Block) -> Measured:
    env = ENVS[block.env]
    pins = env_pins(env)
    fallback = env_pins(ENVS["services"])
    per_code, py_files, all_files = [], [], []
    imports: set[str] = set()
    script_imports: set[str] = set()
    script_deps: list[str] = []
    for code in block.code:
        fs = files_for(code)
        per_code.append((len(fs), sum(line_count(f) for f in fs)))
        all_files.extend(fs)
        for f in fs:
            if f.suffix == ".py":
                py_files.append(f)
                deps = pep723(f)
                if deps:
                    script_deps += deps
                    script_imports |= py_imports(f)
                else:
                    imports |= py_imports(f)
    script_pins = dict(parse_req(s) for s in script_deps)
    stdlib = set(sys.stdlib_module_names)
    libs: dict[str, list[str]] = defaultdict(list)
    seen: set[str] = set()
    tagged = [(m, False) for m in sorted(imports, key=str.lower)] + [
        (m, True) for m in sorted(script_imports - imports, key=str.lower)
    ]
    for mod, from_script in tagged:
        if mod in stdlib or mod == "__future__" or (mod == "cugeo" and block.env == "pipeline"):
            continue
        if mod in FIRST_PARTY:
            if mod == "geonemo_services_client" and block.id != "client":
                libs["api"].append("geonemo-services-client (first-party)")
            continue
        dist = IMPORT_DIST.get(mod, norm(mod))
        if dist in seen:
            continue
        if dist not in CATEGORY:
            raise SystemExit(f"{block.id}: no library category for import {mod!r} ({dist})")
        key = PIN_ALIAS.get(dist, dist)
        if from_script:
            pin = script_pins.get(key, "")
        elif key in pins:
            pin = pins[key]
        else:
            pin = fallback.get(key, "") if block.env in FALLBACK_ENVS else ""
        libs[CATEGORY[dist]].append(DISPLAY.get(dist, dist) + pin)
        seen.add(dist)
    for spec in sorted(set(script_deps)):
        name, pin = parse_req(spec)
        if name in seen:
            continue
        libs[CATEGORY.get(name, "geo")].append(f"{name}{pin}")
        seen.add(name)
    if env.npm:
        pkg = json.loads((ROOT / env.npm).read_text())
        for name, ver in pkg["dependencies"].items():
            libs[npm_category(name)].append(f"{name} {ver}")
    for cat, text in block.libs:
        libs[cat].append(fill_lock(text))
    return Measured(len(all_files), sum(n for _, n in per_code), per_code, dict(libs), py_files)


def fill_lock(text: str) -> str:
    return re.sub(r"\{lock:([a-z_]+)\}", lambda m: str(LOCK[m.group(1)]), text)


def classify(value: str, rules: list[tuple[str, str]], what: str) -> str:
    for prefix, tier in rules:
        if value.startswith(prefix):
            return tier
    raise SystemExit(f"no tier rule for {what} {value!r}; add one to the diagram data")


def contract_stats() -> dict:
    spec = json.loads((ROOT / "contracts/openapi/v1.json").read_text())
    ops: list[tuple[str, str]] = []
    detail: list[tuple[str, str, str, str]] = []
    for path, item in spec["paths"].items():
        for method, op in item.items():
            if method in {"get", "post", "put", "patch", "delete"}:
                tier = classify(path, API_TIER, "API path")
                ops.append((path, tier))
                detail.append((method, path, tier, op.get("summary", "")))
    catalog = json.loads((ROOT / "contracts/mcp/tools-v1.json").read_text())
    tools = [
        t if isinstance(t, str) else t["name"]
        for t in json.loads((ROOT / "contracts/mcp/tools-v1.json").read_text())["tools"]
    ]
    return dict(
        paths=len(spec["paths"]),
        ops=ops,
        packs=Counter(
            classify(path, API_PACK, "pack API path") for path, tier in ops if tier == "pack"
        ),
        ops_detail=detail,
        resources=list(catalog.get("resources", [])),
        tools=[(t, classify(t, TOOL_TIER, "MCP tool")) for t in tools],
    )


def compose_files() -> list[str]:
    """The production stack's Compose files, from its parts list (deploy/compose_files.py)."""
    spec = importlib.util.spec_from_file_location("compose_files", ROOT / "deploy/compose_files.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.stack("production", ["deploy/production/compose.yml"], require=True)


def compose_services() -> dict[str, dict]:
    """Parse Compose files without PyYAML: we only need service names and a few keys."""
    services: dict[str, dict] = {}
    for f in compose_files():
        text = (ROOT / f).read_text().splitlines()
        in_services, current = False, None
        for line in text:
            if re.match(r"^services:\s*$", line):
                in_services = True
                continue
            if in_services and re.match(r"^\S", line):
                in_services = False
            if not in_services:
                continue
            m = re.match(r"^  ([A-Za-z0-9_.-]+):\s*(!\w+)?\s*$", line)
            if m:
                current = services.setdefault(m.group(1), {"file": f})
                continue
            if current is None:
                continue
            m = re.match(r"^    (image|command|profiles):\s*(.*)$", line)
            if m:
                key = m.group(1)
                if key not in current:
                    current[key] = m.group(2).strip()
                    current["_list"] = key if not m.group(2).strip() else None
                else:
                    current["_list"] = None
                continue
            m = re.match(r"^      - (.*)$", line)
            if m and current.get("_list"):
                key = current["_list"]
                item = m.group(1).strip().strip("'\"")
                current[key] = (current[key] + " " + item).strip()
                continue
            if re.match(r"^    \S", line):
                current["_list"] = None
    for name in services:
        if name not in COMPOSE:
            raise SystemExit(f"no tier for Compose service {name!r}; add it to COMPOSE")
    return services


# ------------------------------------------------------------- coverage + imports


def package_files() -> list[Path]:
    # The import-rule scan: the server, its parts, the client, the MCP server and the agents.
    out = [f for _, f in import_rules.scanned_files(import_rules.load(ROOT), ROOT)]
    out.append(ROOT / "reference/orchestration/nemo/src/sitecustomize.py")
    out += [
        f
        for f in sorted((ROOT / "packs/sentinel/pipelines/ingest").rglob("*.py"))
        if "tests" not in f.relative_to(ROOT / "packs/sentinel/pipelines/ingest").parts
        and not is_test(f)
    ]
    return out


@dataclass
class Ownership:
    owner: dict[Path, list[tuple[str, bool]]]  # file -> [(block id, split)]

    def tier(self, f: Path) -> str | None:
        claims = self.owner.get(f)
        if not claims:
            return None
        if any(split for _, split in claims):
            return "split"
        return BY_ID[claims[0][0]].tier

    def label(self, f: Path) -> str | None:
        """Tier, with the pack name for pack modules (for example `pack:sentinel`)."""
        tier = self.tier(f)
        if tier == "pack":
            return f"pack:{BY_ID[self.owner[f][0][0]].pack}"
        return tier

    def rule_label(self, f: Path) -> str | None:
        """Label for the dependency rules: toolkit modules by folder (core, knowledge, ...)."""
        label = self.label(f)
        if label in {"toolkit", "contracts"}:
            return BY_ID[self.owner[f][0][0]].target.split("/")[0]
        return label


def ownership() -> Ownership:
    owner: dict[Path, list[tuple[str, bool]]] = defaultdict(list)
    for b in BLOCKS:
        for code in b.code:
            for f in files_for(code):
                owner[f].append((b.id, code.split))
    problems = []
    for f in package_files():
        claims = owner.get(f, [])
        if not claims:
            problems.append(f"unassigned: {f.relative_to(ROOT)}")
        elif len(claims) > 1 and not all(s for _, s in claims):
            problems.append(
                f"assigned twice without a split mark: {f.relative_to(ROOT)} "
                f"{[c for c, _ in claims]}"
            )
    if problems:
        raise SystemExit("module ownership check failed:\n  " + "\n  ".join(problems))
    return Ownership(owner)


def cross_tier_imports(own: Ownership) -> list[tuple[Path, str, str, str]]:
    """Imports that break rule R1, including function-local ones.

    The rules, the tier map and the scan come from `ci/import_rules.py` and
    `ci/boundaries/`, which the blocking import-rule test also uses. This function also
    checks that the tier map agrees with the block list, so the diagrams and the test
    describe the same boundaries. Returns (source file, imported module, target label,
    source label).
    """
    config = import_rules.load(ROOT)
    problems = []
    for _, f in import_rules.scanned_files(config, ROOT):
        rel = f.relative_to(ROOT).as_posix()
        mapped, blocks = import_rules.label(config, rel), own.rule_label(f)
        if blocks is not None and mapped != blocks:
            problems.append(f"{rel}: blocks say {blocks}, ci/boundaries/tiers.toml says {mapped}")
    for name, spec in PACKS.items():
        if sorted(spec["requires"]) != sorted(config.packs.get(name, [])):
            problems.append(f"pack {name}: requirements differ from ci/boundaries/tiers.toml")
    if problems:
        raise SystemExit("tier map and blocks disagree:\n  " + "\n  ".join(problems))
    found, _ = import_rules.violations(config, ROOT)
    return [(ROOT / path, module, dst, src) for path, module, src, dst in found]


# ------------------------------------------------------------------- text layout

NARROW = set("il.,:;|!'`ijI ")
SEMI = set('frt()[]{}/-"')
WIDE = set("mwMW@%&")


def tw(s: str, size: float, mono: bool = False, bold: bool = False) -> float:
    """Conservative width estimate (DejaVu metrics, the widest common fallback)."""
    if mono:
        return len(s) * size * 0.603
    w = 0.0
    for ch in s:
        if ch == " ":
            w += 0.32
        elif ch in NARROW:
            w += 0.29
        elif ch in SEMI:
            w += 0.41
        elif ch in WIDE:
            w += 0.93
        elif ch.isupper():
            w += 0.72
        elif ch.isdigit():
            w += 0.64
        else:
            w += 0.6
    return w * size * (1.13 if bold else 1.0)


def tokens(s: str, all_mono: bool = False) -> list[tuple[str, bool]]:
    out: list[tuple[str, bool]] = []
    parts = [s] if all_mono else s.split("`")
    for i, part in enumerate(parts):
        mono = all_mono or i % 2 == 1
        if not part:
            continue
        pattern = r"[^ /,|]*[ /,|]+|[^ /,|]+" if mono else r"\S+\s*|\s+"
        out.extend((c, mono) for c in re.findall(pattern, part))
    return out


def wrap(
    s: str, size: float, maxw: float, bold: bool = False, all_mono: bool = False
) -> list[list[tuple[str, bool]]]:
    lines: list[list[tuple[str, bool]]] = []
    cur: list[tuple[str, bool]] = []
    curw = 0.0
    for text, mono in tokens(s, all_mono):
        w = tw(text, size, mono, bold)
        if cur and curw + tw(text.rstrip(), size, mono, bold) > maxw:
            lines.append(cur)
            cur, curw = [], 0.0
            text = text.lstrip()
            w = tw(text, size, mono, bold)
        while w > maxw and len(text) > 1:
            n = max(1, int(len(text) * maxw / w) - 1)
            if cur:
                lines.append(cur)
            lines.append([(text[:n], mono)])
            cur, curw = [], 0.0
            text = text[n:]
            w = tw(text, size, mono, bold)
        if text:
            cur.append((text, mono))
            curw += w
    if cur:
        lines.append(cur)
    return lines or [[("", False)]]


def merge(line: list[tuple[str, bool]]) -> list[tuple[str, bool]]:
    out: list[tuple[str, bool]] = []
    for text, mono in line:
        if out and out[-1][1] == mono:
            out[-1] = (out[-1][0] + text, mono)
        else:
            out.append((text, mono))
    if out:
        out[-1] = (out[-1][0].rstrip(), out[-1][1])
    return out


def line_width(line, size, bold=False) -> float:
    return sum(tw(t, size, m, bold) for t, m in merge(line))


# ----------------------------------------------------------------------- SVG


class Svg:
    def __init__(self) -> None:
        self.parts: list[str] = []

    def add(self, s: str) -> None:
        self.parts.append(s)

    def rect(self, x, y, w, h, fill="none", stroke="none", sw=1.0, rx=0, dash=None, opacity=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        o = f' fill-opacity="{opacity}"' if opacity is not None else ""
        self.add(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" '
            f'fill="{fill}"{o} stroke="{stroke}" stroke-width="{sw}"{d}/>'
        )

    def line(self, x1, y1, x2, y2, stroke=TEXT, sw=1.6, dash=None, marker=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        m = f' marker-end="url(#{marker})"' if marker else ""
        self.add(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{stroke}" stroke-width="{sw}"{d}{m}/>'
        )

    def path(self, d, stroke=TEXT, sw=1.6, dash=None, marker=None, fill="none"):
        da = f' stroke-dasharray="{dash}"' if dash else ""
        m = f' marker-end="url(#{marker})"' if marker else ""
        self.add(f'<path d="{d}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{da}{m}/>')

    def text(
        self,
        x,
        y,
        s,
        size,
        fill=TEXT,
        bold=False,
        mono=False,
        anchor="start",
        italic=False,
        spacing=None,
    ):
        attrs = [f'x="{x:.1f}"', f'y="{y:.1f}"', f'font-size="{size}"', f'fill="{fill}"']
        if mono:
            attrs.append('class="m"')
        if bold:
            attrs.append('font-weight="700"')
        if italic:
            attrs.append('font-style="italic"')
        if anchor != "start":
            attrs.append(f'text-anchor="{anchor}"')
        if spacing:
            attrs.append(f'letter-spacing="{spacing}"')
        self.add(f"<text {' '.join(attrs)}>{escape(s)}</text>")

    def rich(self, x, y, line, size, fill=TEXT, bold=False, mono_fill=None, anchor="start"):
        attrs = [
            f'x="{x:.1f}"',
            f'y="{y:.1f}"',
            f'font-size="{size}"',
            f'fill="{fill}"',
            'xml:space="preserve"',
        ]
        if bold:
            attrs.append('font-weight="700"')
        if anchor != "start":
            attrs.append(f'text-anchor="{anchor}"')
        body = ""
        for text, mono in merge(line):
            if mono:
                mf = f' fill="{mono_fill}"' if mono_fill else ""
                body += f'<tspan class="m"{mf}>{escape(text)}</tspan>'
            else:
                body += escape(text)
        self.add(f"<text {' '.join(attrs)}>{body}</text>")

    def document(self, w, h, title, desc) -> str:
        markers = "".join(
            f'<marker id="{name}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
            f'markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" '
            f'fill="{color}"/></marker>'
            for name, color in [
                ("a-dark", TEXT),
                ("a-red", SPLIT),
                ("a-teal", TIERS["pack"]["stroke"]),
                ("a-green", TIERS["refapp"]["stroke"]),
                ("a-blue", TIERS["toolkit"]["stroke"]),
                ("a-purple", "#6a3d9e"),
                ("a-gold", TIERS["contracts"]["stroke"]),
            ]
        )
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" '
            f'height="{h}" role="img" aria-labelledby="title desc">\n'
            f'<title id="title">{escape(title)}</title>\n<desc id="desc">{escape(desc)}</desc>\n'
            f"<defs>{markers}<style>text{{font-family:{SANS};}} .m{{font-family:{MONO};}}</style>"
            f'</defs>\n<rect x="0" y="0" width="{w}" height="{h}" fill="#ffffff"/>\n'
            + "\n".join(self.parts)
            + "\n</svg>\n"
        )


def fmt(s: str, ctx: dict) -> str:
    def ops(prefixes: str) -> str:
        pre = [p.strip() for p in prefixes.split(",")]
        return str(
            sum(1 for path, _ in ctx["contracts"]["ops"] if any(path.startswith(p) for p in pre))
        )

    def tools(prefixes: str) -> str:
        pre = [p.strip() for p in prefixes.split(",")]
        names = [t for t, _ in ctx["contracts"]["tools"] if any(t.startswith(p) for p in pre)]
        return ", ".join(f"`{n}`" for n in names)

    def count(prefixes: str) -> str:
        pre = [p.strip() for p in prefixes.split(",")]
        return str(
            sum(1 for t, _ in ctx["contracts"]["tools"] if any(t.startswith(p) for p in pre))
        )

    table = {
        "ops": ops,
        "tools": tools,
        "count": count,
        "opstier": lambda t: str(sum(1 for _, tier in ctx["contracts"]["ops"] if tier == t)),
        "opscore": lambda prefixes: str(
            sum(
                1
                for path, tier in ctx["contracts"]["ops"]
                if tier == "toolkit"
                and any(path.startswith(p.strip()) for p in prefixes.split(","))
            )
        ),
        "opspack": lambda name: str(ctx["contracts"]["packs"][name]),
        "mcptier": lambda t: str(sum(1 for _, tier in ctx["contracts"]["tools"] if tier == t)),
        "composetier": lambda t: str(sum(1 for n in ctx["compose"] if COMPOSE[n][0] == t)),
        "lock": lambda k: str(LOCK[k]),
    }
    simple = {
        "paths": str(ctx["contracts"]["paths"]),
        "opsall": str(len(ctx["contracts"]["ops"])),
        "mcpall": str(len(ctx["contracts"]["tools"])),
        "compose": str(len(ctx["compose"])),
    }

    def sub(m: re.Match) -> str:
        key, _, arg = m.group(1).partition(":")
        if key in simple and not arg:
            return simple[key]
        if key in table and arg:
            return table[key](arg)
        return m.group(0)

    return re.sub(r"\{([a-z]+(?::[^{}]+)?)\}", sub, s)


# ------------------------------------------------------------------- card drawing

KNOWN_ROOTS = [
    CL,
    AG,
    "core/mcp/src/",
    "contracts/client/src/",
    "reference/application/console/",
    "deploy/",
    "skills/skills/",
    "skills/",
    "reference/orchestration/templates/agents/",
    "reference/orchestration/templates/skills/",
    "packs/maritime/skills/",
    "reference/orchestration/maritime/agents/",
    "reference/orchestration/nemo/",
    "reference/orchestration/agent-service/",
    "reference/application/monitoring/",
    "packs/maritime/",
    "packs/sentinel/",
    "packs/clay/",
    "packs/nemotron/",
    "core/",
    "knowledge/",
    "tools/",
]


def common_root(path: str) -> str:
    for r in KNOWN_ROOTS:
        if path.startswith(r) and path != r:
            return r
    return ""


def fmt_n(n: int) -> str:
    return f"{n:,}"


def plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def stat_text(m: Measured) -> str:
    return (
        f"{plural(m.files, 'file')} · {fmt_n(m.lines)} lines"
        if m.lines
        else plural(m.files, "file")
    )


def draw_card(
    svg: Svg, b: Block, m: Measured | None, x: float, y: float, w: float, ctx: dict
) -> float:
    t = TIERS[b.tier]
    inner = Svg()
    pad = 14
    tw_max = w - 2 * pad
    cy = y
    strip = PLANNED if b.planned else t["stroke"]
    # header strip (drawn after the frame; recorded in inner)
    head_h = 25
    flags = (
        (["PLANNED · NO CODE YET"] if b.planned else [])
        + (["SPLIT NEEDED"] if any(c.split for c in b.code) else [])
        + b.flags
    )
    cy += head_h + 22
    for ln in wrap(b.title, 17.5, tw_max, bold=True):
        inner.rich(x + pad, cy, ln, 17.5, TEXT, bold=True)
        cy += 22
    cy -= 2
    for ln in wrap("-> " + b.target, 12.5, tw_max, bold=True, all_mono=True):
        inner.rich(x + pad, cy, ln, 12.5, t["ink"], bold=True)
        cy += 17
    cy += 3
    for ln in wrap(fmt(b.does, ctx), 12.5, tw_max):
        inner.rich(x + pad, cy, ln, 12.5, "#2f3a44", mono_fill="#1f3550")
        cy += 17

    def section(label: str, color: str = MUTED, right: str = "") -> None:
        nonlocal cy
        cy += 9
        inner.line(x + pad, cy - 12, x + w - pad, cy - 12, stroke="#d8dde2", sw=1)
        inner.text(x + pad, cy + 2, label, 10.5, color, bold=True, spacing=0.8)
        if right:
            inner.text(x + w - pad, cy + 2, right, 10.5, color, mono=True, anchor="end")
        cy += 17

    def bullets(items: list[str], color: str = "#27313a", size: float = 12) -> None:
        nonlocal cy
        for it in items:
            lines = wrap(fmt(it, ctx), size, tw_max - 13)
            inner.text(x + pad, cy, "•", size, color)
            for ln in lines:
                inner.rich(x + pad + 13, cy, ln, size, color, mono_fill=color)
                cy += size + 4
            cy += 1

    if b.code and m:
        section("CODE TODAY", right=stat_text(m))
        last_root = None
        for code, (nf, nl) in zip(b.code, m.per_code, strict=True):
            root = common_root(code.path)
            if root != last_root and root:
                inner.text(x + pad, cy, root, 11, "#6b7680", mono=True)
                cy += 15
                last_root = root
            rel = code.path[len(root) :]
            if code.exclude:
                rel += " (except " + ", ".join(Path(e).name for e in code.exclude) + ")"
            stat = f"{nf} f · {fmt_n(nl)} ln" if nl else plural(nf, "file")
            indent = 12 if root else 0
            avail = tw_max - indent
            lines = wrap(rel, 11.5, avail, all_mono=True)
            tag = "  SPLIT" if code.split else ""
            last = lines[-1]
            for i, ln in enumerate(lines):
                inner.rich(x + pad + indent, cy, ln, 11.5, "#1f2933")
                if i < len(lines) - 1:
                    cy += 15
            end_x = x + pad + indent + line_width(last, 11.5)
            need = tw(tag, 10.5, bold=True) + 9 + tw("  " + stat, 11, True)
            if end_x + need > x + w - pad:
                cy += 15
                end_x = x + pad + indent
            if tag:
                inner.text(end_x + 9, cy, tag.strip(), 10.5, SPLIT, bold=True)
            inner.text(x + w - pad, cy, stat, 11, "#7a8590", mono=True, anchor="end")
            cy += 16
    if m and any(m.libs.values()):
        section("LIBRARIES")
        for ln in wrap(ENVS[b.env].label, 11, tw_max):
            inner.rich(x + pad, cy, ln, 11, "#6b7680")
            cy += 15
        for key, label in CATEGORIES:
            libs = m.libs.get(key)
            if not libs:
                continue
            text = "  ·  ".join(libs)
            lab = label.split(",")[0].split(" +")[0] + ": "
            lines = wrap(text, 11.5, tw_max - 92, all_mono=True)
            inner.text(x + pad, cy, lab, 11, MUTED, bold=True)
            for ln in lines:
                inner.rich(x + pad + 92, cy, ln, 11.5, "#1f2933")
                cy += 15
            cy += 2
    if b.interfaces:
        section("INTERFACES + ENTRY POINTS")
        bullets(b.interfaces)
    if b.state:
        section("STATE")
        bullets(b.state)
    if b.change:
        section("MUST CHANGE BEFORE IT MOVES", SPLIT)
        bullets(b.change, "#7a2410")
    cy += 8
    h = cy - y
    # frame first, then content
    svg.rect(
        x,
        y,
        w,
        h,
        "#ffffff",
        PLANNED if b.planned else t["stroke"],
        1.6,
        rx=7,
        dash="7 5" if b.planned or b.tier in REF_TIERS else None,
    )
    svg.add(
        f'<path d="M{x:.1f},{y + 7:.1f} a7,7 0 0 1 7,-7 h{w - 14:.1f} a7,7 0 0 1 7,7 '
        f'v{head_h - 7:.1f} h{-w:.1f} z" fill="{strip}"/>'
    )
    svg.text(x + pad, y + 17, t["label"], 11, "#ffffff", bold=True, spacing=1.2)
    fx = x + w - pad
    for f in reversed(flags):
        fw = tw(f, 10, bold=True) + 12
        svg.rect(fx - fw, y + 5, fw, 15, "#ffffff", "none", rx=3, opacity=0.92)
        color = (
            SPLIT
            if f.startswith(("SPLIT", "SHARED"))
            else (PLANNED if f.startswith("PLANNED") else t["ink"])
        )
        svg.text(fx - fw / 2, y + 16, f, 10, color, bold=True, anchor="middle")
        fx -= fw + 6
    svg.parts.extend(inner.parts)
    return h


def measure_card(b, m, w, ctx) -> float:
    return draw_card(Svg(), b, m, 0, 0, w, ctx)


# ------------------------------------------------------------------- page chrome


def page_header(svg: Svg, W: int, level: str, title: str, subtitle: str, ctx: dict) -> float:
    svg.text(32, 46, level, 13, MUTED, bold=True, spacing=1.5)
    svg.text(32, 82, title, 30, TEXT, bold=True)
    cy = 108
    for ln in wrap(subtitle, 15, W - 64):
        svg.rich(32, cy, ln, 15, "#3a4550", mono_fill="#1f3550")
        cy += 21
    return legend(svg, W, cy + 6, ctx)


def legend(svg: Svg, W: int, y: float, ctx: dict) -> float:
    x = 32
    items = [(k, TIERS[k]) for k in ("toolkit", "pack", "refapp", "reforch", "contracts", "deploy")]
    for _key, t in items:
        label = f"{t['label']}"
        sub = t["short"]
        lw = tw(label, 11.5, bold=True) + 0.6 * len(label)
        w = 26 + lw + 8 + tw(sub, 11.5) + 26
        if x + w > W - 32:
            x = 32
            y += 24
        svg.rect(
            x, y - 11, 20, 14, t["fill"], t["stroke"], 1.8, rx=3, dash="4 3" if t["dash"] else None
        )
        svg.text(x + 26, y, label, 11.5, t["ink"], bold=True, spacing=0.6)
        svg.text(x + 26 + lw + 8, y, sub, 11.5, MUTED)
        x += w
    y += 24
    x = 32
    svg.text(x, y, "SPLIT", 11.5, SPLIT, bold=True)
    svg.text(x + 44, y, "module mixes tiers; it must be divided before it moves", 11.5, MUTED)
    x += 44 + tw("module mixes tiers; it must be divided before it moves", 11.5) + 28
    svg.rect(x, y - 11, 20, 14, "#ffffff", PLANNED, 1.6, rx=3, dash="4 3")
    svg.text(x + 26, y, "planned: no code yet", 11.5, MUTED)
    x += 26 + tw("planned: no code yet", 11.5) + 28
    note = (
        f"Lines, files, libraries, operations and tools are measured from the working tree "
        f"by diagrams/build.py (design baseline {BASELINE}); tests are excluded."
    )
    for ln in wrap(note, 11.5, W - 32 - x):
        svg.rich(x, y, ln, 11.5, "#6b7680")
        y += 16
    return y + 14


def band(svg: Svg, tier: str, x, y, w, h, title=None, sub=None, dash_override=None) -> float:
    t = TIERS[tier]
    dash = dash_override if dash_override is not None else t["dash"]
    svg.rect(x, y, w, h, t["fill"], t["stroke"], 2.4, rx=12, dash=dash)
    cy = y
    if title:
        svg.text(x + 18, y + 32, title, 21, t["ink"], bold=True, spacing=0.6)
        cy = y + 32
    if sub:
        for ln in wrap(sub, 13, w - 36):
            cy += 19
            svg.rich(x + 18, cy, ln, 13, t["ink"], mono_fill=t["ink"])
    return cy - y + 16


def masonry(
    svg: Svg, blocks: list[Block], measured: dict, x, y, w, cols: int, ctx: dict, gap: float = 18
) -> float:
    cw = (w - gap * (cols - 1)) / cols
    heights = [0.0] * cols
    for b in blocks:
        c = min(range(cols), key=lambda i: heights[i])
        h = draw_card(svg, b, measured.get(b.id), x + c * (cw + gap), y + heights[c], cw, ctx)
        heights[c] += h + gap
    return max(heights) - gap


def tier_section(
    svg: Svg,
    tier: str,
    title: str,
    sub: str,
    blocks,
    measured,
    x,
    y,
    w,
    cols,
    ctx,
    min_h: float = 0,
) -> float:
    probe = Svg()
    head = band(probe, tier, x, y, w, 10, title, sub)
    tmp = Svg()
    body = masonry(tmp, blocks, measured, x + 18, y + head + 6, w - 36, cols, ctx)
    total = max(head + 6 + body + 20, min_h)
    band(svg, tier, x, y, w, total, title, sub)
    svg.parts.extend(tmp.parts)
    return total


def section_row(svg: Svg, row, x, y, w, ctx, gap: float = 20) -> float:
    """Lay out (tier, title, sub, ids, cols, weight) sections side by side, equal height."""
    total_weight = sum(s[5] for s in row)
    avail = w - gap * (len(row) - 1)
    widths = [avail * s[5] / total_weight for s in row]
    heights = []
    for (tier, title, sub, ids, cols, _), sw in zip(row, widths, strict=True):
        heights.append(
            tier_section(
                Svg(),
                tier,
                title,
                sub,
                [BY_ID[i] for i in ids],
                ctx["measured"],
                0,
                0,
                sw,
                cols,
                ctx,
            )
        )
    h = max(heights)
    cx = x
    for (tier, title, sub, ids, cols, _), sw in zip(row, widths, strict=True):
        tier_section(
            svg,
            tier,
            title,
            sub,
            [BY_ID[i] for i in ids],
            ctx["measured"],
            cx,
            y,
            sw,
            cols,
            ctx,
            min_h=h,
        )
        cx += sw + gap
    return h


# ------------------------------------------------------------------ L2 sheets


def l2_sheet(level: str, title: str, subtitle: str, rows, ctx: dict, W: int = 1900) -> str:
    svg = Svg()
    y = page_header(svg, W, level, title, subtitle, ctx)
    for row in rows:
        y += section_row(svg, row, 32, y, W - 64, ctx) + 24
    return svg.document(W, int(y + 10), title, subtitle.replace("`", ""))


# ------------------------------------------------------------------ L1 boundary


def mini_box(
    svg: Svg,
    b: Block,
    m: Measured | None,
    x,
    y,
    w,
    ctx,
    h: float | None = None,
    detail: bool = True,
) -> float:
    t = TIERS[b.tier]
    inner = Svg()
    cy = y + 21
    for ln in wrap(b.title, 13.5, w - 20, bold=True):
        inner.rich(x + 10, cy, ln, 13.5, TEXT, bold=True)
        cy += 17
    for ln in wrap(b.target, 10.5, w - 20, all_mono=True):
        inner.rich(x + 10, cy, ln, 10.5, t["ink"])
        cy += 14
    if detail:
        for ln in wrap(b.brief, 11.5, w - 20):
            inner.rich(x + 10, cy, ln, 11.5, "#3a4550")
            cy += 15
    stat = "planned" if b.planned or not m else stat_text(m)
    if any(c.split for c in b.code):
        stat += " · SPLIT"
    inner.text(x + 10, cy + 1, stat, 10.5, SPLIT if "SPLIT" in stat else "#6b7680", mono=True)
    cy += 10
    hh = max(h or 0, cy - y)
    svg.rect(
        x,
        y,
        w,
        hh,
        "#ffffff",
        PLANNED if b.planned else t["stroke"],
        1.5,
        rx=6,
        dash="6 4" if b.planned or b.tier in REF_TIERS else None,
    )
    svg.parts.extend(inner.parts)
    return hh


def grid(svg, ids, measured, x, y, w, cols, ctx, gap=12, detail=True) -> float:
    cw = (w - gap * (cols - 1)) / cols
    rows = [ids[i : i + cols] for i in range(0, len(ids), cols)]
    cy = y
    for row in rows:
        hs = [mini_box(Svg(), BY_ID[i], measured.get(i), 0, 0, cw, ctx, detail=detail) for i in row]
        rh = max(hs)
        for k, i in enumerate(row):
            mini_box(svg, BY_ID[i], measured.get(i), x + k * (cw + gap), cy, cw, ctx, rh, detail)
        cy += rh + gap
    return cy - y - gap


def short_path(f: Path) -> str:
    # Folders are import packages since the server split, so the path names the module.
    return str(f.relative_to(ROOT))


def short_module(module: str) -> str:
    for pkg, short in (
        ("geonemo_services_client.", "client."),
        ("geonemo.client.", "client."),
        ("geonemo.mcp.", "mcp."),
        ("geonemo_services.", ""),
        ("geonemo_agents.", "agents:"),
        ("geonemo_tools.", "tools:"),
    ):
        if module.startswith(pkg):
            return short + module[len(pkg) :]
    return module


def columns_panel(svg: Svg, x, y, w, title, items: list[str], ncols: int, size=11.5) -> float:
    """A titled panel with bullet items flowed into balanced columns."""
    gap = 26
    cw = (w - 32 - gap * (ncols - 1)) / ncols
    wrapped = [wrap(it, size, cw - 14) for it in items]
    heights = [len(lines) * (size + 4.5) + 5 for lines in wrapped]
    target = sum(heights) / ncols
    cols: list[list[int]] = [[]]
    acc = 0.0
    for i, h in enumerate(heights):
        if acc + h / 2 > target and len(cols) < ncols and cols[-1]:
            cols.append([])
            acc = 0.0
        cols[-1].append(i)
        acc += h
    inner = Svg()
    title_lines = wrap(title, 12, w - 32, bold=True)
    ty = y + 26
    for ln in title_lines:
        inner.rich(x + 16, ty, ln, 12, SPLIT, bold=True)
        ty += 17
    col_bottom = ty
    for c, idxs in enumerate(cols):
        cx = x + 16 + c * (cw + gap)
        cy = ty + 6
        for i in idxs:
            inner.text(cx, cy, "•", size, "#6d220e")
            for ln in wrapped[i]:
                inner.rich(cx + 12, cy, ln, size, "#6d220e", mono_fill="#6d220e")
                cy += size + 4.5
            cy += 5
        col_bottom = max(col_bottom, cy)
    h = col_bottom - y + 8
    svg.rect(x, y, w, h, "#fdf5f2", "#e7b8aa", 1.5, rx=10)
    svg.parts.extend(inner.parts)
    return h


def text_panel(
    svg: Svg,
    x,
    y,
    w,
    title,
    items: list[str],
    color=TEXT,
    title_color=TEXT,
    fill="#ffffff",
    stroke="#c9d0d6",
    size=12.5,
    numbered=False,
) -> float:
    inner = Svg()
    cy = y + 28
    inner.text(x + 16, cy, title, 12, title_color, bold=True, spacing=1)
    cy += 22
    for i, it in enumerate(items, 1):
        bullet = f"{i}." if numbered else "•"
        indent = 22 if numbered else 14
        inner.text(x + 16, cy, bullet, size, color, bold=numbered)
        for ln in wrap(it, size, w - 32 - indent):
            inner.rich(x + 16 + indent, cy, ln, size, color, mono_fill=color)
            cy += size + 5
        cy += 5
    h = cy - y + 6
    svg.rect(x, y, w, h, fill, stroke, 1.5, rx=10)
    svg.parts.extend(inner.parts)
    return h


def l1_boundary(ctx: dict) -> str:
    W = 1900
    svg = Svg()
    measured = ctx["measured"]
    y = page_header(
        svg,
        W,
        "LEVEL 1 · BOUNDARY",
        "The toolkit versus packs and reference: what goes where, and why",
        "Layered view of the target. Each layer may depend only on layers below it, and only "
        "through `contracts/` or the extension registry. The right-hand column gives the test "
        "for placing code, the measured size of each tier today, and every import that breaks "
        "the dependency rules on main today.",
        ctx,
    )
    LX, LW = 32, 1250
    RX, RW = LX + LW + 26, W - 32 - (LX + LW + 26)
    top = y

    def tier_band(tier: str, title: str, sub: str, ids: list[str], cols: int) -> None:
        nonlocal y
        inner_s = Svg()
        head = band(Svg(), tier, LX, y, LW, 10, title, sub)
        gh = grid(inner_s, ids, measured, LX + 18, y + head, LW - 36, cols, ctx)
        h = head + gh + 18
        band(svg, tier, LX, y, LW, h, title, sub)
        svg.parts.extend(inner_s.parts)
        y += h

    def arrow_row(xs: list[float], tier: str, marker: str, label: str) -> None:
        nonlocal y
        for ax in xs:
            svg.line(ax, y + 2, ax, y + 34, TIERS[tier]["stroke"], 2, marker=marker)
        svg.text(xs[-1] + 20, y + 23, label, 12, TIERS[tier]["ink"], italic=True)
        y += 40

    tier_band(
        "refapp",
        "REFERENCE APPLICATION · reference/application/ · optional, replaceable",
        "The operator console and all monitoring. Any application that uses the toolkit APIs "
        "and the agent service API can replace it. Never imported by the toolkit, packs or the "
        "orchestration. Holds the maritime use case's console view.",
        ["console", "monitoring"],
        2,
    )
    arrow_row(
        [LX + 200, LX + 640],
        "refapp",
        "a-green",
        "calls the agent service API, and the toolkit APIs through the contracts below",
    )
    tier_band(
        "reforch",
        "REFERENCE ORCHESTRATION · reference/orchestration/ · optional, replaceable",
        "Where agents run: the agent service, agent templates and the NeMo runtime. Any agent "
        "harness that serves the agent service API and calls the agent APIs can replace it. "
        "Never imports the reference application. Holds the maritime use case's agents.",
        [
            "control",
            "generic-agents",
            "maritime-agents",
            "local",
            "harness",
            "agent-sdk",
            "providers",
        ],
        3,
    )
    arrow_row(
        [LX + 200, LX + 640],
        "reforch",
        "a-green",
        "calls the agent APIs: MCP tools, skill resources and REST",
    )

    # Contracts bar
    c = ctx["contracts"]
    ops = Counter(t for _, t in c["ops"])
    tools = Counter(t for _, t in c["tools"])
    ch = 118
    t = TIERS["contracts"]
    svg.rect(LX, y, LW, ch, t["fill"], t["stroke"], 2.6, rx=12)
    svg.text(
        LX + LW / 2,
        y + 34,
        "CONTRACTS · contracts/ · toolkit APIs, agent APIs, agent service API",
        21,
        t["ink"],
        bold=True,
        anchor="middle",
        spacing=0.6,
    )
    line1 = (
        f"OpenAPI v1 today: {len(c['ops'])} operations = {ops['toolkit']} toolkit + "
        f"{ops['refapp']} reference application + {ops['reforch']} reference orchestration + "
        f"{ops['pack']} packs"
    )
    line1b = (
        f"MCP catalog today: {len(c['tools'])} tools = {tools['toolkit']} toolkit + "
        f"{tools['reforch']} reference orchestration + {tools['pack']} maritime pack"
    )
    line2 = (
        "Target: `openapi/core-v1.json` (toolkit APIs), `openapi/agent-service-v1.json` "
        "(its own process since phase 7), `mcp/tools-v1.json`, `schemas/`"
    )
    svg.rich(LX + LW / 2, y + 60, [(line1, False)], 13, "#4a3a00", anchor="middle")
    svg.rich(LX + LW / 2, y + 80, [(line1b, False)], 13, "#4a3a00", anchor="middle")
    svg.rich(
        LX + LW / 2,
        y + 101,
        wrap(line2, 13, LW - 40)[0],
        13,
        "#4a3a00",
        mono_fill="#4a3a00",
        anchor="middle",
    )
    y += ch
    svg.line(LX + 640, y + 38, LX + 640, y + 4, TIERS["toolkit"]["stroke"], 2.2, marker="a-blue")
    svg.text(
        LX + 660,
        y + 26,
        "served by core, plus the routes and tools that enabled packs register",
        12,
        TIERS["toolkit"]["ink"],
        italic=True,
    )
    y += 44

    # Packs band: optional, above core, below contracts
    pk = TIERS["pack"]
    pack_title = "PACKS · packs/ · optional"
    pack_sub = (
        "Reusable but specific to a sensor, a domain or a model. Each pack registers its tool "
        "families, adapters, routes, renderers and CLI groups through the core extension "
        "registry, and declares the packs it requires as package dependencies. The toolkit "
        "never imports a pack."
    )
    phh = band(Svg(), "pack", LX, y, LW, 10, pack_title, pack_sub)
    packs_svg = Svg()
    gap = 20
    avail = LW - 36 - 2 * gap
    sw, mw = avail * 0.40, avail * 0.26
    cw = (avail - sw - mw - gap) / 2
    py0 = y + phh + 4
    panel_h = []
    for name, px, pw, ids, cols in (
        ("sentinel", LX + 18, sw, ["sentinel-acq", "sentinel-media", "pipeline"], 2),
        ("maritime", LX + 18 + sw + gap, mw, ["maritime-pack", "detectors"], 1),
        ("clay", LX + 18 + sw + mw + 2 * gap, cw, ["clay"], 1),
        ("nemotron", LX + 18 + sw + mw + cw + 3 * gap, cw, ["nemotron"], 1),
    ):
        inner_p = Svg()
        requires = "requires: " + (", ".join(PACKS[name]["requires"]) or "none")
        label = f"packs/{name}  ·  {requires}"
        # Narrow panels put the requirement on its own line (13.5 px mono is ~8.2 px a glyph).
        two_lines = len(label) * 8.2 > pw - 28
        extra = 18 if two_lines else 0
        inner_p.text(
            px + 14,
            py0 + 24,
            f"packs/{name}" if two_lines else label,
            13.5,
            pk["ink"],
            bold=True,
            mono=True,
        )
        if two_lines:
            inner_p.text(px + 14, py0 + 42, requires, 13.5, pk["ink"], bold=True, mono=True)
        gh = grid(inner_p, ids, measured, px + 14, py0 + 36 + extra, pw - 28, cols, ctx)
        panel_h.append((px, pw, gh + 50 + extra, inner_p))
    ph = max(h for _, _, h, _ in panel_h)
    for px, pw, _, inner_p in panel_h:
        packs_svg.rect(px, py0, pw, ph, "#ffffff", pk["stroke"], 1.6, rx=10, opacity=0.55)
        packs_svg.parts.extend(inner_p.parts)
    # maritime requires sentinel
    ax1 = LX + 18 + sw + gap
    packs_svg.line(ax1 + 2, py0 + 18, ax1 - gap + 4, py0 + 18, pk["stroke"], 2, marker="a-teal")
    pack_h = phh + 4 + ph + 18
    band(svg, "pack", LX, y, LW, pack_h, pack_title, pack_sub, dash_override="3 4")
    svg.parts.extend(packs_svg.parts)
    y += pack_h
    svg.line(LX + 640, y + 2, LX + 640, y + 36, pk["stroke"], 2.2, marker="a-teal")
    svg.text(
        LX + 660,
        y + 24,
        "packs register through the extension registry (R4)",
        12,
        pk["ink"],
        italic=True,
    )
    y += 42

    # Toolkit band
    core_sub = (
        "Required in every deployment. Neutral about sensors, domains and models (R9). Core "
        "imports only contracts; knowledge and tools import core and contracts but never each "
        "other. Never imports `packs/` or `reference/`; the phase 1 import-rule test enforces "
        "this."
    )
    toolkit_title = "GEONEMO TOOLKIT · required · core/ knowledge/ tools/ skills/ contracts/"
    hh = band(Svg(), "toolkit", LX, y, LW, 10, toolkit_title, core_sub)
    inner = Svg()
    sy = y + hh
    svc_ids = [
        "core-api",
        "extensions",
        "catalog",
        "layers",
        "gkb",
        "retrieval",
        "hosting",
        "media",
        "toolruns",
        "feeds",
    ]
    inner.text(
        LX + 18,
        sy + 14,
        "core/, knowledge/, tools/ · geonemo-server: one API process plus workers",
        13,
        TIERS["toolkit"]["ink"],
        bold=True,
    )
    g1 = grid(inner, svc_ids, measured, LX + 18, sy + 24, LW - 36, 5, ctx)
    sy += 24 + g1 + 18
    inner.text(
        LX + 18,
        sy + 14,
        "Separately packaged: core/mcp/ (geonemo-mcp), contracts/client/ (geonemo-client), skills/",
        13,
        TIERS["toolkit"]["ink"],
        bold=True,
    )
    comp_ids = ["mcp", "client", "skills"]
    g2 = grid(inner, comp_ids, measured, LX + 18, sy + 24, LW - 36, 3, ctx)
    sy += 24 + g2 + 18
    core_h = sy - y
    band(svg, "toolkit", LX, y, LW, core_h, toolkit_title, core_sub)
    svg.parts.extend(inner.parts)
    y += core_h + 14

    # Foundations
    fh = 100
    svg.rect(LX, y, LW, fh, "#f5f5f5", "#8a8a8a", 1.8, rx=12)
    svg.text(
        LX + 18,
        y + 28,
        "SHARED INFRASTRUCTURE + PINNED FOUNDATIONS · deploy/",
        15,
        "#3d3d3d",
        bold=True,
        spacing=0.6,
    )
    found = (
        "PostgreSQL 16 + PostGIS 3.4 (schemas owned per tier)  ·  canonical GKB Markdown root  ·  "
        "Milvus AiSAQ  ·  Phoenix  ·  NeMo Platform 0.5 (shared: toolkit GPU job backend and "
        "reference agents)  ·  Triton  ·  cuGeo main  ·  "
        "CUDA 12.8 / 13.0  ·  NIM and inference gateways"
    )
    for i, ln in enumerate(wrap(found, 13, LW - 36)):
        svg.rich(LX + 18, y + 52 + i * 19, ln, 13, "#3d3d3d")
    y += fh

    # ----- right column
    ry = top
    ry += (
        text_panel(
            svg,
            RX,
            ry,
            RW,
            "HOW TO PLACE A PIECE OF CODE",
            [
                "Would any harness or application need it to work with geospatial data, GPU "
                "tools or skills, and does it avoid naming any sensor, mission, domain or "
                "model? Then it is TOOLKIT: serving code in core/, capabilities in knowledge/ "
                "or tools/, procedures in skills/, APIs and the client in contracts/.",
                "Is it the operator UI, or does it collect, store or show telemetry, traces, "
                "agent monitoring or run reports? Then it is the REFERENCE APPLICATION.",
                "Does it define, deploy, schedule, run or converse with agents, or is it the "
                "NeMo runtime (Platform, Fabric, DeepAgents, Relay) or the agent SDK? Then it "
                "is the REFERENCE ORCHESTRATION.",
                "Is it reusable but specific to a sensor (Sentinel-1, Sentinel-2), a domain "
                "(vessels, ships) or a model (Clay)? Then it belongs in a PACK. A pack may "
                "require other packs: maritime requires sentinel.",
                "Does it name one mission's roles, sweeps, grants or console views? Then it "
                "goes with the reference part that runs it.",
                "Is it the toolkit stack, a shared image, a development or disposable stack, or "
                "a production overlay? Then it is DEPLOY. A part's own Compose overlay stays in "
                "the part.",
                "Litmus test: delete `packs/` and `reference/`. Nothing in the toolkit may "
                "import them.",
            ],
            numbered=True,
            title_color=TIERS["toolkit"]["ink"],
        )
        + 16
    )

    # measured table
    own: Ownership = ctx["ownership"]
    lines_by: Counter = Counter()
    files_by: Counter = Counter()
    for f in own.owner:
        if f.suffix != ".py" or f not in ctx["pkgfiles"]:
            continue
        key = own.label(f)
        lines_by[key] += line_count(f)
        files_by[key] += 1
    comp = Counter(COMPOSE[n][0] for n in ctx["compose"])
    # The MCP tools and Compose services of the pack tier are all the maritime pack's.
    contract_key = {"pack:maritime": "pack", "pack:sentinel": None}
    pack_ops = {f"pack:{name}": n for name, n in c["packs"].items()}
    rows = [
        ("toolkit", "Toolkit (required)", TIERS["toolkit"]["ink"]),
        ("pack:sentinel", "Sentinel pack", TIERS["pack"]["ink"]),
        ("pack:maritime", "Maritime pack", TIERS["pack"]["ink"]),
        ("refapp", "Reference application", TIERS["refapp"]["ink"]),
        ("reforch", "Reference orchestration", TIERS["reforch"]["ink"]),
        ("split", "Split (must divide)", SPLIT),
        ("deploy", "Infrastructure", TIERS["deploy"]["ink"]),
    ]
    th = 34 + 26 + len(rows) * 25 + 46
    svg.rect(RX, ry, RW, th, "#ffffff", "#c9d0d6", 1.5, rx=10)
    svg.text(RX + 16, ry + 28, f"MEASURED TODAY ({BASELINE})", 12, TEXT, bold=True, spacing=1)
    cols = [RX + 16, RX + 206, RX + 372, RX + 440, RX + 494]
    hy = ry + 54
    for cx, label in zip(cols, ["Tier", "Python lines", "API ops", "MCP", "Compose"], strict=True):
        svg.text(cx, hy, label, 11, MUTED, bold=True)
    for i, (key, label, color) in enumerate(rows):
        yy = hy + 25 * (i + 1)
        ckey = contract_key.get(key, key)
        svg.text(cols[0], yy, label, 12.5, color, bold=True)
        svg.text(
            cols[1],
            yy,
            f"{fmt_n(lines_by[key])} ({files_by[key]} files)" if files_by[key] else "-",
            12,
            TEXT,
            mono=True,
        )
        api_ops = pack_ops.get(key, 0) if key.startswith("pack:") else ops.get(key, 0)
        svg.text(cols[2], yy, str(api_ops) if key != "deploy" else "-", 12, TEXT, mono=True)
        svg.text(
            cols[3],
            yy,
            str(tools.get(ckey, 0)) if key not in {"split", "deploy"} else "-",
            12,
            TEXT,
            mono=True,
        )
        svg.text(
            cols[4], yy, str(comp.get(ckey, 0)) if key != "split" else "-", 12, TEXT, mono=True
        )
    note = (
        "Python: services, client, MCP, agents and pipeline packages. Compose: the production "
        "stack with its parts' overlays. Clay's opt-in overlay is not counted."
    )
    for k, ln in enumerate(wrap(note, 11, RW - 32)):
        svg.rich(RX + 16, hy + 25 * (len(rows) + 1) + 2 + k * 15, ln, 11, "#6b7680")
    ry += th + 16

    # crossing imports: full-width panel under both columns, three text columns
    edges = ctx["edges"]
    by_src: dict[str, set[str]] = defaultdict(set)
    src_label: dict[str, str] = {}
    for f, target, dst, src in edges:
        by_src[short_path(f)].add(f"{short_module(target)} [{dst}]")
        src_label[short_path(f)] = src
    items = []
    for src in sorted(by_src, key=lambda s: (s.startswith("client:"), s)):
        lab = src_label[src]
        mark = (
            " (split)"
            if lab == "split"
            else f" ({lab.split(':')[1]} pack)"
            if lab.startswith("pack:")
            else ""
        )
        items.append(f"`{src}`{mark} -> " + ", ".join(f"`{t}`" for t in sorted(by_src[src])))
    items.append(
        "`gpu_jobs.py` -> NeMo Platform Jobs API `/apis/jobs/v2` over HTTP (runtime "
        "coupling, not an import)"
    )
    by = max(y, ry) + 10
    title = (
        f"IMPORTS THAT BREAK RULE R1 TODAY · {len(edges)} edges in {len(by_src)} files · "
        "the toolkit may import neither packs nor reference; core may not import knowledge or "
        "tools, which may not import each other; a pack may import the toolkit and the packs "
        "it requires; the two reference parts may not import each other"
    )
    ph = columns_panel(svg, LX, by, W - 64, title, items, 3)
    y = ry = by + ph
    H = max(y, ry) + 30
    return svg.document(
        W,
        int(H),
        "GeoNeMo Toolkit boundary",
        "Layered target architecture with placement rules, measured tier sizes and "
        "the imports that currently cross tier boundaries.",
    )


# ------------------------------------------------------------------ L1 runtime


def l1_runtime(ctx: dict) -> str:
    W = 1900
    svg = Svg()
    y = page_header(
        svg,
        W,
        "LEVEL 1 · RUNTIME",
        "Runtime: containers, processes and state by tier",
        "Every service in the production stack (`deploy/compose.yml`, the Compose overlays of "
        "the parts `deploy/production/parts.yaml` lists, and the production overlay), grouped "
        "by the tier that owns it, then the stores each tier owns. A toolkit-only deployment "
        "is the toolkit column plus infrastructure.",
        ctx,
    )
    services = ctx["compose"]
    columns = [
        ("toolkit", "TOOLKIT containers", "geonemo-services image unless noted"),
        ("pack", "PACKS", "maritime pack's overlay; removed in a toolkit-only stack"),
        ("refapp", "APPLICATION", "reference; removed in a toolkit-only stack"),
        ("reforch", "ORCHESTRATION", "reference; removed in a toolkit-only stack"),
        ("deploy", "SHARED INFRASTRUCTURE", "third-party images; ownership noted"),
    ]
    widths = [620, 284, 284, 284, W - 64 - 620 - 284 * 3 - 80]
    x = 32
    col_tops = y
    max_h = 0.0
    notes = {
        "vessel-controller": "The toolkit's run controller with the maritime tool family. "
        "Launches GPU jobs on `nemo-platform`.",
        "vessel-storage-init": "Prepares tool-run staging storage.",
        "services-api": "The toolkit's `/v1` routers; forwards the agent service's and "
        "monitoring's paths to their processes (phase 7).",
        "agent-service-api": "The agent service API, in its own process (phase 7).",
        "monitoring-api": "Monitoring's API, in its own process (phase 7).",
        "services-mcp": "Streamable HTTP MCP; scoped per caller.",
        "nemo-platform": "SHARED: `agents`, `deployments`, `files`, `inference-gateway` serve "
        "the reference orchestration; `jobs` serves toolkit tool runs. Shared infrastructure. "
        "Private: never exposed to customers.",
        "agent-controller": "NeMo runtime: deployments, collection and regional schedulers, wakes.",
        "agent-monitor": "Agent fleet monitoring.",
        "telemetry-retention": "Retention for the monitoring telemetry store.",
        "console": "Next.js Agent Console + BFF.",
        "postgres": "One PostgreSQL; schemas owned per tier (below).",
        "phoenix": "Trace UI and store for the reference application's monitoring.",
        "dcgm-exporter": "GPU metrics (agent-monitoring profile).",
        "web-ingress": "Production only: TLS ingress (nginx).",
        "gkb-worker": "Single writer set for the canonical GKB root.",
    }
    for (tier, title, sub), cw in zip(columns, widths, strict=True):
        names = [n for n in services if COMPOSE[n][0] == tier]
        inner = Svg()
        head = band(Svg(), tier, x, y, cw, 10, title, sub)
        cy = y + head
        ncols = 2 if cw > 600 else 1
        bw = (cw - 36 - 12 * (ncols - 1)) / ncols
        hs = [0.0] * ncols
        for n in names:
            info = services[n]
            k = min(range(ncols), key=lambda i: hs[i])
            bx, by = x + 18 + k * (bw + 12), cy + hs[k]
            box = Svg()
            yy = by + 20
            box.text(bx + 10, yy, n, 13.5, TEXT, bold=True, mono=True)
            yy += 17
            block = BY_ID[COMPOSE[n][1]]
            for ln in wrap(f"block: {block.title}", 11, bw - 20):
                box.rich(bx + 10, yy, ln, 11, TIERS[block.tier]["ink"])
                yy += 15
            cmd = info.get("command", "")
            if cmd.startswith((">", "|")):
                cmd = "(multi-line shell command)"
            if cmd.startswith("["):
                try:
                    cmd = " ".join(json.loads(cmd.replace("'", '"')))
                except json.JSONDecodeError:
                    pass
            img = info.get("image", "")
            img = re.sub(r"\$\{[A-Z_]+:-([^}]+)\}", r"\1", img)
            img = re.sub(r"@sha256:[0-9a-f]+", "@sha256:…", img)
            for label, val in (("cmd", cmd), ("image", img), ("profile", info.get("profiles", ""))):
                if not val:
                    continue
                for i, ln in enumerate(wrap(val.strip("[]'\""), 10.5, bw - 70, all_mono=True)):
                    if i == 0:
                        box.text(bx + 10, yy, label, 10.5, MUTED, bold=True)
                    box.rich(bx + 62, yy, ln, 10.5, "#27313a")
                    yy += 14
            if n in notes:
                for ln in wrap(notes[n], 11, bw - 20):
                    box.rich(
                        bx + 10,
                        yy,
                        ln,
                        11,
                        SPLIT if n == "nemo-platform" else "#4a5560",
                        mono_fill=SPLIT if n == "nemo-platform" else "#1f3550",
                    )
                    yy += 15
            bh = yy - by + 4
            stroke = SPLIT if n == "nemo-platform" else TIERS[tier]["stroke"]
            inner.rect(
                bx,
                by,
                bw,
                bh,
                "#ffffff",
                stroke,
                1.6 if n != "nemo-platform" else 2.2,
                rx=6,
                dash="6 4" if tier in REF_TIERS else None,
            )
            inner.parts.extend(box.parts)
            hs[k] += bh + 10
        ch = head + max(hs) + 10
        band(svg, tier, x, y, cw, ch, title, sub)
        svg.parts.extend(inner.parts)
        max_h = max(max_h, ch)
        x += cw + 20
    y = col_tops + max_h + 30

    # state row
    svg.text(32, y + 8, "STATE AND WHO OWNS IT", 15, TEXT, bold=True, spacing=1)
    y += 24
    stores = [
        (
            "toolkit",
            "catalog",
            "PostgreSQL schema",
            "Catalog records and footprints, H3 index, "
            "collection layers and ontology, event feeds, product manifests.",
        ),
        (
            "toolkit",
            "geonemo_gkb",
            "PostgreSQL schema",
            "GKB projections for query and browse. Rebuildable from the canonical root.",
        ),
        (
            "toolkit",
            "geonemo_retrieval",
            "PostgreSQL schema",
            "Embedding setups, corpora, retrieval jobs and artifact registry.",
        ),
        (
            "refapp",
            "geonemo_telemetry",
            "PostgreSQL schema",
            "Traces, spans and sanitized reports for monitoring (schema name configurable).",
        ),
        (
            "toolkit",
            "geonemo_tools",
            "PostgreSQL schema",
            "Async tool-run records. Vessel rows today; any tool family in the target.",
        ),
        (
            "reforch",
            "geonemo_agents",
            "PostgreSQL schema",
            "Releases, deployments, instances, conversations, runs, workflow leases, wakes.",
        ),
        (
            "toolkit",
            "Canonical GKB root",
            "Markdown on disk",
            "Authoritative knowledge. One writer set per root (`gkb-worker`).",
        ),
        (
            "toolkit",
            "Milvus AiSAQ",
            "vector database",
            "Retrieval indexes. Operator-provisioned, not "
            "in Compose; administration stays private.",
        ),
        (
            "refapp",
            "Phoenix",
            "trace store",
            "OTLP traces for monitoring. The toolkit emits spans to any collector.",
        ),
        (
            "toolkit",
            "Media + staging roots",
            "files on disk",
            "Products, chips and tool-run staging; host paths stay backend-only.",
        ),
        (
            "deploy",
            "NeMo Platform state",
            "private",
            "Entities, files, jobs, deployments. Shared by the reference orchestration (agents) "
            "and the toolkit (tool-run jobs).",
        ),
    ]
    cols = 4
    bw = (W - 64 - 14 * (cols - 1)) / cols
    hs = [0.0] * cols
    for tier, name, kind, desc in stores:
        k = min(range(cols), key=lambda i: hs[i])
        bx, by = 32 + k * (bw + 14), y + hs[k]
        t = TIERS[tier]
        box = Svg()
        yy = by + 21
        box.text(bx + 12, yy, name, 14, TEXT, bold=True, mono=name.islower() or "_" in name)
        box.text(
            bx + bw - 12, yy, f"{t['label']} · {kind}", 10.5, t["ink"], bold=True, anchor="end"
        )
        yy += 18
        for ln in wrap(desc, 12, bw - 24):
            box.rich(bx + 12, yy, ln, 12, "#33404b")
            yy += 16
        bh = yy - by + 2
        svg.rect(
            bx,
            by,
            bw,
            bh,
            t["fill"],
            SPLIT if name == "NeMo Platform state" else t["stroke"],
            1.6,
            rx=8,
            dash=t["dash"],
        )
        svg.parts.extend(box.parts)
        hs[k] += bh + 12
    y += max(hs) + 12
    for ln in wrap(
        "Rule R5: state follows ownership without renames. No PostgreSQL schema is "
        "renamed and no data moves during the restructure. Destructive administration "
        "stays host-local.",
        13,
        W - 64,
    ):
        svg.rich(32, y + 6, ln, 13, "#3a4550")
        y += 19
    return svg.document(
        W,
        int(y + 30),
        "GeoNeMo runtime by tier",
        "Compose services grouped by owning tier, and the stores each tier owns.",
    )


# ------------------------------------------------------------------ L3 libraries


def l3_libraries(ctx: dict) -> str:
    W = 2240
    svg = Svg()
    y = page_header(
        svg,
        W,
        "LEVEL 3 · LIBRARIES",
        "Libraries used by each block",
        "Third-party libraries each block imports today (AST scan of its Python files, plus "
        "PEP 723 script headers, `package.json` and base images), with the version constraint "
        "declared by the environment that runs that code. Separate environments stay separate "
        "(rule R6).",
        ctx,
    )
    order = [
        "core-api",
        "catalog",
        "layers",
        "gkb",
        "retrieval",
        "hosting",
        "media",
        "toolruns",
        "feeds",
        "mcp",
        "client",
        "skills",
        "sentinel-acq",
        "sentinel-media",
        "pipeline",
        "maritime-pack",
        "detectors",
        "clay",
        "nemotron",
        "console",
        "monitoring",
        "control",
        "generic-agents",
        "local",
        "harness",
        "agent-sdk",
        "deploy",
    ]
    measured = ctx["measured"]
    first_w, env_w = 250, 210
    cat_w = (W - 64 - first_w - env_w) / len(CATEGORIES)
    xs = [32, 32 + first_w, 32 + first_w + env_w] + [
        32 + first_w + env_w + cat_w * (i + 1) for i in range(len(CATEGORIES))
    ]
    # header row
    svg.rect(32, y, W - 64, 34, "#2b3640", "none", rx=4)
    svg.text(xs[0] + 10, y + 22, "Block (target)", 12, "#ffffff", bold=True)
    svg.text(xs[1] + 10, y + 22, "Environment", 12, "#ffffff", bold=True)
    for i, (_, label) in enumerate(CATEGORIES):
        svg.text(xs[2 + i] + 10, y + 22, label, 12, "#ffffff", bold=True)
    y += 34
    current_tier = None
    order = [bid for bid in order if any(measured[bid].libs.values())]
    for bid in order:
        b = BY_ID[bid]
        m = measured[bid]
        t = TIERS[b.tier]
        if b.tier != current_tier:
            current_tier = b.tier
            svg.rect(32, y, W - 64, 26, t["stroke"], "none")
            svg.text(
                42, y + 18, f"{t['label']} · {t['short']}", 12, "#ffffff", bold=True, spacing=1
            )
            y += 26
        title_lines = wrap(b.title, 12.5, first_w - 20, bold=True)
        target_lines = wrap(b.target, 10.5, first_w - 20, all_mono=True)
        env_lines = wrap(ENVS[b.env].label, 11, env_w - 20)
        cat_lines = []
        for key, _ in CATEGORIES:
            libs = m.libs.get(key, [])
            lines = []
            for lib in libs:
                lines += wrap(lib, 10.5, cat_w - 20, all_mono=True)
            cat_lines.append(lines)
        nrows = max(
            len(title_lines) + len(target_lines) * 0.85,
            len(env_lines),
            *[len(c) for c in cat_lines],
            1,
        )
        rh = 14 + nrows * 15
        svg.rect(
            32, y, W - 64, rh, t["fill"] if order.index(bid) % 2 == 0 else "#ffffff", "#d5dbe0", 0.8
        )
        for xv in xs[1:-1]:
            svg.line(xv, y, xv, y + rh, stroke="#d5dbe0", sw=0.8)
        yy = y + 18
        for ln in title_lines:
            svg.rich(xs[0] + 10, yy, ln, 12.5, TEXT, bold=True)
            yy += 15
        for ln in target_lines:
            svg.rich(xs[0] + 10, yy, ln, 10.5, t["ink"])
            yy += 13
        yy = y + 18
        for ln in env_lines:
            svg.rich(xs[1] + 10, yy, ln, 11, "#3a4550")
            yy += 15
        for i, lines in enumerate(cat_lines):
            yy = y + 18
            for ln in lines:
                txt = "".join(tx for tx, _ in ln)
                color = "#6b7680" if "first-party" in txt else "#1f2933"
                svg.rich(xs[2 + i] + 10, yy, ln, 10.5, color)
                yy += 15
        y += rh
    svg.text(
        32,
        y + 28,
        "Not listed: the Python standard library, first-party GeoNeMo modules "
        "other than the client wheel, and test-only dependencies.",
        12,
        "#6b7680",
    )
    return svg.document(
        W,
        int(y + 50),
        "GeoNeMo libraries by block",
        "Third-party libraries per block and environment, measured from imports.",
    )


# ------------------------------------------------------------- L1 capabilities


@dataclass
class Capability:
    id: str
    title: str
    does: str
    api: list[str]  # path prefixes; every toolkit operation must match exactly one capability
    tools: list[str]  # MCP tool-name prefixes
    client: list[str]  # client modules (contracts/client/src/geonemo/client/<name>.py)
    skills: list[str]  # skill directories under skills/skills/
    extensions: list[str]  # what packs plug in here
    blocks: list[str]  # level 2 blocks that implement it
    notes: list[str] = field(default_factory=list)
    group: str = "knowledge"  # knowledge | tools | skills | platform


CAPABILITIES = [
    Capability(
        "catalog",
        "Catalog + spatial search",
        "Browse collections and records; search by place, time and attributes over PostGIS "
        "footprints and H3 cells; page through whole collections in a stable order.",
        ["/v1/catalog"],
        ["catalog_"],
        ["catalog", "catalog_scan"],
        ["geonemo-imagery-discovery"],
        ["Product manifests installed by sensor packs (Sentinel acquisition)"],
        ["catalog"],
    ),
    Capability(
        "layers",
        "Collection layers + ontology",
        "Read typed layers derived from collections, run semantic queries over the ontology, "
        "take layer snapshots, bind layers to retrieval corpora and register derived outputs.",
        ["/v1/ontology", "/v1/layer-", "/v1/collection-descriptors", "/v1/derived-outputs"],
        ["collection_layer", "ontology_"],
        ["layers"],
        ["geonemo-imagery-discovery", "geonemo-gkb-research"],
        ["Operator-composed layer adapters (never uploaded code)"],
        ["layers"],
    ),
    Capability(
        "media",
        "Media + georeferencing",
        "Inspect, preview and download media records and product assets, and georeference "
        "rasters, without knowing which sensor produced them.",
        ["/v1/media"],
        [],
        ["media"],
        ["geonemo-change-analysis"],
        ["Georeferencing adapters, display recipes and manifest resolvers (Sentinel pack)"],
        ["media"],
    ),
    Capability(
        "gkb",
        "Knowledge base (GKB)",
        "Publish validated reports with evidence and lineage; search, browse and read "
        "artifacts, summaries and projections. Canonical Markdown is authoritative.",
        ["/v1/gkb"],
        ["gkb_"],
        ["gkb", "artifacts"],
        ["geonemo-gkb-publish", "geonemo-gkb-research", "geonemo-report-generation"],
        ["GKB extension schemas and derived-resource renderers (maritime Ship v4)"],
        ["gkb"],
    ),
    Capability(
        "retrieval",
        "Shared retrieval",
        "Build corpora from catalog sources, run embedding jobs, search by text, image or "
        "tensor, and read retrieval artifacts and snapshots.",
        ["/v1/retrieval"],
        ["retrieval_"],
        ["retrieval"],
        ["geonemo-gkb-research", "geonemo-imagery-discovery"],
        ["Retrieval sources (Sentinel-2 SAFE from the Sentinel pack)"],
        ["retrieval"],
    ),
    Capability(
        "models",
        "Embeddings (model hosting)",
        "Pick an embedding setup and default over any hosted or remote encoder. Which model "
        "serves a profile is configuration.",
        ["/v1/embedding-"],
        [],
        ["embedding"],
        [],
        ["Model integrations (Clay pack)", "Encoder input types (`sentinel2`)"],
        ["hosting"],
    ),
    Capability(
        "mcp",
        "MCP tool server",
        "Every toolkit capability as scoped MCP tools for any harness, over streamable HTTP and "
        "stdio, plus the tool catalog that consoles render. Each knowledge card lists its own "
        "tools.",
        ["/v1/console/mcp"],
        [],
        [],
        [],
        ["Tool families add their tools (maritime vessel detection)"],
        ["mcp"],
        ["{mcptier:toolkit} toolkit tools in all."],
        group="core",
    ),
    Capability(
        "toolruns",
        "Async tool runs + GPU hosting",
        "Durable, idempotent GPU jobs with admission, status, cancel and results, GPU time "
        "sharing across controllers, and per-GPU status and control. Each tool family adds its "
        "own routes and MCP tools.",
        ["/v1/status/gpus"],
        [],
        ["gpu"],
        [],
        [
            "Tool families (maritime vessel detection)",
            "GPU job backend port (NeMo Platform Jobs, shared infrastructure)",
        ],
        ["toolruns"],
        [
            "No family-neutral route yet. Families register theirs: today only the maritime "
            "pack's `/v1/vessel-detection` ({ops:/v1/vessel-detection} operations) and "
            "{mcptier:pack} vessel tools."
        ],
        group="tools",
    ),
    Capability(
        "skills",
        "Skills catalog",
        "Procedures that teach any harness to work with geospatial data and the GeoNeMo APIs. "
        "Published as an OCI catalog with a docs site and served as MCP skill resources.",
        [],
        [],
        [],
        [
            "geonemo-imagery-discovery",
            "geonemo-change-analysis",
            "geonemo-gkb-research",
            "geonemo-gkb-publish",
            "geonemo-report-generation",
            "geonemo-api-credentials",
            "geonemo-mcp-credentials",
        ],
        ["Maritime skills (maritime pack)"],
        ["skills"],
        group="skills",
    ),
    Capability(
        "access",
        "Access + identity",
        "Sign in with OIDC, issue and revoke API tokens, record consent, and discover the "
        "service version and what the caller's scope allows.",
        ["/v1/auth", "/v1/discovery", "/v1/console/discovery"],
        [],
        ["credentials", "discovery"],
        ["geonemo-api-credentials", "geonemo-mcp-credentials"],
        ["Tool scopes contributed by packs"],
        ["core-api"],
        group="core",
    ),
    Capability(
        "status",
        "Health + service status",
        "Liveness and readiness, and per-service status, incidents and history. Each toolkit "
        "service reports its own status.",
        ["/v1/health", "/v1/status"],
        [],
        ["status"],
        [],
        ["Health checks contributed by packs"],
        ["core-api"],
        group="core",
    ),
    Capability(
        "events",
        "Event feeds",
        "Read catalog record changes and GKB publications after a stored position. Nothing is "
        "claimed or acknowledged; each feed keeps seven days.",
        ["/v1/events"],
        [],
        ["events"],
        [],
        [],
        ["feeds"],
        group="core",
    ),
]
CAPABILITY_GROUPS = {
    "knowledge": (
        "1  GEOSPATIAL KNOWLEDGE",
        "Large-scale, multispectral, multi-domain data: layers, ontology and embeddings in one "
        "API.",
    ),
    "tools": (
        "2  GEOSPATIAL TOOLS",
        "GPU tool services for any harness, with GPU time sharing and hardware coordination.",
    ),
    "skills": ("3  GEOSPATIAL SKILLS", "Skills for geospatial data and the GeoNeMo APIs."),
    "core": (
        "CORE",
        "The serving code shared by all three: the REST app and MCP server, access, identity, "
        "discovery and per-service status.",
    ),
}
CAPABILITY_ROWS = [["knowledge"], ["tools", "skills"], ["core"]]
CLIENT_SHARED = [
    "client",
    "transport",
    "_base",
    "_models",
    "agent_runs",
    "telemetry_sanitization",
    "operational_records",
    "source_events",
    "trace_links",
    "models",
    "errors",
    "fakes",
    "cli",
    "_moved",
]
METHOD_COLOR = {
    "GET": "#1d5fa6",
    "POST": "#2e7d32",
    "PUT": "#a86b00",
    "PATCH": "#a86b00",
    "DELETE": "#b4361a",
}


def client_classes(module: str) -> list[str]:
    tree = ast.parse((ROOT / CL / f"{module}.py").read_text(encoding="utf-8"))
    return [n.name for n in tree.body if isinstance(n, ast.ClassDef) and n.name.endswith("Client")]


def capability_ops(ctx: dict) -> dict[str, list[tuple[str, list[tuple[str, str]]]]]:
    """Toolkit operations per capability, grouped by path. Fails on an unassigned path."""
    by_cap: dict[str, dict[str, list[tuple[str, str]]]] = defaultdict(lambda: defaultdict(list))
    for method, path, tier, summary in ctx["contracts"]["ops_detail"]:
        if tier != "toolkit":
            continue
        owners = sorted(
            (max(len(p) for p in c.api if path.startswith(p)), c.id)
            for c in CAPABILITIES
            if any(path.startswith(p) for p in c.api)
        )
        if not owners or (len(owners) > 1 and owners[-1][0] == owners[-2][0]):
            raise SystemExit(f"toolkit path {path} matches capabilities {owners}; fix CAPABILITIES")
        by_cap[owners[-1][1]][path].append((method.upper(), summary))
    order = ["GET", "POST", "PUT", "PATCH", "DELETE"]
    return {
        cap: [
            (path, sorted(ops, key=lambda o: order.index(o[0])))
            for path, ops in sorted(paths.items())
        ]
        for cap, paths in by_cap.items()
    }


def check_capability_coverage(ctx: dict) -> None:
    core_tools = [t for t, tier in ctx["contracts"]["tools"] if tier == "toolkit"]
    for tool in core_tools:
        owners = [c.id for c in CAPABILITIES if any(tool.startswith(p) for p in c.tools)]
        if len(owners) != 1:
            raise SystemExit(f"toolkit MCP tool {tool} matches capabilities {owners}")
    core_client = {f.stem for f in files_for(BY_ID["client"].code[0])}
    assigned = {m for c in CAPABILITIES for m in c.client} | set(CLIENT_SHARED)
    if core_client - assigned or assigned - core_client:
        raise SystemExit(
            f"client modules unassigned {sorted(core_client - assigned)} or "
            f"unknown {sorted(assigned - core_client)}"
        )
    core_skills = {
        f.relative_to(ROOT / "skills/skills").parts[0] for f in files_for(BY_ID["skills"].code[0])
    }
    used = {s for c in CAPABILITIES for s in c.skills}
    if core_skills != used:
        raise SystemExit(
            f"skills unassigned {sorted(core_skills - used)} or unknown "
            f"{sorted(used - core_skills)}"
        )


def draw_capability(svg: Svg, cap: Capability, ops, x, y, w, ctx) -> float:
    t = TIERS["toolkit"]
    pad = 14
    inner = Svg()
    tw_max = w - 2 * pad
    n_ops = sum(len(o) for _, o in ops)
    cy = y + 25 + 22
    for ln in wrap(cap.title, 18, tw_max, bold=True):
        inner.rich(x + pad, cy, ln, 18, TEXT, bold=True)
        cy += 22
    for ln in wrap(fmt(cap.does, ctx), 12.5, tw_max):
        inner.rich(x + pad, cy, ln, 12.5, "#2f3a44", mono_fill="#1f3550")
        cy += 17

    def section(label: str, right: str = "", color: str = MUTED) -> None:
        nonlocal cy
        cy += 9
        inner.line(x + pad, cy - 12, x + w - pad, cy - 12, stroke="#d8dde2", sw=1)
        inner.text(x + pad, cy + 2, label, 10.5, color, bold=True, spacing=0.8)
        if right:
            inner.text(x + w - pad, cy + 2, right, 10.5, color, mono=True, anchor="end")
        cy += 17

    def bullets(items, color="#27313a", size=12.0) -> None:
        nonlocal cy
        for it in items:
            inner.text(x + pad, cy, "•", size, color)
            for ln in wrap(fmt(it, ctx), size, tw_max - 13):
                inner.rich(x + pad + 13, cy, ln, size, color, mono_fill=color)
                cy += size + 4
            cy += 1

    section("REST /v1", f"{len(ops)} paths · {n_ops} operations" if ops else "none in the toolkit")
    method_w = 104
    for path, methods in ops:
        tip = "; ".join(f"{m} {s}" for m, s in methods)
        lines = wrap(path, 11.5, tw_max - method_w, all_mono=True)
        inner.add(f"<g><title>{escape(tip)}</title>")
        mx = x + pad
        for m, _ in methods:
            inner.text(mx, cy, m, 10, METHOD_COLOR.get(m, TEXT), bold=True, mono=True)
            mx += tw(m + " ", 10, mono=True)
        for i, ln in enumerate(lines):
            inner.rich(x + pad + method_w, cy, ln, 11.5, "#1f2933")
            if i < len(lines) - 1:
                cy += 15
        inner.add("</g>")
        cy += 15.5
    if cap.notes:
        bullets(cap.notes, "#4a5560", 11.5)
    tools = [
        n
        for n, tier in ctx["contracts"]["tools"]
        if tier == "toolkit" and any(n.startswith(p) for p in cap.tools)
    ]
    section("MCP TOOLS", f"{len(tools)} tools" if tools else "none")
    if tools:
        for ln in wrap("  ".join(tools), 11.5, tw_max, all_mono=True):
            inner.rich(x + pad, cy, ln, 11.5, "#1f2933")
            cy += 15
    if cap.client:
        section("PYTHON CLIENT · geonemo-services-client")
        for mod in cap.client:
            classes = client_classes(mod)
            label = f"`{mod}`" + (": " + ", ".join(f"`{c}`" for c in classes) if classes else "")
            for ln in wrap(label, 12, tw_max):
                inner.rich(x + pad, cy, ln, 12, "#27313a", mono_fill="#1f2933")
                cy += 16
    if cap.skills:
        section("SKILLS")
        bullets([f"`{s}`" for s in cap.skills])
    section("PACKS PLUG IN HERE", color=TIERS["pack"]["ink"])
    bullets(cap.extensions, TIERS["pack"]["ink"])
    section("IMPLEMENTED BY (LEVEL 2 BLOCKS)")
    bullets([", ".join(f"{BY_ID[b].title}" for b in cap.blocks)], "#4a5560", 11.5)
    cy += 6
    h = cy - y
    svg.rect(x, y, w, h, "#ffffff", t["stroke"], 1.6, rx=7)
    svg.add(
        f'<path d="M{x:.1f},{y + 7:.1f} a7,7 0 0 1 7,-7 h{w - 14:.1f} a7,7 0 0 1 7,7 '
        f'v18 h{-w:.1f} z" fill="{t["stroke"]}"/>'
    )
    svg.text(x + pad, y + 17, "TOOLKIT CAPABILITY", 11, "#ffffff", bold=True, spacing=1.2)
    svg.parts.extend(inner.parts)
    return h


def l1_capabilities(ctx: dict) -> str:
    W = 1900
    check_capability_coverage(ctx)
    svg = Svg()
    c = ctx["contracts"]
    ops_by_cap = capability_ops(ctx)
    core_ops = sum(1 for _, tier in c["ops"] if tier == "toolkit")
    core_paths = len({p for p, tier in c["ops"] if tier == "toolkit"})
    core_tools = sum(1 for _, tier in c["tools"] if tier == "toolkit")
    y = page_header(
        svg,
        W,
        "LEVEL 1 · TOOLKIT CAPABILITIES",
        "What the GeoNeMo Toolkit provides",
        "Everything any harness or application can use from a toolkit-only deployment, with no "
        "reference application, no reference orchestration and no pack. Generated from "
        "`contracts/openapi/v1.json`, the MCP catalog, the client package and the skills; "
        "reference and pack routes are left out. Hover a route to see its operation summaries.",
        ctx,
    )

    # Ways in
    svg.text(32, y + 6, "WAYS IN", 15, TEXT, bold=True, spacing=1)
    y += 18
    skills_n = len({s for cap in CAPABILITIES for s in cap.skills})
    skill_res = sum(1 for r in c["resources"] if r.startswith("skill://"))
    channels = [
        (
            "REST API · /v1",
            [
                f"{core_paths} paths, {core_ops} operations in the toolkit "
                f"(of {len(c['ops'])} today)",
                "`services-api` on :8000; target contract `contracts/openapi/core-v1.json`",
                "OIDC session or API token; `Idempotency-Key` on writes",
            ],
        ),
        (
            "MCP",
            [
                f"{core_tools} toolkit tools, scoped per caller by the injected scope file",
                "Streamable HTTP: `services-mcp` on :8200 `/mcp`; stdio: `geonemo-tools`",
                f"{skill_res} skill resources (`skill://...`) and a resource template",
            ],
        ),
        (
            "Python client",
            [
                "`geonemo-services-client`, release tags `client-v*`",
                f"{sum(len(cap.client) for cap in CAPABILITIES)} capability modules plus "
                "transport, errors and offline fakes; `GeoNemoServicesClient` facade",
                "`geonemo` command-line tool",
            ],
        ),
        (
            "Skills",
            [
                f"{skills_n} capability skills, published as an OCI catalog with a docs site",
                "Teach any harness the procedures; served as MCP resources",
                "Validated by `skills-ref` and `skillspector`",
            ],
        ),
        (
            "Admin CLI (host-local)",
            [
                "`geonemo-services`: `database`, `access`, `gkb`, `retrieval`",
                "Not a network API; destructive administration stays on the host (R5, R8)",
            ],
        ),
    ]
    gap = 14
    bw = (W - 64 - gap * (len(channels) - 1)) / len(channels)
    heights = []
    tmp = []
    for i, (title, lines) in enumerate(channels):
        box = Svg()
        bx = 32 + i * (bw + gap)
        cy = y + 24
        box.text(bx + 12, cy, title, 14.5, TIERS["contracts"]["ink"], bold=True)
        cy += 20
        for it in lines:
            box.text(bx + 12, cy, "•", 12, "#3a3000")
            for ln in wrap(it, 12, bw - 36):
                box.rich(bx + 24, cy, ln, 12, "#3a3000", mono_fill="#3a3000")
                cy += 16
            cy += 2
        heights.append(cy - y + 4)
        tmp.append((bx, box))
    hh = max(heights)
    for bx, box in tmp:
        svg.rect(bx, y, bw, hh, TIERS["contracts"]["fill"], TIERS["contracts"]["stroke"], 1.8, rx=8)
        svg.parts.extend(box.parts)
    y += hh + 14

    # Cross-cutting rules
    rules = (
        "Applies to every capability:  tools work without tracking enrollment (R2)  ·  "
        "provider and model binding is configuration (R3)  ·  every call is scoped "
        "(OIDC, API tokens, MCP scope file)  ·  idempotent writes  ·  the toolkit names no "
        "sensor, domain or model (R9)"
    )
    lines = wrap(rules, 13, W - 64 - 32, bold=True)
    rh = 16 + 19 * len(lines) + 4
    svg.rect(32, y, W - 64, rh, "#ffffff", TEXT, 1.6, rx=8)
    for i, ln in enumerate(lines):
        svg.rich(48, y + 24 + i * 19, ln, 13, TEXT, bold=True)
    y += rh + 22

    # Capability cards, grouped by the three capabilities and core
    cw = (W - 64 - 18 * 2) / 3
    for row in CAPABILITY_ROWS:
        x = 32.0
        row_h = 0.0
        for gid in row:
            caps = [cap for cap in CAPABILITIES if cap.group == gid]
            ncols = min(3, len(caps))
            gw = ncols * cw + (ncols - 1) * 18
            title, desc = CAPABILITY_GROUPS[gid]
            dl = wrap(desc, 12.5, gw - 28)
            hh = 30 + 17 * len(dl) + 8
            svg.rect(x, y, gw, hh, TIERS["toolkit"]["stroke"], "none", rx=8)
            svg.text(x + 14, y + 22, title, 15, "#ffffff", bold=True, spacing=0.8)
            for i, ln in enumerate(dl):
                svg.rich(x + 14, y + 42 + i * 17, ln, 12.5, "#e8f1fc")
            hs = [0.0] * ncols
            for cap in caps:
                k = min(range(ncols), key=lambda i: hs[i])
                h = draw_capability(
                    svg,
                    cap,
                    ops_by_cap.get(cap.id, []),
                    x + k * (cw + 18),
                    y + hh + 12 + hs[k],
                    cw,
                    ctx,
                )
                hs[k] += h + 18
            row_h = max(row_h, hh + 12 + max(hs))
            x += gw + 18
        y += row_h + 10

    # Not in the toolkit
    ops = Counter(tier for _, tier in c["ops"])
    tools = Counter(tier for _, tier in c["tools"])
    items = [
        f"Reference application: {ops['refapp']} operations (telemetry, traces, agent and "
        "instance monitoring). See `l2-reference-deploy.svg`.",
        f"Reference orchestration: {ops['reforch']} operations (agents, definitions, imports, "
        "profiles, instances and execution tasks, conversations, deployments, runs, inference "
        f"connections) and {tools['reforch']} agent task MCP tools. See "
        "`l2-reference-deploy.svg`.",
        f"Maritime pack: {c['packs']['maritime']} operations (`/v1/vessel-detection` and the "
        "Ship visualization routes under `/v1/gkb/artifacts/{artifact_id}/ship-visualization`) "
        f"and {tools['pack']} MCP tools, registered as a tool family. See `l2-packs.svg`.",
        f"Sentinel pack: {c['packs']['sentinel']} operation (SAFE product manifests, "
        "`/v1/media/records/{collection}/{record_id}/product-manifest`). See `l2-packs.svg`.",
    ]
    h = text_panel(
        svg,
        32,
        y,
        W - 64,
        "NOT IN THE TOOLKIT (EXCLUDED ABOVE)",
        items,
        color="#4a5560",
        title_color=MUTED,
        size=12,
    )
    return svg.document(
        W,
        int(y + h + 30),
        "GeoNeMo Toolkit capabilities",
        "GeoNeMo Toolkit capabilities with their REST routes, MCP tools, client "
        "modules, skills and pack extension points.",
    )


# ----------------------------------------------------------------------- main

SHEETS = {
    "l2-toolkit-server.svg": lambda ctx: l2_sheet(
        "LEVEL 2 · TOOLKIT SERVER",
        "GeoNeMo Toolkit: core, knowledge and tools (geonemo-server)",
        "Blocks that become `core/`, `knowledge/` and `tools/`, built into one `geonemo-server` "
        "package: one FastAPI process plus its workers. Each card shows where the code lives "
        "today, its target, its libraries, its interfaces and state, and what must change before "
        "it can move. The toolkit names no sensor, domain or model (R9); the red items are the "
        "specific code it still contains.",
        [
            [
                (
                    "toolkit",
                    "GEONEMO TOOLKIT · core/ knowledge/ tools/",
                    TIERS["toolkit"]["sub"],
                    [
                        "core-api",
                        "gkb",
                        "retrieval",
                        "toolruns",
                        "hosting",
                        "media",
                        "catalog",
                        "layers",
                        "feeds",
                        "extensions",
                    ],
                    3,
                    1,
                )
            ]
        ],
        ctx,
    ),
    "l2-toolkit-components.svg": lambda ctx: l2_sheet(
        "LEVEL 2 · TOOLKIT COMPONENTS",
        "GeoNeMo Toolkit: contracts, MCP server, client and skills",
        "Separately packaged toolkit components and the contracts every part shares. Separate "
        "Python environments stay separate (R6): MCP 2.2 for the server and the HTTP MCP "
        "server.",
        [
            [
                (
                    "contracts",
                    "CONTRACTS · contracts/",
                    TIERS["contracts"]["sub"],
                    ["contracts"],
                    1,
                    1,
                ),
                (
                    "toolkit",
                    "GEONEMO TOOLKIT · core/mcp/ contracts/client/ skills/",
                    "The agent APIs and libraries that any harness or application uses directly.",
                    ["mcp", "client", "skills"],
                    2,
                    2,
                ),
            ]
        ],
        ctx,
    ),
    "l2-packs.svg": lambda ctx: l2_sheet(
        "LEVEL 2 · PACKS",
        "Packs: Sentinel, maritime, Clay and Nemotron",
        "Optional, reusable extensions that are specific to a sensor, a domain or a model. They "
        "live in `packs/`, outside the toolkit's required folders: the toolkit never imports "
        "them, and they plug in through the core extension registry. GPU models run in their "
        "own images, never in the API process.",
        [
            [
                (
                    "pack",
                    PACKS["sentinel"]["title"],
                    PACKS["sentinel"]["sub"],
                    ["sentinel-acq", "sentinel-media", "pipeline"],
                    3,
                    1,
                ),
            ],
            [
                (
                    "pack",
                    PACKS["maritime"]["title"],
                    PACKS["maritime"]["sub"],
                    ["maritime-pack", "detectors"],
                    2,
                    2,
                ),
                (
                    "pack",
                    PACKS["clay"]["title"],
                    PACKS["clay"]["sub"],
                    ["clay"],
                    1,
                    1,
                ),
                (
                    "pack",
                    PACKS["nemotron"]["title"],
                    PACKS["nemotron"]["sub"],
                    ["nemotron"],
                    1,
                    1,
                ),
            ],
        ],
        ctx,
    ),
    "l2-reference-deploy.svg": lambda ctx: l2_sheet(
        "LEVEL 2 · REFERENCE AND DEPLOY",
        "The reference implementations and deployment",
        "The optional reference application and reference orchestration, which also hold the "
        "maritime use case, and the deployment stacks. Neither the toolkit nor packs may import "
        "the reference parts, and the two reference parts meet only at the agent service API.",
        [
            [
                (
                    "refapp",
                    "REFERENCE APPLICATION · reference/application/",
                    TIERS["refapp"]["sub"],
                    ["console", "monitoring"],
                    2,
                    1,
                )
            ],
            [
                (
                    "reforch",
                    "REFERENCE ORCHESTRATION · reference/orchestration/",
                    TIERS["reforch"]["sub"],
                    [
                        "control",
                        "generic-agents",
                        "maritime-agents",
                        "local",
                        "harness",
                        "agent-sdk",
                        "providers",
                    ],
                    3,
                    1,
                )
            ],
            [
                ("deploy", "DEPLOY · deploy/", TIERS["deploy"]["sub"], ["deploy"], 1, 1),
            ],
        ],
        ctx,
    ),
    "l1-toolkit-capabilities.svg": l1_capabilities,
    "l1-boundary.svg": l1_boundary,
    "l1-runtime.svg": l1_runtime,
    "l3-libraries.svg": l3_libraries,
}


def build() -> dict[str, str]:
    own = ownership()
    ctx = {
        "contracts": contract_stats(),
        "compose": compose_services(),
        "measured": {b.id: measure(b) for b in BLOCKS},
        "ownership": own,
        "pkgfiles": set(package_files()),
    }
    ctx["edges"] = cross_tier_imports(own)
    outputs = {name: fn(ctx) for name, fn in SHEETS.items()}
    for name, mode in concept.OUTPUTS.items():
        outputs[f"../{name}"] = concept.render(mode)
    return outputs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="fail if any SVG is out of date")
    args = parser.parse_args()
    if not DESIGN.is_dir():
        # A public copy leaves out the maintainers' design folder, where these sheets live.
        print(f"{DESIGN.relative_to(ROOT)} is not in this copy; no engineering sheets to draw")
        return 0
    outputs = build()
    stale = []
    for name, content in outputs.items():
        path = (OUT / name).resolve()
        if args.check:
            if not path.exists() or path.read_text() != content:
                stale.append(str(path.relative_to(ROOT)))
        else:
            path.write_text(content)
            print(f"wrote {path.relative_to(ROOT)}")
    if stale:
        print(
            "out of date: " + ", ".join(stale) + "; run python3 docs/diagrams/build.py",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

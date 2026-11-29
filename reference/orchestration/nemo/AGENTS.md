<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# AGENTS.md — GeoNeMo NeMo agents

This folder packages native GeoNeMo agents for NVIDIA NeMo Platform. Agent behavior is
declared in `../templates/agents/*-spec/agent.yaml` (domain-neutral templates) and
`../maritime/agents/*-spec/agent.yaml` (the maritime use case), each root with its own
`catalog.yaml`; portable procedures and deterministic scripts remain in
the skills, and data and API contracts remain in the GeoNeMo server.

The checked-in agents are examples, not a closed registry. It also packages a thin,
commit-addressed Platform-derived toolchain image and Docker-only developer/release wrappers. The
persistent runtime, public API, and Agent Console belong to the agent service.

## Invariants

- Use `config_format: nemo-agents-spec-v1` and the Platform-managed DeepAgents harness.
- Keep each agent single-role. Do not add subagents or enable the DeepAgents `task` tool.
- Expose GeoNeMo capabilities only through the narrow `geonemo-tools` stdio MCP server. Do not add
  another service client, model transport, generic tool surface, or direct HTTP tool API outside
  that bridge.
- Keep source and exported definitions free of project, collection, server, model-provider,
  Phoenix, and credential bindings. The agent service injects them at deployment through the fixed scope-file
  selector and a deployment config. Never accept any of those values from an invocation.
- Package only role-approved skills from the full commit in `skills.commit`. Do not follow a branch
  or download mutable skill code at runtime.
- Keep shell execution and unrestricted filesystem tools blocked. Retain only the virtual-mode
  `read_file` needed for progressive skill/reference loading; skill scripts are invoked by the
  scoped MCP host, not through a general-purpose shell.
- Role workflows publish their ordinary durable GKB output through the creation-time scoped bridge.
  The bridge enforces immutable routing scope and generates idempotency keys.
- Send agent/model/tool telemetry through NeMo Relay using the typed OpenInference OTLP projection.
  Never put secrets or raw credentials in telemetry resource attributes.
- The agent service binds agent and detector inference to the owner-selected hosted gateway at deployment.
  Consume injected credentials only; never retrieve provider keys or discover private Platform secrets.
- Expose persistent agent lifecycle and interaction only through the agent service. NeMo Platform is
  private runtime infrastructure; do not add an agents-owned control plane, UI, scheduler, or
  database.

## Verification

Discover every native agent directory, validate it through the exact locked NeMo Platform release,
materialize an endpoint-free release tree, enforce the archive limits, and package each agent with
`nemo agents package`. Exercise Docker-only direct invocation and the agent service import and run contracts.

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Glossary

The terms this documentation uses.

| Term | Meaning |
|---|---|
| Agent definition | An editable description of an agent: its profile, tools and launch requirements, served by the agent service. |
| Agent deployment | A release of an agent running on the private NeMo Platform. |
| Agent instance | A launched agent that owns durable tasks, a wake policy and history. |
| Agent release | An immutable record of an agent: its native definition tree and its image digest. |
| Agent run | One execution of an agent inside a conversation or task. |
| Agent template | A reusable agent definition (`agent.yaml`) that is not tied to a domain, in `reference/orchestration/templates/`. It defines one agent, not a workflow across agents. |
| API role | Which routes one server process serves: `all`, `toolkit`, `agent-service` or `monitoring`. See {doc}`/deploy/api-roles`. |
| Bridge | The narrow MCP bridge that agent code uses to reach the server with only its generated scope. |
| Canonical root | The directory of Markdown that is the authoritative GKB store. One writer set owns each root. |
| Catalog record | A catalog entry with an ID, collection, text, metadata, geometry and acquisition time. Storage details are not exposed. |
| Collection | A named set of catalog records. The collection name is its ID. |
| Collection layer | A versioned, schema-governed view of a collection's records with a source authority, and assets that describe controlled resources. |
| Embedding adapter | A pack's request codec that turns values into the body a model endpoint expects, named by an embedding profile's `adapter`. |
| Embedding model | A registered model that turns media or text into vectors. |
| Embedding profile | A named choice of embedding models and spaces that retrieval searches, listed in `embedding-models.yaml`. |
| Event wake | A trigger that continues an agent instance when subscribed catalog or GKB content changes. |
| Example host | `geonemo.example.com` stands for your server's address throughout this site. |
| GKB | The Geospatial Knowledge Base: Markdown artifacts with front matter, stored on disk, published and searched through the API. |
| GKB extension | A namespaced schema, such as `geonemo.ship-detection/v4`, that a pack pins for the `extensions` of knowledge artifacts. |
| Governed access | Access through the server's APIs only, limited by the caller's scopes, with idempotent writes and evidence-carrying GKB reports. Backing stores are never exposed. |
| Harness | The program that runs an AI agent and connects it to tools, such as Codex, Cursor or Claude Code. |
| Idempotency key | A caller-supplied key that makes a retried write return the first result. |
| MCP | Model Context Protocol: the protocol agent harnesses use to list and call tools and read resources. |
| MCP tool family | A group of MCP tools that a part registers, such as the vessel-detection tools. |
| Media | Imagery that a catalog record references, read through the media API by collection and record ID, never by path. |
| Milvus | The optional vector database that serves retrieval indexes. |
| Native agent | An agent defined by one `agent.yaml` (`nemo-agents-spec-v1`) and released as an immutable image. |
| NeMo Platform | The NVIDIA platform the reference orchestration runs agents on. It needs private access. |
| Ontology | A versioned vocabulary that the knowledge base serves through the `ontology_get` and `ontology_search` tools. |
| Pack | An optional part that adds a sensor, a model or a tool family to the server. |
| Part | An optional piece the server mounts: a pack, the monitoring application or the agent service. |
| Parts list | The `parts.yaml` of a deployment: the parts it loads and the providers it binds. |
| Phoenix | The trace viewer in the local stack and monitoring; it stores OpenTelemetry traces. |
| Project | The `project_id` a client sends as organizational metadata. It is not an authorization or tenant boundary. |
| Projection | A PostgreSQL view of the canonical Markdown that can be rebuilt from it. |
| Provider | A named binding in the parts list that selects an implementation, such as `agent_orchestration` or `gpu_job_backend`. |
| Reference part | Code under `reference/`, the Agent Console, Monitoring and the agent service, given as a working baseline to customize or replace. |
| Retrieval corpus | A fixed or maintained set of sources whose embeddings are prepared and searched together through `/v1/retrieval`. |
| Retrieval model | A pack's recipes, preparers and encoder that shared retrieval runs for one embedding model. |
| Scope | A permission on a token or session, such as `services:read`, that limits which API areas the caller can use. Not the same as a scope file. |
| Scope file | A JSON file that limits an MCP connection to named tools and collections. See {doc}`/use/mcp`. |
| Skill | A portable, versioned procedure with a `SKILL.md`, optional scripts and references, served through MCP. |
| Tool run | An asynchronous run that a tool family starts, leased by the tool-run engine and driven to a terminal state. |

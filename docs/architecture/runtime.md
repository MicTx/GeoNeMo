<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Runtime

:::{figure} /diagrams/runtime.svg
:alt: Runtime containers and state
:width: 100%
:::

The containers of the production stack by the tier that owns them, and the state each tier
keeps. A toolkit-only deployment is the toolkit column plus shared infrastructure.

| Tier | Containers |
|---|---|
| Toolkit (server image) | `services-api`, `services-mcp`, `gkb-worker`, `retrieval-worker` (profile `retrieval`), `gkb-maintenance`, `health-monitor`, `database-admin` (profile `administration`), `gkb-backup` (profile `gkb-backup`) |
| Packs (compose overlays) | `vessel-storage-init`, `vessel-controller`, and model containers such as `clay-triton`, `nemotron-vl` |
| Applications | `console`, `monitoring-api`, `phoenix`, `telemetry-retention`, `agent-monitor` and `dcgm-exporter` (profile `agent-monitoring`) |
| Orchestration | `agent-service-api`, `agent-controller` |
| Shared infrastructure | `postgres` (PostGIS), `nemo-platform` (private), `web-ingress` |

## State

| State | Kind | Authority |
|---|---|---|
| Canonical GKB root | Markdown on disk | Authoritative. One writer set per root |
| `geonemo_gkb` | PostgreSQL schema | Projection, rebuildable from the root |
| `catalog` | PostgreSQL schema | Catalog records and footprints, layers, ontology, event feeds |
| `geonemo_retrieval` | PostgreSQL schema | Embedding jobs, corpora, artifact registry |
| `geonemo_tools` | PostgreSQL schema | Tool-run records |
| `geonemo_telemetry` | PostgreSQL schema | Traces and reports for monitoring |
| `geonemo_agents` | PostgreSQL schema | Releases, deployments, instances, conversations, runs, wakes |
| Vector indexes | Milvus, optional | Provisioned by the operator |
| Media and staging | Files on disk | Products, chips, tool-run staging |
| NeMo Platform | Private | Agent deployments, files, GPU jobs |

## Topology

The deployment topology, with the entry points and the volumes, is in
{doc}`/deploy/index`. Ports are in {doc}`/deploy/compose` (defaults) and
{doc}`/deploy/local-stack` (development stack).

The toolkit API forwards the agent service's and monitoring's paths to their own processes.
Volumes: `gkb_data`, `services_state`, `media_data`, `collection_assets`.

## Administration and trust

Reset, migration, restore, reconciliation and deletion are host-local commands
(`geonemo-services`, run in `database-admin`), never remote APIs. The v1 deployment assumes
a trusted network. It does not provide tenant isolation.

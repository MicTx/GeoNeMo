<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Deploy

Guides for operators: running the GeoNeMo server, choosing which parts it loads, configuring
it and administering it on the host.

:::{figure} /diagrams/deployment.svg
:alt: Deployment topology of the development composition
:width: 100%
:::

One server image runs every process: three API roles, the MCP server and the workers. Only
the entry points publish ports. PostgreSQL holds rebuildable projections; the canonical GKB
Markdown root on a volume is the source of truth.

## What the deployment includes

| Component | Role |
|---|---|
| PostgreSQL 16 with PostGIS | Catalog, telemetry, health, agent control and retrieval registry; rebuildable projections of the GKB |
| GKB canonical root | Markdown on a volume; the source of truth, with one writer set per root |
| Milvus (AiSAQ) | Optional CPU and SSD vector serving for shared retrieval |
| Phoenix | Traces |
| Media gateway | Optional; resolves only catalog records under configured roots and never accepts caller-supplied paths or fetches remote media |
| S3-compatible store | Optional recovery copies of the GKB |

PostgreSQL DSNs, Milvus administration, the GKB root, provider credentials and destructive
operations stay behind the server. Clients use the versioned API or the typed client.

## The operator path

Start with the {doc}`local stack <local-stack>` to see the whole composition on one
machine, then work through the pages below in order.

Reference pages are generated from the code: {doc}`/_generated/reference/compose`,
{doc}`/_generated/reference/settings`, {doc}`/_generated/reference/parts` and
{doc}`/_generated/reference/server-cli`.

```{toctree}
:maxdepth: 1

local-stack
compose
configuration
parts
api-roles
models
administration
observability
upgrade
production
```

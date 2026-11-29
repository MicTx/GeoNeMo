<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# GeoNeMo Toolkit

**Make your agent a Geospatial Agent.**

The GeoNeMo Toolkit turns general-purpose AI agents into Geospatial Agents. It gives them the
skills, knowledge, tools and agent designs to understand and act on geospatial data.
Compute-heavy workloads are accelerated by NVIDIA GPUs, so Geospatial Agents answer with low
latency and work at scale.

| It provides | What that is |
|---|---|
| Skills | Procedures that teach an agent to understand and navigate large data corpora with complex analytical tools, loaded over MCP |
| Knowledge | Access to and management of geospatial data: a catalog with spatial and temporal search, map layers, georeferenced media and retrieval over embeddings. Agents collaborate through the Geospatial Knowledge Base (GKB): each publishes findings with evidence, and others read them and are notified of changes |
| Tools | A scheduling infrastructure for GPU-accelerated tool runs: durable jobs with admission and GPU time sharing across agents |
| Agent designs | A reference agent service on NeMo Platform, example agents and agent templates, and the Agent Console |

Agents connect through MCP. Applications use the versioned REST API or the typed Python
client. Every call is limited by the caller's scopes, and agents never reach the stores
behind the API ({doc}`use/credentials`).

Packs add sensors and models ({doc}`architecture/capabilities`). The Toolkit is one part of
GeoNeMo, beside cuRF and cuGeo.

:::{figure} /diagrams/overview.svg
:alt: GeoNeMo Toolkit overview
:width: 100%
:::

## Start here

The quickest way to see the Toolkit work is the tutorial {doc}`get-started/similar-chips`.
On one NVIDIA GPU it takes five days of public satellite imagery of a port from pixels to
an agent's answer: starting from one example, the agent finds the image chips that show
ships and records a finding.

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card} New to the Toolkit
:link: get-started/index
:link-type: doc

Install from a checkout, then find ships in five days of satellite imagery of a port on your GPU.
:::

:::{grid-item-card} Integrate
:link: use/index
:link-type: doc

Call the REST API, connect an MCP harness, or use the typed Python client.
:::

:::{grid-item-card} Operate
:link: deploy/index
:link-type: doc

Run, configure and secure the server.
:::

:::{grid-item-card} Extend
:link: extend/index
:link-type: doc

Write a pack, an MCP tool family, a skill or an agent.
:::
::::

## Components

| Piece | Required | What it is |
|---|---|---|
| Toolkit | Yes | The server: knowledge, tools, skills and the core that serves them |
| Packs | No | Sensors, models and tool families: Sentinel, Maritime (vessel detection), Clay and Nemotron |
| Reference parts | No | The Agent Console, Monitoring and an agent service on NeMo Platform. A working baseline to build on: customize or replace them |
| Contracts | Yes | The OpenAPI documents, the MCP tool catalog and the typed client |

A deployment lists the parts it loads in its parts list, and the server loads only those.
Toolkit code has no import statement for a pack or reference part; it loads them by module name.
See {doc}`architecture/index`.

## Interfaces

| Interface | Use it when | Guide |
|---|---|---|
| Python client (`geonemo-client`) | You write Python; includes offline fakes, and a `geonemo` command for sign-in and connections | {doc}`use/python-client` |
| REST API (`/v1`) | Your client is not Python, or you want the contract directly | {doc}`use/rest` |
| MCP server | An agent harness such as Codex, Cursor or Claude Code calls tools | {doc}`use/mcp` |
| Skills | An agent needs the reviewed procedures for those tools | {doc}`use/skills` |

## Repository organization

| Folder | Holds |
|---|---|
| `core/`, `knowledge/`, `tools/` | The server (`geonemo-server`); the MCP server is in `core/mcp/` |
| `packs/` | The optional packs |
| `skills/` | The skills catalog |
| `reference/application/` | The reference Agent Console and Monitoring |
| `reference/orchestration/` | The reference agent service, NeMo agent releases and agent templates |
| `contracts/` | The typed client, the OpenAPI documents and the schemas |
| `deploy/` | Compose files, images, configuration and the local development stack |
| `docs/` | This site |

Contributors start at {doc}`contribute/index`.

```{toctree}
:hidden:
:maxdepth: 2
:caption: Learn

get-started/index
architecture/index
```

```{toctree}
:hidden:
:maxdepth: 2
:caption: Use and operate

use/index
deploy/index
```

```{toctree}
:hidden:
:maxdepth: 2
:caption: Build

extend/index
contribute/index
```

```{toctree}
:hidden:
:maxdepth: 2
:caption: Reference

reference/index
roadmap
glossary
```

```{toctree}
:hidden:
:maxdepth: 2
:caption: Parts and skills

_parts/skills/index
_parts/index
```


```{toctree}
:hidden:
:maxdepth: 1
:caption: Resources

resources/index
```

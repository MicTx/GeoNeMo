<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Architecture

:::{figure} /diagrams/overview.svg
:alt: GeoNeMo Toolkit overview
:width: 100%
:::

This diagram colors each tier as follows, and the other diagrams use the same colors:

| Tier | Color and outline | Meaning |
|---|---|---|
| Toolkit | Green, solid | Required |
| Packs | Dark green, dashed | Optional extension |
| Reference parts | Purple, dashed, CUSTOMIZE tag | Yours to customize or replace |
| Contracts | Black, white fill | The open APIs |

Here the state each tier keeps is listed inside its box. Two more styles appear only on
other pages: gray boxes for shared infrastructure on the {doc}`runtime` and
{doc}`/deploy/index` diagrams, and gray dotted lanes for state, such as databases and the
GKB root, on the flow diagrams.

The GeoNeMo Toolkit is a server plus the contracts that describe it. Applications sit on
top. The toolkit and agent orchestration sit side by side, each with its own API. Packs plug
in below the toolkit.

## Layers

| Layer | Holds | Required |
|---|---|---|
| Applications | Agent Console, Monitoring | No; customize or replace |
| Toolkit | Knowledge, tools, skills and core | Yes |
| Packs | Sentinel, Maritime, Clay, Nemotron | No |
| Agent orchestration | Agent service, NeMo agent runtime, agent templates, maritime agents | No; customize or replace |
| Contracts | OpenAPI files, the MCP tool catalog, the typed client | Yes |

The toolkit names no sensor, domain or model. Packs add them. The reference applications
and orchestration are a working baseline to build on: change them or replace them
({doc}`/extend/index`).

## Two APIs

| API | Offers | Served by |
|---|---|---|
| Toolkit APIs | REST `/v1`, MCP tools, skills | `services-api`, `services-mcp` |
| Agent service API | Launch, observe and converse with agents | `agent-service-api` |

Agents reach the toolkit through MCP tools, skill resources and REST `/v1` with scoped
credentials. Applications use the same two APIs as any other client.

## Dependency direction

Toolkit code has no import statement for a pack or a reference part; it loads them by module
name. The rules and the check are in
{doc}`/contribute/import-rules`.

## Pages

```{toctree}
:maxdepth: 1

capabilities
knowledge
gkb
retrieval
tools
skills
core
parts
packs
orchestration
applications
clients
runtime
```

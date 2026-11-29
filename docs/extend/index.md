<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Extend

:::{figure} /diagrams/flow-parts.svg
:alt: How a part reaches the server
:width: 100%
:::

The Toolkit grows by adding parts. A part is a folder with a `part.py` that registers what
it brings, and a line in a deployment's parts list. Core loads each listed part by module
name, so a deployment without the part loads none of it. See {doc}`/architecture/parts` for
the loading order. The one change to core is for an MCP tool family, whose module is added
to the MCP server's list of families ({doc}`mcp-tool-family`).

| To add | Guide | Registered through |
|---|---|---|
| A sensor, model, API area or admin command | {doc}`write-a-pack` | `register(registry)` in `part.py` |
| Tools an agent harness can call | {doc}`mcp-tool-family` | A family module the MCP server loads |
| A schema for a kind of GKB finding | {doc}`gkb-extension` | `registry.add_gkb_extensions` |
| A source of records with its own schema | {doc}`collection-layer` | `LayerService` adapter |
| A model for embedding retrieval | {doc}`embedding-adapter` | `add_embedding_adapter`, `add_retrieval_model` |
| A procedure for an agent | {doc}`write-a-skill` | A skill folder |
| A native agent | {doc}`write-an-agent` | `agent.yaml` and `geonemo-agent` |
| Your own orchestration | {doc}`custom-orchestration` | The agent service API and the orchestration port |

A custom GPU tool is not yet an extension point. Tool runs work today only for the
vessel-detection family, whose worker images implement the tool worker contract
({doc}`/roadmap`).

## Customize the reference parts

The parts under `reference/` (purple in the diagrams) are not part of the toolkit, but
they are the baseline to build on: they work end to end and show how an application and an
orchestration use the toolkit. Start from them, change them, or replace them. Toolkit code
has no import statement for them, and they use the same APIs as any client.

| Reference part | Change it in | Or replace it with |
|---|---|---|
| Agent Console, Monitoring | `reference/application/` | Any application that uses the toolkit and agent service APIs |
| Agent service, NeMo agent runtime, agent templates | `reference/orchestration/` | Any orchestration that serves the agent service API ({doc}`custom-orchestration`) |

A deployment chooses its reference parts in its parts list ({doc}`/architecture/parts`).

## Rules

Rules that apply to every extension:

- A part may import the toolkit and the packs it requires, never the reverse. See
  {doc}`/contribute/import-rules`.
- A part never reaches a backing store of another part. Clients use the versioned API.
- Offline tests come with the part. See {doc}`/contribute/testing`.

```{toctree}
:maxdepth: 1

write-a-pack
mcp-tool-family
gkb-extension
collection-layer
embedding-adapter
write-a-skill
write-an-agent
custom-orchestration
```

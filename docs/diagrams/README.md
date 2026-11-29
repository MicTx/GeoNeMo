<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Documentation diagrams

The SVGs in this folder are drawn by [`published.py`](published.py) and used by the
documentation site. They show the code as built: no counts of files or lines, no library
versions and nothing that is planned, except `overview-target.svg`, which belongs to the
Roadmap page. The numbers-heavy engineering diagrams are separate and unpublished: `build.py` and
`concept.py` draw them into the maintainers' design folder, `docs/design/`, and do nothing
in a copy without it.

## Colors

One palette, taken from the documentation site's NVIDIA theme, colors every sheet by tier.
A tier is never told by color alone: the outline style and the label say the same.

| Tier | Color and outline | Meaning |
| --- | --- | --- |
| Toolkit | NVIDIA green `#76b900` outline, light green fill, dark green text, solid | Required: knowledge, tools, skills and core |
| Packs | Dark green `#004831` outline, dashed | Optional sensor, domain or model extension |
| Reference application, reference orchestration | Purple `#952fc6` outline, light purple fill, dashed, a CUSTOMIZE tag | Starting points a deployment customizes or replaces |
| Contracts | Black outline, white fill, solid | The open APIs, the schemas and the typed client |
| Deploy and infrastructure | Light gray fill, solid | Compositions and shared images |
| State | White, gray dotted outline | Where a tier keeps data |

On the flow sheets a green disc numbers each step on the lane that starts it, gray arrows
are calls, and dashed gray arrows are replies. REST routes are dark green, MCP tools
black and skill resources green, all in monospace. A gray box is a note. Text on the green
bars is black, and every text color has at least a 4.5:1 contrast on its fill.

Each sheet is written twice: `<name>.svg` on a white card and `<name>-dark.svg` on the
site's dark surface. Pages reference the light file only; `docs/_ext/geonemo_diagrams.py`
adds the dark file, and the theme shows the one that matches its light or dark mode.
`published.py` holds both palettes (`DARK_SHAPE`, `DARK_TEXT`) and fails on a color that
has no dark value. `build.py` keeps the design sheets' colors, so the engineering diagrams
do not change.

## Structure sheets

| SVG | Shows |
| --- | --- |
| `overview.svg` | The toolkit (knowledge, tools, skills, core), packs, agent orchestration, applications and the APIs between them |
| `overview-target.svg` | The same with the planned parts, shaded built, partial or missing (Roadmap) |
| `capabilities.svg` | Toolkit capabilities with their REST route groups, MCP tools and skills |
| `runtime.svg` | Containers of the production stack by tier, and the state each tier keeps |
| `deployment.svg` | The development composition: entry-point ports, the three API roles, MCP, workers and state |
| `knowledge.svg`, `tools.svg`, `core.svg` | The blocks of each toolkit part, with their routes, tools, containers and state |
| `packs.svg` | The Sentinel, Maritime, Clay and Nemotron packs |
| `orchestration.svg`, `applications.svg` | The reference agent orchestration and the reference applications |

## Flow sheets

| SVG | Shows |
| --- | --- |
| `flow-client-rest.svg` | A call through the typed client to the REST API |
| `flow-client-mcp.svg` | An agent harness through the MCP server, with skills as resources |
| `flow-request.svg` | One request inside the server: access, routing, handler, state, spans |
| `flow-parts.svg` | How the parts list, the part registry and `register(registry)` load a part |
| `flow-gkb.svg` | A knowledge-base write: canonical Markdown first, PostgreSQL projection after |
| `flow-retrieval.svg` | A corpus, an embedding job and a search |
| `flow-tool-run.svg` | An asynchronous tool run on a GPU job |
| `flow-sentinel-ingest.svg` | Sentinel acquisition and ingest into the catalog |
| `flow-agent-service.svg` | Agent definitions, releases, deployments, runs and event wakes |

## How they are checked

The structure sheets are built from the same declarations as the engineering diagrams
(`build.py`): the tier colors, the capability list, the Compose services and the contracts.
The steps of the flow sheets are written by hand in [`flows.py`](flows.py). `published.py`
checks every name in them, and fails when one is wrong:

- REST operations against `contracts/openapi/v1.json`;
- MCP tools and skill resources against `contracts/mcp/tools-v1.json`;
- containers against the Compose stacks (`deploy/compose_files.py`);
- parts against `deploy/production/parts.yaml`;
- code symbols by parsing the source (file and name must exist);
- paths against the working tree.

## Regenerate

```bash
python3 docs/diagrams/published.py
```

```bash
python3 docs/diagrams/published.py --check
```

The `published_diagrams` CI job runs `--check` on every merge request and on `main`. It
does not depend on measured numbers, so no other change makes it fail unless it renames
something a diagram names. In a checkout without the inputs (a toolkit-only checkout), `--check`
says so and skips. Both scripts use the standard library only (Python 3.11 or later).

`build.py` and `concept.py` hold the engineering diagrams (`build.py --check`, the
`design_diagrams` job) and the shared drawing code. `overview-target.svg` is drawn by
`concept.py`, whose hand-set status of each capability is the only place the built, partial
and missing shading comes from.

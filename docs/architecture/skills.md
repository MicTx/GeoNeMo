<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Skills

:::{figure} /diagrams/flow-client-mcp.svg
:alt: Agent harness to the MCP server
:width: 100%
:::

The diagram shows the MCP route. Steps 12-14 read a skill as a resource
(`skill://<skill>/SKILL.md`) from the same server that serves the tools.

Skills are portable procedures that teach an agent harness how to work with geospatial data
and the GeoNeMo APIs. They hold instructions and small offline scripts, not an agent loop,
service clients, credentials or state.

## A skill

A skill is a folder in the Agent Skills format.

```text
geonemo-<name>/
  SKILL.md
  skill-card.md
  evals/scenarios.json
  references/
  scripts/
```

| Item | Holds |
|---|---|
| `SKILL.md` | Activation, workflow, safety and output guidance |
| `skill-card.md` | Ownership, risk, dependencies and mitigations |
| `evals/` | Deterministic workflow scenarios |
| `references/` | Guidance loaded on demand |
| `scripts/` | Optional deterministic one-shot utilities; no network access |

## Catalog

The toolkit's skills are in `skills/skills/`: `geonemo-imagery-discovery`,
`geonemo-change-analysis`, `geonemo-gkb-research`, `geonemo-gkb-publish`,
`geonemo-report-generation`, `geonemo-api-credentials` and `geonemo-mcp-credentials`.
Packs and reference parts keep their own skills in their folder, and the deployment's parts
list decides which are published. The full text of each is in the
{doc}`generated skills section </_parts/skills/index>`.

## Delivery to harnesses

| Route | How |
|---|---|
| MCP resources | The MCP server serves each reviewed skill as `skill://<skill>/SKILL.md`, with supporting files at `skill://{skill}/{+path}` |
| OCI catalog | CI packages the skills as a commit-addressed, data-only OCI artifact that a deployment pins |
| `npx skills` | `npx --yes skills@1.5.22 add .` from a checkout installs the toolkit's skills into a harness ({doc}`/use/skills`) |

See {doc}`clients` for the MCP path.

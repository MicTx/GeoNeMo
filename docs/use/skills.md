<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Install and use skills

Skills are portable instructions that tell an agent when and how to use the Toolkit's tools.
A skill carries no client, credentials or tools; connect those separately ({doc}`mcp`).

## Prerequisites

- An agent harness that supports Agent Skills or MCP resources.
- A connection to the GeoNeMo MCP server ({doc}`mcp`) for the tools the skills call.

## Read skills over MCP

If your harness reads MCP resources, the connection already provides every reviewed skill as
`skill://<skill>/SKILL.md`. Nothing more to install.

## Install from a checkout

When the harness only discovers skills on the filesystem, install from a checkout with the
Skills CLI:

```sh
npx --yes skills@1.5.22 add . --list
npx --yes skills@1.5.22 add . \
  --skill geonemo-imagery-discovery --agent <client> --yes
```

| Source | Provides |
|---|---|
| `skills/` in a checkout | The Toolkit's skills |
| A pack folder such as `packs/maritime` | That pack's skills |
| `<skills-repository-url>` | The same, from a hosted copy of the repository, if you have one |

Run the commands from the folder named in the first column, or pass it as the source.
Installing a skill does not connect its tools.

## Use a skill

Describe the task; the harness activates the skill whose description matches. Each skill
states its triggers, its workflow and what it must never do, for example to stop when a
required tool is absent rather than substitute raw requests.

## Result

The agent follows the skill's workflow through the connected tools. The skills and what each
does are in the {doc}`/_parts/skills/index` catalog.

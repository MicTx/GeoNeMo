<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# GeoNeMo Skills

The canonical source of the Toolkit's portable
[Agent Skills](https://agentskills.io/specification). A skill tells an agent when and how to
use capabilities the host provides. A skill contains no agent loop, client, credential store,
model call or executable MCP tool.

A code editor or agent host can load these skills and connect directly to the server; there is
no `geonemo-agents` process to run.

The published documentation describes how to use them: see the Use section, "Install and use
skills", and the generated skills catalog.

## What is here

| Skill | Purpose |
|---|---|
| `geonemo-api-credentials` | Sign in to the REST API, CLI and Python client |
| `geonemo-mcp-credentials` | Authorize an HTTP MCP connection |
| `geonemo-imagery-discovery` | Find and read catalog records |
| `geonemo-change-analysis` | Compare imagery over time |
| `geonemo-gkb-research` | Read the knowledge base |
| `geonemo-gkb-publish` | Publish knowledge artifacts |
| `geonemo-report-generation` | Build reports from findings |

Optional parts keep their own skills in their folders:
`packs/maritime/skills/` (vessel detection and ship knowledge) and
`reference/orchestration/templates/skills/` (agent execution). They use this folder's checks and
tool catalog. The catalog artifact and the docs site hold the Toolkit's skills plus the skills of
the parts in `deploy/production/parts.yaml`.

## Layout

| Path | Holds |
|---|---|
| `skills/<skill>/SKILL.md` | Activation, workflow, safety and output guidance |
| `skills/<skill>/skill-card.md` | Ownership, risk, dependencies, mitigations |
| `skills/<skill>/evals/scenarios.json` | Workflow contracts and negative mutants |
| `skills/<skill>/references/` | Progressive domain guidance |
| `skills/<skill>/scripts/` | Optional deterministic, one-shot utilities |
| `contracts/` | Pinned tool schemas and host adapter overlays |
| `catalog/` | Assembly of the data-only catalog artifact |
| `tests/`, `script_tests/` | Offline tests, never installed as skill resources |

Scripts take command-line arguments and JSON, work only on staged inputs and outputs, and make
no network requests. Run a script's `--help` before use.

## Validate

From this folder:

```bash
for skill in skills/*; do
  uvx --from 'git+https://github.com/agentskills/agentskills.git@69ef37e9424c0a7ea9dd2293b559e43ec8176379#subdirectory=skills-ref' \
    skills-ref validate "$skill"
  uvx --from 'git+https://github.com/NVIDIA/SkillSpector.git@5680c2c3008e63c9979bbbe08221ee4c2dcd17ee' \
    skillspector scan "$skill" --no-llm --baseline .skillspector-baseline.yaml
done
python -m pytest -q tests script_tests
python tests/skill_contracts.py \
  --skills-dir skills \
  --tool-catalog contracts/geonemo-services-tools.json \
  --output-dir artifacts/skill-contracts
```

The contract check runs each skill's scenarios against a passing trace and named negative
mutants, and validates every tool call against the pinned tool catalog. It needs no model key,
live service or GPU. For a script with PEP 723 metadata, refresh its lock with
`uv lock --script <path>` and verify it with `--check`.

## Install

List or install skills with the Skills CLI, from a checkout of the repository:

```bash
npx --yes skills@1.5.22 add <skills-repository-url> --list
npx --yes skills@1.5.22 add <skills-repository-url> \
  --skill geonemo-<name> --agent <client> --yes
```

The CLI finds the Toolkit's skills under `skills/skills/`. For a local checkout, use its
`skills/` folder as the source. A part's skills install from the part's folder, such as
`packs/maritime`.

## Contributing

See `CONTRIBUTING.md` in this folder and the repository's contribution policy.

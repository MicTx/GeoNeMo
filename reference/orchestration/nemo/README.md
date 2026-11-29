<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# NeMo agents

The producer workspace for native NeMo agent releases, part of the reference orchestration.
It holds the `geonemo-agent` command, the `geonemo-tools` stdio MCP bridge that agents use
to reach the GeoNeMo server, and the runtime image definition. It releases the agent
definitions in `../templates/agents/` (domain-neutral roles) and `../maritime/agents/` (the
maritime use case). It runs no persistent control plane and no user interface: the agent
service owns the catalog, releases, deployments, conversations and runs, and the console is
the interface.

The checked-in agents are working examples, not a closed registry. Any folder with a valid
`agent.yaml` works with the CLI and CI.

| Agent | Purpose |
|---|---|
| `eo-vessel-observer`, `sar-vessel-observer` | Find and publish vessel observations from optical or SAR imagery |
| `regional-eo-observer` | Discovers imagery over an assigned polygon and assesses candidate presence over time |
| `vessel-fusion-analyst` | Fuses durable EO and SAR observations from the GKB |
| `vessel-collection-observer` | Processes collection imagery through managed vessel reporting |
| `retrieval-assistant` | Resolves sources, requests embeddings and searches scoped corpora |
| `report-generator` | Renders and publishes reports from GKB evidence |

## Documentation

The published pages cover the work:

| Task | Page |
|---|---|
| Define, test, release and invoke an agent | `docs/extend/write-an-agent.md` |
| Run an agent locally | `docs/direct-local-invocation.md` |
| What each component owns | `docs/component-guide.md` |
| The scope an agent runs with | `docs/shared-agent-scope-contract.md` |
| The shared runtime image | `docs/agent-image-storage.md` |

## Design rules

- An agent's `agent.yaml` (`config_format: nemo-agents-spec-v1`) is its only behavioral
  definition. It assigns skills individually through `skills.paths` and tools through
  `mcp.servers.geonemo.allowed_tools`.
- The source tree has no project, collection, server, model-provider, telemetry or credential
  binding. The agent service injects them at deployment.
- Skills are packaged from the commit in `skills.commit`, never from a branch.
- Keep roles single-role: no subagents, no `task` tool, no shell, no unrestricted filesystem.

## Commands

Install this folder's package to get `geonemo-agent`: `new`, `validate`, `inspect`,
`export`, `package`, `publish`, `release` and `invoke`. In this checkout,
`./scripts/geonemo-dev` wraps them with repository defaults (`agent-new`, `agent-validate`,
`agent-package`, `agent-release`, `agent-publish`, `materialize`, `invoke-local`,
`invoke-remote`). Packaging requires Docker, the locked toolchain image and a registry you
can push to; the toolchain image requires access to the GeoNeMo image registry.

```bash
cp .env.development.example .env.development
chmod 600 .env.development
./scripts/geonemo-dev agent-validate ../templates/agents/report-generator-spec
```

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) and the repository's contribution policy.

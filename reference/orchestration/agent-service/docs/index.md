<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Agent service

The agent service (`geonemo.reference.orchestration.agent_service`) is the reference
agent orchestration. It stores agent definitions, releases, deployments, instances,
conversations, runs, tasks and event wakes, and runs agents on NeMo Platform. It is its own
API role (`agent-service`) and the toolkit reaches it only through the orchestration port.
See {doc}`/architecture/orchestration` for the flow, and {doc}`/extend/write-an-agent` to
build an agent.

| Item | Where |
|---|---|
| Routes | {doc}`/_generated/reference/rest/agents`, `agent-definitions`, `agent-instances`, `agent-execution` and `agent-traces` |
| MCP tools | The `agent_task_*` family, in {doc}`/_generated/reference/mcp-tools` |
| Settings and commands | {doc}`/_generated/reference/settings`, {doc}`/_generated/reference/server-cli` |
| Tool requirements | Each use case root's `tool-requirements.yaml`, listed in `agents.use_case_roots` |

```{toctree}
:maxdepth: 1

event-wakes
```

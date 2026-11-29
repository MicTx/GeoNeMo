<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# NeMo agents

`reference/orchestration/nemo/` is the producer workspace for native NeMo agent releases.
It holds the `geonemo-agent` command, the stdio MCP bridge (its command is `geonemo-tools`) agents use to
reach the toolkit, and the runtime image definition. It runs no persistent control plane
and has no user interface: the agent service owns catalogs, releases, deployments,
conversations and runs, and the console is the interface. {doc}`/extend/write-an-agent`
covers defining, releasing and invoking an agent.

| Page | Covers |
|---|---|
| {doc}`component-guide` | What each NVIDIA and GeoNeMo component owns |
| {doc}`direct-local-invocation` | Running an agent from the command line without publishing |
| {doc}`shared-agent-scope-contract` | The scope an agent is deployed with |
| {doc}`agent-image-storage` | How the shared runtime image is built and kept small |

```{toctree}
:maxdepth: 1

component-guide
direct-local-invocation
shared-agent-scope-contract
agent-image-storage
```

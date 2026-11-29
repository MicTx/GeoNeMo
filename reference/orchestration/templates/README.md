<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Agent templates

Domain-neutral parts of the reference orchestration:

| Path | Contents |
| --- | --- |
| `agents/` | Native agent definitions for general roles (`*-spec/agent.yaml`) and their lifecycle catalog (`catalog.yaml`) |
| `examples/` | Optional example agents outside the release catalog |
| `skills/` | Skills that work only with tasks from the agent service |

The NeMo runtime in [`../nemo/`](../nemo/README.md) validates, packages and releases the
definitions in `agents/`, together with the maritime use case's agents in
[`../maritime/agents/`](../maritime/README.md). Install the skills here from this folder's
path; `npx skills add <repository>` installs only the toolkit's skills.

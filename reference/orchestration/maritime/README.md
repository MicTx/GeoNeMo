<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Maritime use case agents

The maritime use case's part of the reference orchestration: the vessel
observer, fusion and regional agents in `agents/` (`*-spec/agent.yaml`), with their
lifecycle catalog (`agents/catalog.yaml`).

The NeMo runtime in [`../nemo/`](../nemo/README.md) validates, packages and releases them
together with the domain-neutral templates in [`../templates/agents/`](../templates/README.md).
The skills these agents use are the maritime pack's (`packs/maritime/skills/`). Removing this
folder leaves the templates releasable.

`tool-requirements.yaml` lists the use case's tools and what an agent definition needs
before the agent service admits them: the skill each tool requires, `gkb_publish` for
`ship_finding_publish`, a detector skill for `vessel_detection_render_report`, and the tools
that need a collection. It also lists the tool that needs a model with image input
(`ship_analyze`), the retired tools that launch refuses, and the toolkit routes each tool
calls. Its schema is
[`contracts/schemas/tool-requirements/tool-requirements-v1.schema.json`](../../../contracts/schemas/tool-requirements/tool-requirements-v1.schema.json),
which `ci/check_tool_requirements.py` checks in CI.

The agent service names none of these tools. It loads this file from each use-case root in
its configuration (`agents.use_case_roots`; the server image copies the file to
`/app/orchestration/maritime/`). To leave this use case out, remove its root from
`agents.use_case_roots`: the deployment then admits every other role and refuses these tools
as unsupported. A configured root without the file is an error: agent hosting does not
start. The maritime pack names the tools for its own routes and reports the state of its
runs (`packs/maritime/vessel_detection/workload.py`).

`tests/` checks the file against the roles in `agents/`, and checks the admissions,
refusals, workload grants and operation states it declares. It also checks that the agent service names no maritime tool, and that the
NeMo runtime's own copy of these rules agrees with the file.

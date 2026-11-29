<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Roadmap

:::{figure} /diagrams/overview-target.svg
:alt: GeoNeMo Toolkit target architecture
:width: 100%
:::

The target architecture is the as-built architecture ({doc}`/architecture/index`) plus the
items below. The diagram shades each toolkit capability by what exists in code: built,
partial or missing (none is missing today). The table also covers the parts around the
capabilities. Dates are not committed.

| Area | Status | Next |
|---|---|---|
| Knowledge (catalog, layers, media, embeddings, retrieval, GKB) | Built | |
| Core (REST, MCP, access, idempotency, spans, registry, admin CLI) | Built | |
| Skills catalog and MCP delivery | Built | |
| Packs: Sentinel, Maritime, Clay, Nemotron | Built | |
| Async tool runs | Partial | Vessel detection is the only tool family |
| Tool worker contract | Partial | Only vessel detector images implement it |
| Agent templates | Partial | Single-agent specs; maritime agents, sweeps and missions |
| Agent workflows | Planned | Reusable, guided workflows that coordinate several agents or steps for one task, separate from agent templates, which each define one agent |
| Custom application | Planned | A sample client in CI |
| Custom orchestration | Planned | The agent service API as its own contract |
| Agent runtime | Planned | Collection and regional schedulers; Fabric, DeepAgents and Relay runtimes |
| Console | Planned | View plugins, such as maritime vessel reports |

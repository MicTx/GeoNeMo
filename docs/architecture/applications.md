<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Applications

:::{figure} /diagrams/applications.svg
:alt: Applications
:width: 100%
:::

The reference console and monitoring, in `reference/application/`. They are yours to
customize: change them, or replace them with any application that uses the same APIs. They
reach the toolkit only through those APIs ({doc}`/extend/index`).

| Component | Code | What it does |
|---|---|---|
| Agent Console | `reference/application/console/` | A Next.js operator UI: launch and observe agents, browse the catalog, knowledge and reports, manage embeddings and GPUs. A pure API client: it reaches the toolkit and the agent service only through their APIs, with types generated from the OpenAPI files. Runs as `console` |
| Monitoring | `reference/application/monitoring/` | Telemetry, traces, fleet monitoring and run reporting. It reads the toolkit's OpenTelemetry spans and open APIs, and runs as its own API role (`monitoring-api`, `telemetry-retention`, `agent-monitor`). Routes: `/v1/telemetry`, `/v1/agent-monitoring`, `/v1/agent-traces`. State: `telemetry` schema and the Phoenix trace store |
| Trace and GPU views | | Phoenix shows traces (`phoenix`). An optional exporter reports GPU metrics (`dcgm-exporter`) |

Monitoring routes: {doc}`/_generated/reference/rest/index`.

The Agent Console's overview on the local stack:

:::{figure} /_static/screenshots/console-overview.png
:alt: The Agent Console overview, with the server version and the available capabilities
:width: 100%
:::

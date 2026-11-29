<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Component guide

Similarly named NVIDIA components sit at different layers. The first table is NVIDIA's; the
second is GeoNeMo's.

| Component | Responsibility | Does not own |
|---|---|---|
| NeMo Platform | The distribution and CLI that supply agent packaging and the private runtime | GeoNeMo's API, catalog, UI or durable state |
| NeMo Agents | The Platform schema, packager, Fabric translation and agent runtime | Procedures, GeoNeMo tools or conversations |
| NeMo Fabric | Normalizes an `agent.yaml` and adapts it to a harness | Hosting, GeoNeMo scope or model serving |
| DeepAgents | Runs the reasoning loop and loads assigned skills progressively | Deployments, images, telemetry storage or GeoNeMo data |
| NeMo Inference Gateway | The private model-routing surface deployed agents use | Model weights or GeoNeMo authentication |
| NeMo Relay | Collects typed agent, model and tool telemetry as OpenInference OTLP | Trace storage or the console |
| Phoenix | Stores and shows the traces Relay emits | Logs, deployments or conversations |

| GeoNeMo component | Responsibility |
|---|---|
| `geonemo-agents` (this folder) | Native agent definitions, the constrained MCP bridge, the deterministic release archive and the `geonemo-agent` producer command |
| Skills | Procedures, references and deterministic scripts. They give no credentials or scope |
| `geonemo-tools` (command) | The stdio MCP bridge this folder packages. It validates the deployment's immutable scope and delegates to the GeoNeMo server |
| GeoNeMo server and agent service | The public API, release and deployment hosting, conversations and runs, and all durable state |

```text
Console / geonemo-agent invoke
        |
        v
agent service API --> releases, deployments, conversations, runs
        |
        v
private NeMo runtime --> packaged DeepAgents image
        |                      |
        |                      +--> Inference Gateway --> model
        |                      +--> geonemo-tools --> GeoNeMo API
        +--> NeMo Relay --> Phoenix
```

There is one public control plane. NeMo components stay replaceable behind it.

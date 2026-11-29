<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Maritime pack

The maritime pack (`geonemo-pack-maritime`, imported as `geonemo.packs.maritime`) adds
asynchronous vessel detection on Sentinel-1 and Sentinel-2 products, and Ship knowledge in
the GKB. It requires the Sentinel pack.

| Registered through | What it adds |
|---|---|
| Routers | `/v1/vessel-detection/...` runs, and Ship visualizations of saved findings |
| An MCP tool family | `vessel_detection_*` tools |
| GKB extensions | Ship detection and observation v4 schemas, with a validator |
| Skills | `geonemo-sentinel-1-vessel-detection`, `geonemo-sentinel-2-vessel-detection`, `geonemo-ship-knowledge` |
| Settings, CLI, probes | Vessel-detection settings, controller and admin commands, readiness probes |
| Workload and publication checks | How an agent credential calls the routes, and how durable agent publications are checked |

The pack is the largest worked example for {doc}`/extend/write-a-pack`,
{doc}`/extend/mcp-tool-family` and {doc}`/extend/gkb-extension`. To use it, see {doc}`/use/vessel-detection`. For the routes see
{doc}`/_generated/reference/rest/vessel-detection`, and for the tools
{doc}`/_generated/reference/mcp-tools`.

```{toctree}
:maxdepth: 1

testing-sentinel-2-with-codex
```

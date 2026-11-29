<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Install

Install the Toolkit from a source checkout. There are no public packages or container
images yet; the source is shared on request, and `<repository-url>` below stands for the
address you are given.

## Prerequisites

| Tool | Version |
|---|---|
| Python | 3.12 (the server requires `>=3.12,<3.14`) |
| `uv` | 0.12.5 or later |
| Docker with Compose | v2, for the local stack |
| Node | 22, only to build the console |

## Steps

1. Clone GeoNeMo and enter the repository.

```bash
git clone https://github.com/NVIDIA/geonemo.git geonemo
cd geonemo
```

2. Create the workspace environment.

```bash
uv sync --locked --all-packages --extra dev --python 3.12
```

The environment is `.venv` at the repository root. Run tools with `.venv/bin/python`, or prefix commands with `uv run`.

## What it installs

| Package | Folder | Holds |
|---|---|---|
| `geonemo-server` | repository root | The server: `core/`, `knowledge/`, `tools/` |
| `geonemo-client` | `contracts/client` | The typed client, offline fakes and the `geonemo` CLI |
| `geonemo-mcp` | `core/mcp` | The MCP server and stdio bridge |
| `geonemo-pack-maritime` | `packs/maritime` | Vessel-detection tools |
| `geonemo-pack-sentinel` | `packs/sentinel` | Sentinel sensors |
| `geonemo-pack-clay` | `packs/clay` | Clay embeddings |
| `geonemo-pack-nemotron` | `packs/nemotron` | Nemotron embeddings |
| `geonemo-monitoring` | `reference/application/monitoring` | Monitoring |
| `geonemo-agent-service` | `reference/orchestration/agent-service` | The agent service |

## Install only the client

The client has no server dependencies and needs Python 3.11 or later.

```bash
pip install ./contracts/client
```

`uv pip install ./contracts/client` works the same way.

The native agent workspace, `reference/orchestration/nemo`, has its own environment and is not part of this one.

## Result

`.venv/bin/python -c "import geonemo.client"` runs without error. Continue with {doc}`similar-chips`.

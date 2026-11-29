<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Get started

Install the Toolkit from a source checkout, then find ships in five days of satellite
imagery of a port, on your own GPU. The tutorial, {doc}`similar-chips`, is the main step: the
other pages prepare for it or build on it.

## What you need

| Need | For |
|---|---|
| Python 3.12 and `uv` | Every Python step |
| Docker with Compose v2 | The local stack |
| An NVIDIA GPU with a CUDA 13 driver and the NVIDIA Container Toolkit | Embedding the scenes |
| Read access to the cuGeo repository | Building the pipeline image |
| Node 22 | Only to build the console yourself |

This path works from a source checkout with that access. Reference agent runs need private
access to the GeoNeMo image registry and NeMo Platform; without it, connect your own agent
harness through MCP. {doc}`requirements` lists what needs a GPU and what needs private access.

## The path

1. {doc}`requirements`: check what your machine and access cover.
2. {doc}`install`: what the workspace installs, and how to install only the client.
3. {doc}`similar-chips`: set up the repository, embed five days of Sentinel-2 scenes of a port on your GPU, serve them from the local stack, and ask through MCP which chips look like one that shows a ship. The page holds every setup command, so you can start here.
4. {doc}`first-call`: call the local stack with the client, `curl` and MCP, or a fake client offline.
5. {doc}`tutorial`: ask the local stack a catalog question through MCP over HTTP.

## Then pick a page by goal

| Goal | Page |
|---|---|
| Understand how the parts fit together | {doc}`/architecture/index` |
| Connect an agent, editor or application | {doc}`/use/index` |
| Look up a route, tool, setting or CLI command | {doc}`/reference/index` |
| Run the server for others | {doc}`/deploy/index` |
| Add a pack, MCP tool family, skill or agent | {doc}`/extend/index` |
| Change the Toolkit | {doc}`/contribute/index` |
| Look up a term | {doc}`/glossary` |

```{toctree}
:hidden:
:maxdepth: 1

requirements
install
similar-chips
first-call
tutorial
```

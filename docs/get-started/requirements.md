<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Requirements

What each way of using the Toolkit needs. No minimum hardware has been tested yet; the
figures below are what the code and the Compose files require.

## The start path

{doc}`similar-chips` embeds satellite scenes on a GPU, so the start path needs all of:

| Need | For |
|---|---|
| An NVIDIA GPU with a CUDA 13 driver | Decoding the scenes with cuGeo and encoding them with Clay |
| The NVIDIA Container Toolkit, and Docker with Compose v2 and BuildKit | The pipeline image and the local stack |
| Read access to the cuGeo repository | Building the pipeline image |
| The server workspace and about 18 GB of disk for the stack's images | The local stack |

The sections below list what each other way of using the Toolkit needs.

## Software

| Use | Needs |
|---|---|
| Typed client only | Python 3.11 or later |
| MCP stdio bridge (`geonemo-mcp`) | Python 3.12 or later |
| Server workspace | Python 3.12 (`>=3.12,<3.14`), `uv` 0.12.5 or later |
| Local stack | The server workspace, Docker with Compose v2, Python 3 on the host, and about 18 GB of disk for its images |
| Console build | Node 22 |

## GPUs

| Runs without a GPU | Needs an NVIDIA GPU |
|---|---|
| The REST API, MCP server and console | Vessel detection workers, started as NeMo Platform jobs |
| Catalog, layers, media, GKB and skills | The Sentinel L1B ortho service (`dev.sh up --l1b-ortho-gpu N`) |
| Retrieval with the CPU index in the local stack (fewer than 1024 vectors) | The Clay encoder, served by Triton on a reserved GPU |
| PostgreSQL and Phoenix | Milvus AiSAQ index builds |
| The typed client and its fakes | Agents on NeMo Platform, one device each |

GPU containers need the NVIDIA driver and the NVIDIA Container Toolkit on the host.

## Access

| Works with a source checkout alone | Needs private access |
|---|---|
| The server, client, MCP server and skills | Agent images and runs: the GeoNeMo image registry and NeMo Platform |
| The local stack with seed data and retrieval | The L1B ortho image: the GeoNeMo image registry |
| Your own agent harness through MCP | |

Without private access, connect your own harness through MCP ({doc}`/use/mcp`) instead of
running the reference agents. The local stack also downloads from PyPI, npm, Docker Hub,
GitHub's container registry and NVIDIA NGC ({doc}`/deploy/local-stack`).

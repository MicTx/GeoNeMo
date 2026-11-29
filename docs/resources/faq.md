<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# FAQ

## Does it need a GPU?

Only the GPU tool runs and some model-backed features do: vessel detection, the L1B ortho
service and Clay embeddings. The catalog, GKB, skills, REST API and MCP server run without
one, as does the CPU retrieval index. See {doc}`/architecture/tools` and {doc}`/deploy/models`.

## Can I use my own agent harness?

Yes. Any harness that supports MCP can connect over HTTP or stdio. See {doc}`/use/mcp`.

## Do I need NeMo Platform?

Only for the reference agent service and for GPU tool jobs, which run on it. The catalog, MCP
server and client do not call it directly. See {doc}`/architecture/orchestration`.

## Can I load my own data?

Yes. Ingest records with `POST /v1/catalog/ingest` or `client.catalog.ingest`, up to 500
records per request. See {doc}`/use/load-data`.

## Does it support STAC?

The Toolkit's catalog is not a STAC API. The Sentinel pack searches the public Copernicus
Data Space STAC API to discover Sentinel scenes. See {doc}`/architecture/packs`.

## What is the difference between the REST API and MCP?

The REST API is the versioned contract for applications. The MCP server exposes tools and
skills for agent harnesses, and the stdio bridge limits them to a scope file. See {doc}`/use/rest` and {doc}`/use/mcp`.

## Is it multi-tenant?

No. Version 1 assumes a trusted network and has no tenant isolation. See {doc}`security`.

## What are packs and reference parts?

Packs add sensors, models and tool families, and are optional. Reference parts are the
Console, Monitoring and the agent service, as a working baseline to customize or replace. See {doc}`/architecture/parts`.

## How do I test without a server?

Use `FakeGeoNeMoClient`, which mirrors the catalog, GKB, media and status areas in memory.
See {doc}`/use/python-client`.

## Where is the source?

In a source checkout shared on request. There are no public packages or container images
yet. See {doc}`/get-started/install`.

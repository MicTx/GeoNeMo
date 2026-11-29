<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Release notes

## Current release

| Package | Version |
|---|---|
| GeoNeMo server (`geonemo-server`) | 0.2.0 |
| Typed client (`geonemo-client`) | 0.3.0 |

The server and the client packages are versioned separately. The server's MCP package
(`geonemo-mcp`) requires `geonemo-client>=0.3.0,<0.4`.

### What it contains

| Area | Included |
|---|---|
| Knowledge | Catalog and spatial search, collection layers and an ontology, media with georeferencing, the Geospatial Knowledge Base (GKB), embeddings and retrieval |
| Tools | Asynchronous GPU tool runs with durable jobs, GPU time sharing, and GPU status and control. Vessel detection is the tool family |
| Skills | The reviewed skills catalog, served to MCP harnesses as `skill://` resources |
| Interfaces | The versioned REST API (`/v1`), the MCP server, and the typed Python client with offline fakes and the `geonemo` command |
| Packs | Sentinel, Maritime, Clay and Nemotron |
| Reference parts | The Agent Console, Monitoring and an agent service on NeMo Platform |

See {doc}`/architecture/capabilities` for each capability and {doc}`/roadmap` for what is not built yet.

## Known issues and limits

| Item | Detail | More |
|---|---|---|
| Trusted network only | Version 1 assumes a trusted network and has no tenant isolation | {doc}`security` |
| Project is metadata | `project_id` is not an authorization or tenant boundary | {doc}`/glossary` |
| Agents need private access | Building agents needs the GeoNeMo image registry; running them needs NeMo Platform | {doc}`/extend/write-an-agent`, {doc}`/deploy/local-stack` |
| One tool family | Vessel detection is the only tool family, and only its worker images implement the tool worker contract | {doc}`/roadmap` |
| No public artifacts | There are no public packages or container images; install from a source checkout | {doc}`/get-started/install` |

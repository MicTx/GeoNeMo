<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Capabilities

:::{figure} /diagrams/capabilities.svg
:alt: Toolkit capabilities
:width: 100%
:::

A toolkit-only deployment offers three capabilities to any harness or application, on top
of core. Each row names its REST routes, MCP tools and skills. Packs add sources, models,
tools and skills to a capability without changing it.

## Geospatial knowledge

| Capability | REST (tag page) | MCP tools |
|---|---|---|
| Catalog + spatial search | {doc}`catalog </_generated/reference/rest/catalog>` | `catalog_get_record`, `catalog_list_collections`, `catalog_scan`, `catalog_search` |
| Collection layers + ontology | {doc}`collection layers </_generated/reference/rest/collection-layers>` | `collection_layer_read`, `collection_layers_list`, `ontology_get`, `ontology_search` |
| Media + georeferencing | {doc}`media </_generated/reference/rest/media>` | none |
| Knowledge base (GKB) | {doc}`gkb </_generated/reference/rest/gkb>` | `gkb_get_artifact`, `gkb_publish` |
| Shared retrieval | {doc}`retrieval </_generated/reference/rest/retrieval>` | `retrieval_*` |
| Embeddings | {doc}`embeddings </_generated/reference/rest/embeddings>` | none |

## Geospatial tools

Async tool runs and GPU hosting: durable GPU jobs, GPU time sharing, and GPU status and
control at `/v1/status/gpus` ({doc}`status </_generated/reference/rest/status>`). Tool
families add their own routes and MCP tools; see {doc}`tools`.

## Geospatial skills

The skills catalog: `imagery-discovery`, `change-analysis`, `gkb-research`, `gkb-publish`,
`report-generation`, `api-credentials` and `mcp-credentials`. See {doc}`skills`.

## Core

| Capability | REST (tag page) |
|---|---|
| MCP tool server | `/v1/console/mcp` ({doc}`console </_generated/reference/rest/console>`) |
| Access + identity | {doc}`authorization </_generated/reference/rest/authorization>`, {doc}`discovery </_generated/reference/rest/discovery>` |
| Health + service status | {doc}`health </_generated/reference/rest/health>`, {doc}`status </_generated/reference/rest/status>` |
| Event feeds | {doc}`events </_generated/reference/rest/events>` |

The full tool list is in {doc}`/_generated/reference/mcp-tools`.

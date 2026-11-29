<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Knowledge

:::{figure} /diagrams/knowledge.svg
:alt: Knowledge components
:width: 100%
:::

`knowledge/` serves geospatial knowledge. Each box in the diagram is a subpackage or module,
with its REST routes, MCP tools and state.

| Component | Code | What it does | State |
|---|---|---|---|
| Catalog + spatial search | `knowledge/spatial_catalog/` | Collections and records with PostGIS footprints and H3 cells, collection metadata, directory ingest. Sensor-neutral: product manifests come from packs | `catalog` schema in PostgreSQL |
| Collection layers + ontology | `knowledge/collection_layers/` | Typed layers over collections, layer snapshots, bindings to retrieval corpora, derived outputs and the ontology | Layer tables in the catalog schema |
| Media + georeferencing | `knowledge/media_service.py` | Inspect, preview and download media records and product assets; georeference rasters | Media roots and product manifests on disk |
| Knowledge base (GKB) | `knowledge/gkb/` | Validated reports with evidence and lineage. See {doc}`gkb` | Canonical Markdown root; `geonemo_gkb` schema |
| Shared retrieval | `knowledge/embedding_retrieval/` | Corpora, embedding jobs and exact or filtered search. See {doc}`retrieval` | `geonemo_retrieval` schema, Milvus, vector archives |
| Embeddings | `knowledge/embedding_service.py` | Embedding setups and defaults over any hosted or remote encoder | Setups and defaults in the access records |

## Collection layers and ontology

A layer is a typed view of a collection. It declares a versioned schema, a source authority
and the capabilities it supports. Records keep the revision they were admitted under. Layer
adapters (bounded enumeration, exact reads, declared queries) are composed by the operator
and never uploaded or run as user code. A separately versioned ontology maps reviewed
concepts onto layer fields. Layers can be bound to retrieval corpora.

## Embeddings

Model profiles and gateways are configuration. A model pack adds an adapter; the embedding
service itself names no model. Embedding setups and defaults are in
`/v1/embedding-setups`, `/v1/embedding-models` and `/v1/embedding-default`.

## How packs extend knowledge

A pack never changes knowledge's code. It registers hooks on the part registry
({doc}`parts`): `add_input_type`, `add_embedding_adapter`, `add_retrieval_model`,
`add_product_resolver`, `add_media_headers` and `add_annotation_reader`.

Routes: {doc}`/_generated/reference/rest/index`. Tools: {doc}`/_generated/reference/mcp-tools`.

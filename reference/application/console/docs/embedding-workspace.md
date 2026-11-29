<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Embedding dataset workspace

Open **Embeddings** to compare the embedding datasets you can access, explore one and find
items similar to a chosen embedding. Each row is a logical corpus; one corpus can hold
several embedding spaces. Search by name, ID, model or tag, and narrow by membership, source
family, model or readiness. Sorting and pagination happen on the server, and inventory
totals cover your whole authorized directory, not just the visible page.

## Read the counts

| Count | Meaning |
|---|---|
| Sources | Documents, catalog records, Parquet fragments or a mix. Not vectors: one source can produce many embeddings |
| Retained / imported vectors | Stored originals, possibly including earlier source revisions. Separate from what is searchable |
| Searchable vectors | From the serving publication. An incomplete fixed import is not a searchable full release |
| Declared vectors | A fixed release's expected inventory, when known |
| Unknown | A complete counter is unavailable. It never means zero |

Totals count vectors across corpus and space memberships, so one source in several corpora
counts more than once. Job totals and controls cover your account only.

## Explore a dataset

1. Choose **Explore**, or open a dataset and select its Explore tab.
2. Choose an embedding space and select an item.
3. Choose **Find similar to this embedding**.

The inspector shows source and location metadata and provenance. **Load original vector**
reads the components and checksums only on request. The query embedding and the inspected
result are separate selections: inspecting a neighbor does not replace the query.

Previews load as cards scroll into view, through authenticated catalog and media reads, and
never run inference or load vector values. For L2A chips, a matching RGB asset and a
georeferenced chip center give an **RGB chip preview**, a catalog visualization and not the
encoder's input tensor. Otherwise the card shows a **Source scene** preview. A filename that
matches several catalog records is reported as ambiguous. Denied access, missing imagery and
failed loads are each shown distinctly.

Search covers the selected dataset and space. Advanced controls offer the query types the
space supports, typed metadata filters, a current-source requirement and snapshot
selection. Encoded queries need a compatible execution setup; retained and supplied
vectors do not. Squared L2 distance is lower for closer matches; cosine and inner-product
similarity are higher. None is a probability. Partial coverage, candidate truncation and
results from an earlier serving publication are labeled.

A fixed L2A release offers retained or supplied vectors and at most 240 results, with no
query encoding or metadata filters.

**New sample** takes a bounded, deterministic window of IDs from a seed. The seed, membership
revision and serving manifest identify it. It is biased: do not treat it as a uniform
sample or an evaluation.

Snapshots are serving certificates, not a promise of historical replay. Creating a complete
snapshot needs a complete, current serving frontier.

## Activity and configuration

Activity shows serving state, the last complete maintenance scan and your generation jobs,
with pause, resume and cancel. It refreshes every 15 seconds while visible. Configuration
edits a dataset's display name, description and tags, and exposes generation setups and
source maintenance where your permissions allow. Fixed-release import and build stay
host-local operator actions. **Create dataset** captures exact authorized sources or starts
a maintained corpus.

Dataset pages use `/embeddings/datasets/<corpus-id>`; tab, space, selected IDs, sample seed
and search settings are restored from the URL. Query content and credentials are never put
there.

## API behind it

| Route under `/v1/retrieval` | Returns |
|---|---|
| `GET /directory` | Authorized counts, spaces, capabilities and permitted actions, up to 1,000 corpora |
| `GET /corpora/{id}/summary` | One corpus's counts and publication state |
| `PUT /corpora/{id}/metadata` | Display-only metadata |
| `GET /corpora/{id}/sample` | A bounded deterministic ID-window sample |
| `GET /corpora/{id}/snapshots` | Snapshot discovery |

Artifact discovery takes a `space_id` filter applied before pagination. The client methods
are `directory`, `summary`, `update_metadata`, `artifacts(..., space_id=...)`, `sample` and
`snapshots`. See {doc}`/_generated/reference/rest/retrieval`.

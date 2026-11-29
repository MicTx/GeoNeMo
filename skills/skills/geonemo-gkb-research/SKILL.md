---
name: geonemo-gkb-research
description: Research prior GeoNeMo findings, observations, reports, evidence, history, lineage, supersession, competing claims, or exact GKB artifacts. Use for scoped spatial or temporal GKB discovery and authoritative exact reads. Do not use for publishing, transient memory, general web search, or direct storage access.
metadata:
  author: NVIDIA
---

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# GeoNeMo GKB research

Treat exact canonical artifacts as authority. Search results are discovery aids.

## Workflow

1. Establish project, question, spatial scope, temporal scope, and subjects.
2. Use the host's `gkb_search` capability for bounded discovery. Preserve query scope,
   completeness, lexical ranking basis, warnings, and stable artifact IDs. For semantic
   discovery, use advertised `retrieval_contracts`, `retrieval_list_corpora` and
   `retrieval_search` with the exact project-scoped corpus/profile/space IDs. Never
   invent a corpus or silently substitute lexical ranking for an unavailable model.
3. Use `gkb_read` for every artifact relied upon. Never cite a rank or snippet as the finding.
4. Follow `derived_from`, evidence, relations, and `supersedes`; look for newer, corrected, and
   competing artifacts rather than automatically reconciling them.
5. Preserve kind, confidence, valid time, geometry, measures and units, limitations, review state,
   warnings, and opaque extension namespaces.
6. Cite stable artifact IDs and state whether discovery was exhaustive or bounded.

Read [tool contracts](references/tool-contracts.md) before using GKB capabilities. Preserve
unknown extension namespaces as opaque values. If a question requires new vessel detection rather
than artifact research, route it to the sensor-specific Sentinel-1 or Sentinel-2 vessel-detection
skill. If it requires Ship-specific extension validation, deterministic observation construction,
campaign reporting, or Ship publication planning, route it to `geonemo-ship-knowledge`. Keep
generic, non-Ship artifact research in this skill.

Read the [worked example](references/examples.md) to see bounded discovery, exact reads,
supersession, completeness, and opaque-extension preservation together.

## Safety boundary

GKB service location, authentication, retries, and response limits belong to the host. This skill
has no script and reads no credentials. If exact read is unavailable, stop instead of substituting
search snippets, a database, object storage, or a filesystem corpus.

For generic collection discovery and reviewed concept queries when advertised, read
[collection layers](references/collection-layers.md).

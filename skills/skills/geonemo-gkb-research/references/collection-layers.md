<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Reviewed collection layers

When the host advertises `collection_layers_list`, inspect each layer's schema and
supported operations before reading it with `collection_layer_read`. Collection IDs
are the existing GeoNeMo collection IDs. Arbitrary data kinds do not imply image
rendering, geospatial semantics, or embeddings. Preserve unknown metadata.

Use `ontology_get` for an exact reviewed version and `ontology_search` for bounded
typed queries over its concepts and property mappings. Preserve units, CRS, time
basis, source revisions, supporting relationship evidence, coverage and warnings.
A synonym can be ambiguous. Ask for the reviewed concept rather than inventing a
mapping, converting units implicitly, or executing SQL from glossary metadata.

A fresh query excludes stale derived sources. Historical replay is source-only:
source snapshots can replay retained history, while vector snapshots certify only the
current serving state and are paired explicitly with a source snapshot. Revocation
still denies replay. Vector rankings and lexical
term counts are retrieval evidence, never confidence in a scientific claim. Layers
without embeddings remain readable through their declared exact operations.

NVIDIA Auto Ontology imports are proposals until a GeoNeMo reviewer publishes their
explicit source mappings. Upstream certification does not grant source access.
These tools cannot administer sources, publish ontology mappings, or reconcile state.

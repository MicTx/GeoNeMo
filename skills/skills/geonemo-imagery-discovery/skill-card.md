<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# GeoNeMo Imagery Discovery skill card

- **Owner:** GeoNeMo maintainers
- **Version / license:** 2.3.0 / MIT
- **Purpose:** Discover authoritative imagery and analyze exact region/footprint, bounded bbox,
  or valid-mask overlap.
- **Dependencies:** Host catalog/media capabilities; Python 3.12. Raster verification additionally
  uses locked NumPy and Rasterio dependencies.
  Region selection uses locked Shapely and preserves polygon holes and MultiPolygon components.
- **Network / credentials:** Host-owned only. Bundled scripts are offline and read no credentials.
- **Outputs:** Catalog references, deterministic rankings, GeoJSON, presentation-safe named
  coordinates, overlap metrics, provenance, warnings, and explicit exactness.
- **Risks:** Incomplete candidates, bbox overstatement, coordinate-axis inversion, coarsened grids,
  and confusing geographic overlap with registration or content similarity.
- **Mitigations:** Authority-preserving references, named longitude/latitude output with
  deterministic display text, bounded deterministic algorithms, genuine dataset-mask reprojection,
  and explicit evidence semantics.
- **Trust tier:** Testing and static scanning; no NVIDIA verification, benchmark, or
  signature is claimed.

Human review is required before operational use.

Exact filename discovery uses host catalog metadata and exact reads. Semantic neighbors never
prove absence or authorize scene substitution; multiple exact IDs require disambiguation.

When `catalog_search.region` is advertised, a user polygon selects positive-area intersections
of the actual authoritative footprints. A missing/invalid footprint is unverified rather than
outside. Empty selected pages can still have more candidates; opaque cursors are copied unchanged,
including `"NA"`. This procedure supplies spatial evidence only; it adds no scheduler or state store.

Managed stages additionally require the host's scoped `collection_work_get`, matching sensor
start bridge, and authorized `ship_finding_publish`. Outputs are compact durable stage receipts;
The GeoNeMo server owns the inventory, waiting, retry state, publication freezing, and retained visual
reports. No skill-side scheduler, service client, credential, or persistent state is added.
Publication requires explicit launch intent and `gkb.write`; successful zero detections remain
valid findings. Source/version mismatches fail safely, and incomplete visuals remain incomplete.

Managed operations additionally copy an opaque assignment token from the host-created task
descriptor. It is scoped to the private stage lease, omitted from public inventory, and never
invented, logged in a report, or reused for another assignment.

---
name: geonemo-imagery-discovery
description: Discover authoritative GeoNeMo imagery and deterministically analyze catalog-footprint or valid-raster overlap. Use when asked what imagery exists for a place or time, which acquisitions should be shortlisted, where coverage is deepest, which EO/SAR sets align, or whether staged rasters have genuine valid-pixel overlap. Also use for assigned bounded durable discovery tasks. Do not use for semantic image interpretation, change detection, arbitrary local files, or general web image search.
metadata:
  author: NVIDIA
---

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# GeoNeMo imagery discovery

Use the host's catalog capabilities as the authority for collection metadata and source records.
Treat a source raster as `{collection, record_id, asset_id}` under GeoNeMo media contract `2.x`;
never infer an asset, layer, media type, or georeferencing method from a filename.

Read the [worked examples](references/examples.md) for catalog ranking and valid-mask overlap from
bounded GeoTIFF and JPEG 2000 media.

## Durable tasks

When the task envelope uses `geonemo-agent-execution/v1`, read the assigned
`geonemo-agent-execution` skill first. Use authoritative task context, atomically save discovery
with admitted tasks, wait on owned operation IDs, and commit an explicit execution outcome.
The former managed collection scheduler is retired; old `work_id`/workflow stages cannot resume.
Use exact domain tools within immutable scope and keep mission sequencing in task checkpoints.

## Workflow

1. Establish the requested collection and the narrowest spatial, textual, and exact metadata
   constraints available through the host's bounded catalog search. For a supplied filename,
   use `filters: {"filename": "<exact name>"}` without `text`, exhaust matching pages, then
   exact-read the returned identity and verify `metadata.filename`. A full `.SAFE` name in `text`
   also resolves literally; other text uses literal catalog text matching. For similarity,
   use the separately advertised shared retrieval tools with an explicit corpus/profile;
   neighbors cannot prove filename absence. Preserve multiple matches for clarification; never substitute a neighbor. Lookup
   errors mean existence is unverified. Zero exact matches apply only to the searched collection.
2. Search authoritatively and preserve effective filters, record references, completeness fields,
   warnings, and missing metadata returned by the service.
   For a user-defined polygon, pass `region` to the host's `catalog_search` when advertised.
   The host derives its envelope and applies the pinned `select_region_footprints.py` procedure
   to each authoritative page. This preserves holes and MultiPolygon components rather than
   reducing the target or source footprint to its bounding box. Missing or invalid footprints
   remain unverified, never excluded. Follow `has_more` and copy `next_cursor` unchanged:
   `"NA"` is a valid opaque cursor; only JSON null ends discovery. An empty selected page can
   still have more candidates. Preserve effective region/filters and resume pending detector
   and publication work before advancing. The GeoNeMo server owns durable progress and wakeups.
3. If the question asks for a collection's overall location or extent, use the host's
   `catalog_extent` capability (see [host capabilities](references/tool-contracts.md#host-capabilities)). Treat every WGS84 bbox as `[west, south, east, north]`, which is
   `[minimum longitude, minimum latitude, maximum longitude, maximum latitude]`. Report named
   longitude and latitude ranges. A union bbox is only an envelope and does **not** mean imagery
   continuously covers every point inside it. Do not invent a country, sea, city, or other place
   name unless an authoritative host capability supplies that interpretation.
4. If the question asks where bounding-box coverage is deepest, use the host's bounded
   `catalog_overlap` capability in `hotspots` mode. It runs
   `scripts/analyze_bbox_overlap.py hotspots` with the exact bounded candidate records. Report
   location from the result's named `location` fields, preferably its deterministic
   `display_location`; never assign latitude or longitude labels directly from positional GeoJSON
   coordinates. Use `location.center` only when describing the hotspot's center; do not call a
   coordinate range a center. Present latitude/N-S before longitude/E-W. If named fields are
   unavailable, preserve the bbox explicitly as `[west, south, east, north]` rather than
   translating it.
5. If it asks which records align, use `catalog_overlap` in `aligned-sets` mode. It runs
   `scripts/analyze_bbox_overlap.py aligned-sets`. Express required modalities, products, or
   sensors as set requirements rather than filters that remove members needed by the set. Apply
   the same reporting rule to each result's `common_location`.
6. If pixel-valid overlap matters, inspect each record's typed media assets and select the layer
   that serves the goal using role, band or polarization, resolution, valid coverage, and
   derivation metadata. Preserve the returned asset ID, media role/type, contract version, and
   georeferencing method.
7. For `embedded_gcps` or `safe_annotation_gcps`, ask the host for a bounded
   `georeferenced-window` GeoTIFF. For `affine_crs`, stage either a bounded window or the bounded
   native GeoTIFF/JP2. Run `scripts/verify_raster_overlap.py verify`. Never use catalog envelopes
   as pixel evidence or invent an affine transform from metadata.
8. Report effective filters, candidate completeness, selected asset provenance, threshold, geometry basis, common area,
   minimum per-image coverage, pairwise IoU, valid-pixel coverage when measured, warnings, and
   truncation.

Read [tool contracts](references/tool-contracts.md) before invoking host capabilities or scripts.
Read [geometry semantics](references/geometry-semantics.md) before interpreting superlatives,
H3 routing, bounding boxes, or raster masks.

## Safety boundary

Do not call services from a bundled script. Do not give a script a URL, credential, catalog query,
or path outside the host-created staging directory. If catalog or bounded media retrieval is
unavailable, state the missing capability instead of scanning a database or filesystem.

For generic collection discovery and reviewed concept queries when advertised, read
[collection layers](references/collection-layers.md).

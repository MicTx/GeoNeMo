---
name: geonemo-change-analysis
description: Quantify and interpret material change between two authoritative co-located optical EO acquisitions. Use for temporal raster comparison, observable coverage, changed regions, quality, and focused semantic interpretation of staged evidence. Do not use for unrelated image description, catalog discovery alone, unsupported SAR change detection, or claims of cause without evidence.
metadata:
  author: NVIDIA
---

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# GeoNeMo change analysis

Separate deterministic measurement from semantic interpretation.

Read the [worked example](references/examples.md) for a complete quantitative result and a
separate, host-provided semantic interpretation.

## Workflow

1. Use host catalog capabilities to select exactly two authoritative optical EO records that
   overlap spatially and represent the requested times. Inspect media contract `2.x` and select
   comparable exact assets by band composition, resolution, valid coverage, and derivation—not by
   a fixed product name. Preserve `{collection, record_id, asset_id}`, media type/role, and
   georeferencing method.
2. Ask the host to stage bounded, checksum-verified rasters. Use the service's bounded
   `georeferenced-window` GeoTIFF for GCP- or SAFE-georeferenced sources; affine sources may use a
   bounded native JP2/GeoTIFF or window. Run
   `scripts/analyze_change.py analyze` for alignment, observable coverage, normalized difference,
   material regions, quality, and evidence images.
3. Read successful status exactly: `detected`, `no_material_change`, and `indeterminate` are not
   interchangeable. Unsupported inputs fail with an error envelope. Do not turn missing,
   unsupported, or unobservable data into no change.
4. Use the host's `compare_images` capability only for a focused semantic question about bounded
   evidence. Treat its answer as interpretation, not quantitative proof or attribution.
5. Report source references, common coverage, grid resolution, threshold, changed area, regions,
   normalization, quality, provenance, warnings, and limitations.

Read [analysis guidance](references/change-analysis.md) before interpreting measurements and
[tool contracts](references/tool-contracts.md) before invoking the script or host vision capability.
The host must load the versioned [vision comparison provider protocol](references/vision-comparison-provider.md)
verbatim; do not recreate its prompt or response schema in runtime code.

## Safety boundary

The bundled script is offline. Give it only host-staged relative files and a host-created output
directory beneath the same staging root. Model selection, prompts, credentials, service access,
and retries belong to the host. Never accept a URL or arbitrary filesystem path as imagery.

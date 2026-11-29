<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Geometry semantics

- WGS84 and GeoJSON coordinates are longitude first. A bbox is always
  `[west, south, east, north]`, never `[minimum latitude, minimum longitude, ...]`.
- A collection union bbox answers only "what envelope contains the records?" It does not establish
  that imagery continuously covers the envelope, nor does it identify a named geographic region.
- Report named longitude and latitude ranges alongside any bbox. Do not translate coordinates to a
  place name unless an authoritative host capability provides that result.
- For hotspot and aligned-set prose, use `location.display_location` or
  `common_location.display_location`. These deterministic strings present latitude/N-S before
  longitude/E-W. Do not relabel positions from a GeoJSON coordinate array even when both values
  happen to fall inside valid latitude ranges. Use the named `center` only for a point described
  as the center; a south-to-north and west-to-east range is the hotspot extent.
- `exact_within_candidates` means every supplied candidate was evaluated; it is catalog-wide only
  when the host says candidate discovery was exhaustive.
- `best_evaluated` means a deterministic bound was reached. Preserve alternatives and ties.
- A catalog bbox is an axis-aligned envelope and can overstate a sensor footprint.
- Common coverage is intersection area divided by each member area, then minimized across members.
- Pairwise IoU is intersection divided by union and answers a different question.
- Raster verification uses dataset-valid masks reprojected to a bounded equal-area grid. A
  coarsened grid is still genuine mask analysis but must be reported as coarsened.
- H3 or another spatial index may route candidates but is not accepted overlap evidence.

Never infer positional accuracy or use a bounded result as an unqualified global superlative.

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Ship schemas

## Exact GeoNeMo server input

The builder consumes one unchanged `vessel-detection-run/v1` with `status=succeeded`,
`phase=complete`, and `result_available=true`, plus every unchanged
`vessel-detection-result/v1` page. Page metadata must agree exactly and the last page must have a
null cursor. The aggregated candidate count must equal `total`.

Supply pages in the exact order returned by the host. Every non-final page must retain its
non-null `next_cursor`, and the final page must retain `next_cursor: null`. Page digests bind the
supplied responses but cannot independently prove that the caller followed the cursor chain.

`vessel-detection-result/v1` supplies source inventory/tree hashes, WGS84 Point candidates,
uncalibrated score metadata, limitations, processing completion time, and model/runtime provenance.

## Known GKB namespaces

- `geonemo.ship-observation/v4` adds campaign, work, and region identity to the exact normalized
  result while preserving the source, candidates, limitations, provenance, page hashes, and
  aggregate digest.
- `geonemo.ship-detection/v4` preserves the normalized GeoNeMo server result without campaign context.
- `geonemo.ship-campaign/v1`, `geonemo.ship-report/v1`, and `geonemo.ship-lineage/v1` remain
  detector-independent.

The count semantic is `retained_candidates`. It is not a unique-vessel count and does not establish
complete observable coverage. Candidate confidence is uncalibrated in GeoNeMo server v1.

The observation builder accepts this optional exact catalog context:

```json
{"catalog_context":{"collection":"sentinel-2-l2a","record_id":"S2A-001","acquired_at":"2026-09-11T10:00:00Z","source_geometry":{"type":"Polygon","coordinates":[[[4.0,51.0],[5.0,51.0],[5.0,52.0],[4.0,51.0]]]}}}
```

`collection` and `record_id` must match the detector source. `acquired_at` and `source_geometry`
are optional, must come unchanged from an authoritative exact catalog read, and describe the
source product—not detector coverage. The draft's top-level `confidence: 1.0` expresses confidence
that the exact succeeded result retained the recorded count; it is not derived from, and must not
be interpreted as, a candidate probability.

Unknown extension namespaces remain unchanged opaque JSON. Known namespace objects fail closed on
unknown fields, inconsistent shared values, invalid hashes, invalid points, or unbounded content.

Report `series` rows are ordered by `completed_at` and label that field with
`ordering_time_basis: detector_processing_completion`. When an observation includes authoritative
`acquired_at`, the row preserves it separately as source observation time. Coverage qualification,
candidate totals, and provenance strata are separate fields because neither totals nor runtime
provenance describe spatial coverage. The report's `watermark` is explicitly paired with
`watermark_time_basis: detector_processing_completion`. Top-level report `confidence: 1.0` means
the output was deterministically derived from the supplied exact validated observations; it does
not express scientific confidence in detections or campaign completeness.

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Standard saved Ship findings and GeoNeMo server presentation

Ordinary single-scene Sentinel-2 reports stay local. Use this workflow only when the user
requests a durable finding or viewing of an existing saved GKB finding. Viewing and publishing
reuse completed detection and never start inference. The GeoNeMo server owns networking, staging, jobs,
cache, and serving; the renderer remains offline and one-shot.

## Construct and freeze

Run `scripts/build_ship_observation.py build-finding` with one JSON object:

```json
{"bundle":{"run":{},"result_pages":[]},"limitations":[],"idempotency_key":"ship-scene-v1","artifact_id":"gkb_scene_v1","created_at":"2026-10-01T20:00:00Z","project_id":"ships","catalog_context":{"collection":"sentinel","record_id":"exact-record","acquired_at":"2026-08-13T07:13:21.024Z","cloud_cover":12.5}}
```

The abbreviated bundle must be replaced with the exact succeeded run and every unchanged,
cursor-exhausted result page. Optional `catalog_context` must come from an exact catalog read
matching the detection source. It may supply `source_geometry` (Polygon or MultiPolygon) and
catalog cloud-cover percentage. Never infer acquisition time from a filename or use processing
completion as acquisition time. The footprint is source geometry, not analyzed coverage.

The standalone draft uses standard `kind: observation`, `document_type: finding`, `valid_time`,
`geometry`, `evidence`, and `measures`. Its only Ship extension is `geonemo.ship-detection/v4`;
the existing `build` campaign workflow still produces both existing v4 extensions. Candidate
count, unique IDs, source/model provenance, analysis digest, and original page digests are
preserved in full. Scores are uncalibrated; accuracy, calibrated probabilities, vessel lengths,
and observable coverage are unavailable. Zero candidates from success remains a valid finding.

Validate the draft with `validate_ship_artifact.py validate`. The host freezes canonical
`gkb_schema: "1.0"` Markdown using the portable GeoNeMo client, preserving the supplied artifact
ID, project, creation time, and idempotency key. Keep the canonical bytes unchanged across retries.
Do not store HTML, image bytes, workspace paths, or deployment addresses in the artifact.
The standard metadata bounds remain one million bytes and depth 12; validated Ship v4
extensions share a separate 65,536-value budget. Other metadata keeps its 4,096-value bound.
Oversized findings fail before commit, without truncation or automatic chunking.

## Explicit publication

The published GeoNeMo MCP tools are `gkb_get_artifact(artifact_id)` and
`gkb_publish(markdown, idempotency_key, publication_requested)`. The latter accepts frozen
canonical Markdown, requires `publication_requested: true` and host-granted `gkb.write` in the
MCP scope, and returns a receipt plus a relative GeoNeMo server viewer link. A draft is not persistence.
Legacy host adapters may accept a draft, but must freeze its identity, creation time, and canonical
bytes before calling the GeoNeMo API. The checked-in deployed-tool catalog is a historical
snapshot; do not assume these new tools exist until GeoNeMo server advertises them.

Corrections append new artifacts with `supersedes`; never rewrite an existing artifact or change
the retry key to hide a conflict. Report publication identity and content hash from the receipt.
Construction and viewing requests alone do not authorize publication.

## View a saved finding

Exact-read canonical Markdown by artifact ID, verify its content hash, and validate the recognized
Ship extension. The GeoNeMo server viewer immediately presents canonical text, quality measures, every
searchable candidate, and complete CSV/GeoJSON exports. It queues
`POST /v1/gkb/artifacts/{artifact_id}/ship-visualization`, polls `GET` for queued/running/ready/failed,
and embeds ready, checksum-verified resources in a sandboxed frame. Visualization remains
**incomplete** until verified imagery, overlays, row navigation, resources, and viewing links work.
An unavailable detector run does not prevent rendering; exact checksum-matching catalog imagery
is still required. A visualization failure leaves the canonical finding and exports available.

The host can pass the exact-read `{artifact_id, content_hash, metadata}` as `artifact` to the
matching sensor renderer, alongside `bands` and verified `media_receipts`; this input is mutually
exclusive with `result_pages`. Original pages are never fabricated. Read the sensor skill's
media contract before staging. Require one unique 10-metre measurement per B04/B03/B02;
HTTP role `manifest`, asset role `measurement`, and renderer role `source` are separate checks.
The manifest retains discovery, manifest-page, inspection, and download verification receipts.
For Sentinel-1, require one exact VV measurement and the manifest-associated annotation when
SAFE annotation GCPs supply georeferencing. Receipt rows must identify `asset_id`, `semantic_role`
(`measurement` or `annotation`), SHA-256 and byte size; the measurement must identify
`polarization: "VV"`, and downloads must have `http_role: "manifest"`. Require discovery contract
2.1 and a complete manifest matching the saved source. Preserve every receipt in the output
manifest. Affine and embedded-GCP products may omit annotation; external annotation products
must include its verified receipt. Inputs cannot contain both `artifact` and `result_pages`.
The full table and native-grid overlays include all applicable candidates; sheets show at most 200.

Local agent viewing still serves only the generated output directory on localhost. Saved GKB
presentation is a separate GeoNeMo server workflow. Managed workflows retain completed visual assets
outside canonical storage and expiring caches, bound to exact artifact content hash and renderer
revision. Initial rendering still needs checksum-matching source imagery; viewing a completed
retained report does not need the original SAFE product. See
[managed collection work](managed-collection-work.md) for launch authorization and stage receipts.

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# GeoNeMo Sentinel-2 vessel detection skill card

- **Owner:** GeoNeMo maintainers
- **Version / license:** 1.3.0 / MIT
- **Purpose:** Detect candidates in one authoritative Sentinel-2 record; default ship-finding
  reports to the local image-overlay workflow, including reuse of completed detections.
- **Dependencies:** GeoNeMo catalog and vessel tools; Python 3.12 with locked NumPy, Pillow, and
  Rasterio for deterministic visualization; authorized GeoNeMo media discovery, inspection,
  product manifests, and downloads for exact 10-metre RGB assets.
- **Saved findings:** Optional validated artifact input reuses this renderer for GeoNeMo server GKB
  presentation; host-owned jobs and serving remain outside this offline package.
- **Network / credentials:** Host-owned only; the bundled renderer is offline and reads no secrets.
- **Outputs:** A durable run reference, immutable georeferenced detections, and, for report requests,
  an agent-owned, hashed native-grid true-color report with deep zoom, center-safe hollow overlays, a
  complete searchable findings table, row navigation, provenance, limitations, and working link.
  Explicit alternative formats and detection-only requests are honored.
- **Risks:** Wrong-resolution or stale display assets, incomplete pagination, generic-report
  substitution, inaccessible links, accidental exposure while serving, false detections, missed
  vessels, and treating failed work as zero vessels.
- **Mitigations:** Sensor-specific submission, service-side asset hashing and nine-band preparation,
  typed terminal states, immutable results, checksum-verified local visualization bands, bounded
  deterministic local rendering, explicit incomplete-report status, and domain limitations.
  Host-owned viewing binds to localhost and serves only report outputs; no server is bundled.
- **Trust tier:** Evaluation; no operational accuracy certification is claimed.

Human review is required before operational use.

Exact filename discovery uses host catalog metadata and exact reads. Semantic neighbors never
prove absence or authorize scene substitution; multiple exact IDs require disambiguation.

Managed stages additionally require the host's scoped `collection_work_get`, matching sensor
start bridge, and authorized `ship_finding_publish`. Outputs are compact durable stage receipts;
The GeoNeMo server owns the inventory, waiting, retry state, publication freezing, and retained visual
reports. No skill-side scheduler, service client, credential, or persistent state is added.
Publication requires explicit launch intent and `gkb.write`; successful zero detections remain
valid findings. Source/version mismatches fail safely, and incomplete visuals remain incomplete.

Managed operations additionally copy an opaque assignment token from the host-created task
descriptor. It is scoped to the private stage lease, omitted from public inventory, and never
invented, logged in a report, or reused for another assignment.

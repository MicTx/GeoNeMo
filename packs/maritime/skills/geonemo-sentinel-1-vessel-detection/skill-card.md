<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# GeoNeMo Sentinel-1 vessel detection skill card

- **Owner:** GeoNeMo maintainers
- **Version / license:** 1.0.0 / MIT
- **Purpose:** Run vessel-candidate detection on one authoritative Sentinel-1 IW GRD collection record.
- **Dependencies:** GeoNeMo catalog and the sensor-specific vessel-detection service tools.
- **Network / credentials:** Host-owned only; the skill contains no client or credentials.
- **Outputs:** A durable run reference and immutable georeferenced detections with provenance and limitations.
- **Risks:** Incomplete SAFE products, preprocessing mismatch, false detections, missed vessels, stale source data, and treating failed work as zero vessels.
- **Mitigations:** Sensor-specific submission, service-side product closure and hashing, fixed preprocessing, typed terminal states, immutable results, and explicit limitations.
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

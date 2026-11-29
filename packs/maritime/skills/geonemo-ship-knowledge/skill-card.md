---
title: GeoNeMo Ship knowledge
---

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

- **Purpose:** Convert exact GeoNeMo server vessel results into validated GKB observations and reports.
  Ordinary single-scene Sentinel-2 ship-finding reports route to the sensor's visual workflow;
  this package owns durable observations, historical analysis, and campaign reports.
- **Inputs:** A succeeded run, every exact cursor-exhausted result page, or exact-read Ship artifacts.
- **Outputs:** No-write standalone finding and campaign observation drafts, validation results, deterministic reports, and commit plans.
- **Version:** 4.2.0. Standalone findings retain complete v4 candidates and quality measures;
  GeoNeMo server presentation uses the shared offline renderer with artifact input.
- **Side effects:** None; only a separately authorized host GKB capability may publish.
- **Key safeguards:** Exact pages, canonical hashes, derived series, exact lineage, stable idempotency,
  opaque unknown extensions, no claims of acquisition or coverage not returned by the GeoNeMo server, and
  no unnecessary knowledge construction for single-scene visual reporting.

Managed stages additionally require the host's scoped `collection_work_get`, matching sensor
start bridge, and authorized `ship_finding_publish`. Outputs are compact durable stage receipts;
The GeoNeMo server owns the inventory, waiting, retry state, publication freezing, and retained visual
reports. No skill-side scheduler, service client, credential, or persistent state is added.
Publication requires explicit launch intent and `gkb.write`; successful zero detections remain
valid findings. Source/version mismatches fail safely, and incomplete visuals remain incomplete.

Managed operations additionally copy an opaque assignment token from the host-created task
descriptor. It is scoped to the private stage lease, omitted from public inventory, and never
invented, logged in a report, or reused for another assignment.

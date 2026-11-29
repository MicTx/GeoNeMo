---
title: Sentinel-1 single-record vessel detection example
---

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Sentinel-1 single-record vessel detection

## What this demonstrates

Submit one authoritative Sentinel-1 record directly, wait for its durable run, and preserve
detection provenance and limitations without caller-managed raster staging.

## Example input

```json
{"collection":"sentinel-1-iw-grd","record_id":"S1A-20260911-001","idempotency_key":"harbor-s1-001"}
```

## Workflow

If the exact identity was not supplied, call `catalog_list_collections`, use a bounded
`catalog_search`, and confirm one selected hit with `catalog_get_record`. For this input, exact-read
the supplied collection and record directly. Then call `sentinel_1_vessel_detection_start`, poll
`vessel_detection_get_status`, and call
`vessel_detection_get_result` with `{"run_id":"run-s1-001","limit":200}` only after `succeeded`.
Repeat with each returned `next_cursor` until it is null. The service resolves and validates the
SAFE closure and preprocessing internally.

## Example output

```json
{"run_id":"run-s1-001","state":"succeeded","total":1,"next_cursor":null,"source":{"collection":"sentinel-1-iw-grd","record_id":"S1A-20260911-001"},"detections":[{"geometry":{"type":"Point","coordinates":[4.49,51.91]},"score":0.87}],"score_semantics":"uncalibrated_model_score","limitations":["precise-orbit preprocessing parity is not established"]}
```

## Human-readable result

The run found one model-retained vessel candidate. Its score is not a calibrated probability, and
the stated preprocessing limitation remains part of the result.

## Limitations

Detection does not establish vessel identity, ownership, activity, intent, or operational
significance. Failed, cancelled, or unusable inference is unknown—not zero vessels.

## Reproduce

Repeat the three service calls with the exact input and idempotency key. Do not download or convert
the SAFE product locally; repeat the exact catalog read and compare the returned run and source
hashes.

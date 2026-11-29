<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Detect vessels

Vessel detection is an optional pack (the maritime pack). It is available only on a server
that mounts it; check discovery for the `vessel_detection` capability first.

Start a detection run on one Sentinel-1 or Sentinel-2 catalog record, poll it, and read the
detections.

## Prerequisites

- A server with the maritime pack, and `geonemo-maritime-client` installed for Python. From a
  checkout: `pip install ./contracts/client ./packs/sentinel/client ./packs/maritime/client`.
- `tools:execute` to start and cancel runs, `services:read` to read them.
- An exact catalog collection and record ID ({doc}`catalog`).
- MCP tools: `sentinel_1_vessel_detection_start`, `sentinel_2_vessel_detection_start`,
  `vessel_detection_get_status`, `vessel_detection_get_result`,
  `vessel_detection_render_report`, `vessel_detection_cancel`.

## Steps

1. Start a run with an idempotency key. Pass only the unchanged collection and record ID:

   ```python
   from geonemo.client import CollectionRecordRef
   from geonemo.packs.maritime.client.vessel_detection import (
       VesselDetectionClient,
   )

   vessels = VesselDetectionClient(transport=client.transport)
   run = vessels.start_sentinel2(
       CollectionRecordRef(collection="imagery", record_id="scene-001"),
       idempotency_key="s2-scene-001",
   )
   ```

   REST: `POST /v1/vessel-detection/sentinel-2/runs` (or `sentinel-1`) with
   `{"source": {"collection": ..., "record_id": ...}}` and an `Idempotency-Key` header.
   The response is HTTP 202.

2. Poll until the status is terminal (`succeeded`, `failed` or `cancelled`):

   ```python
   run = vessels.get_status(run.id)
   print(run.status, run.phase)
   ```

   REST: `GET /v1/vessel-detection/runs/{run_id}`.

3. Read every result page after success:

   ```python
   result = vessels.get_result(run.id, limit=200)
   ```

   REST: `GET /v1/vessel-detection/runs/{run_id}/result?limit=200`, continuing with
   `cursor`. Keep the returned provenance, scores and limitations with the detections.

4. Optionally render a visual report (`render_report`, `POST .../visual-report`) or cancel
   (`cancel`, `POST .../cancel`).

## Result

Skill resources can still load when the API or GPU workers are unavailable, so seeing the
skills does not prove detection is enabled; check the tools and discovery. A failed or cancelled run is an unknown outcome, never zero detections.

| Failure | Meaning |
|---|---|
| `INCOMPLETE_PRODUCT` | An incomplete or not-ready product manifest: the record needs ingestion or repair |
| `SOURCE_CHANGED` | The source changed during the run |
| Sensor not enabled | Start refused the sensor; do not switch sensors |

See
{doc}`/_generated/reference/rest/vessel-detection` and the maritime skills in
{doc}`skills`.

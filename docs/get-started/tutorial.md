<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Tutorial: an agent question, end to end

Ask the local stack one geospatial question through MCP, the way an agent does, and record
the answer as a finding in the Geospatial Knowledge Base (GKB). The question:

```text
Which satellite scene near San Francisco has the least
cloud? Record the answer as a finding.
```

A script makes the same MCP calls an agent harness would make, so you can see each call and
its result. At the end you ask a harness the same question yourself.

## Prerequisites

- The local stack running with its seed data ({doc}`first-call`, {doc}`/deploy/local-stack`).
- The workspace `.venv` from {doc}`install`.

## Steps

1. Run the script from the repository root:

   ```bash
   .venv/bin/python docs/examples/mcp_tour.py
   ```

   It connects to `http://127.0.0.1:8201/mcp`. The local stack runs without sign-in, but
   its MCP endpoint still expects a bearer token, and accepts any value; the script sends
   `local`.

2. Read the calls it prints. The output is trimmed here.

   It lists the tools the connection allows, then the collections:

   ```text
   32 tools

   > catalog_list_collections {}
   {"items": [
     {"name": "imagery", "record_count": 0, ...},
     {"name": "preview-imagery", "record_count": 3, ...}]}
   ```

   It searches the seeded collection with a box around San Francisco Bay and an exact
   metadata filter:

   ```text
   > catalog_search {"collection": "preview-imagery",
     "bbox": [-122.6, 37.6, -122.0, 37.9],
     "filters": {"platform": "fixture-sat"}, "limit": 5}
   {"items": [
     {"id": "preview-coast-001",
      "metadata": {"cloud_cover": 2.5, ...}, ...},
     {"id": "preview-coast-002",
      "metadata": {"cloud_cover": 8.0, ...}, ...}],
    "next_cursor": null, "total": 2}
   ```

   The third seeded record lies outside the box. Picking the lowest `cloud_cover` is the
   agent's own step; the script does it in Python. It then reads that record:

   ```text
   > catalog_get_record {"collection": "preview-imagery",
     "record_id": "preview-coast-001"}
   {"id": "preview-coast-001",
    "source_uri": "catalog://preview-imagery/preview-coast-001",
    "geometry": {"type": "Point",
                 "coordinates": [-122.4, 37.8]},
    "acquired_at": "2026-08-01T12:00:00Z", ...}
   ```

   It publishes the answer as a GKB finding. The Markdown comes from
   `ArtifactDraft.render()` in the typed client ({doc}`/use/gkb`), with the record as
   evidence:

   ```text
   > gkb_publish {"markdown": "---\ngkb_schema: '1.0'...",
     "idempotency_key": "mcp-tour-v1-preview-coast-001",
     "publication_requested": true}
   {"receipt": {
      "artifact_id": "gkb_01JMCPT0RS0000000000000001",
      "durability": "committed",
      "duplicate": false, ...},
    "viewer_link": "/gkb/gkb_01JMCPT0RS0000000000000001"}
   ```

   Last, it reads the finding back with `gkb_get_artifact`.

3. Run the script again. Every call returns the same result, and `gkb_publish` returns the
   first receipt with `"duplicate": true`: the same key and the same Markdown never write
   twice.

4. Open the finding in the console at
   `http://127.0.0.1:3101/gkb/gkb_01JMCPT0RS0000000000000001`:

   :::{figure} /_static/screenshots/console-gkb-finding.png
   :alt: The finding in the Agent Console, with its evidence and limitations
   :width: 100%
   :::

5. Ask a harness the same question. Connect it with the lines under "Local stack" in
   {doc}`/use/mcp`, then paste the question at the top of this page. The harness chooses
   its own calls; expect the same tools.

## Result

You have the scene with the least cloud, `preview-coast-001`, and a GKB finding that cites
it. The seed data is a synthetic image; to search your own imagery, load it first
({doc}`/use/load-data`).

## What the script shows

| Step | Tool | What the server does |
|---|---|---|
| List | `catalog_list_collections` | Returns the collections the connection may read |
| Search | `catalog_search` | Matches text, box, time and exact metadata filters |
| Read | `catalog_get_record` | Returns one record with its footprint and time |
| Publish | `gkb_publish` | Validates the Markdown, stores it once per key |
| Read back | `gkb_get_artifact` | Returns the stored finding |

The script is `docs/examples/mcp_tour.py`. To write your own client, see
{doc}`/use/own-agent-framework`.

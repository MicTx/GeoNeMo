<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# GeoNeMo client (`geonemo-client`)

Typed, lightweight HTTP clients and offline fakes for the GeoNeMo Toolkit APIs. This
distribution intentionally contains no database drivers, server framework, private
index clients, provider credentials, or MCP tools.

Sign in once with `geonemo --url https://geonemo-services.example.test login`.
Python and the separately packaged `geonemo-mcp` stdio bridge reuse the private local
credential file and refresh authorization automatically. Use `login --token` to import
a scoped API personal token on a headless host. Scripts can continue passing `token=`
explicitly. `logout` clears the local login; `whoami`, `gateways`, `connections`, and
`models CONNECTION_ID` help configure hosted launches without exposing provider keys.
See the repository's `docs/use/credentials.md` and `docs/use/mcp.md` for HTTP OAuth and Codex/Cursor examples.

The package was renamed in the GeoNeMo Toolkit restructure. For one release the old import
name `geonemo_services_client` and the class `GeoNemoServicesClient` keep working as
aliases of `geonemo.client` and `GeoNeMoClient`.

This distribution holds the toolkit's API areas only. Each optional part ships its own
area clients on the same transport, as a light distribution built from the part's
`client/` folder: `geonemo-maritime-client` (vessel detection, Ship visualizations),
`geonemo-sentinel-client` (Sentinel sensors), `geonemo-monitoring-client` (telemetry, run
traces) and `geonemo-agent-service-client` (durable tasks, scopes, inference connections,
wakes, and this CLI's connection commands). With those installed, the old names such as
`geonemo.client.vessel_detection` resolve to the parts' modules, and `GeoNemoServicesClient`
attaches every installed area, for one release.

```python
from geonemo.client import GeoNeMoClient

with GeoNeMoClient(
    "https://geonemo-services.example.test",
    project_id="coastal-change",
) as services:
    discovery = services.discover()
    readiness = services.status.readiness()
    preview = services.media.preview("imagery", "scene-001", max_width=768)
    window = services.media.georeferenced_window(
        "imagery", "scene-001", x=0, y=0, width=512, height=512
    )
```

`project_id` is sent as organizational metadata on every request. It is not an
authorization or tenant boundary. Tests can use `FakeGeoNeMoClient` and the
service-area fakes without a network or local backend stack.

Catalog media remains service-owned. `services.media` exposes typed inspection,
preview, tile, pixel, histogram, and bounded-download methods that accept only a
catalog collection and record ID, plus a bounded self-contained WGS84 GeoTIFF-window
method. Binary results include a content hash, selected `asset_id`, and a caller byte
limit; no method accepts a filesystem path or storage credential.

The media inspection/manifest contract is version `2.0`. A major version change may
remove or reinterpret fields; minor versions are additive. Clients must reject unknown
major versions and tolerate fields added by a compatible minor version. Inspection
reports `affine_crs`, `embedded_gcps`, `safe_annotation_gcps`, or `unsupported` rather
than inferring pixel placement from catalog footprint geometry.

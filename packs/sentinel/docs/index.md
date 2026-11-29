<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Sentinel pack

The Sentinel pack (`geonemo-pack-sentinel`, imported as `geonemo.packs.sentinel`) adds
Sentinel-1 and Sentinel-2 data handling to the Toolkit: SAFE products, product manifests,
Sentinel-2 chips for embedding, and on-demand surface reflectance from L1B granules.

| Registered through | What it adds |
|---|---|
| `add_cli` | `geonemo-services sentinel` (adopt, audit, catalog, plan, prune, status, sync, verify). See {doc}`/_generated/reference/server-cli` |
| `add_product_resolver` | Complete, verified SAFE products for retrieval |
| `add_input_type("sentinel2", ...)` | Sentinel-2 chips as an encoder input |
| `add_annotation_reader` | Georeferencing of Sentinel-1 rasters from annotation files |
| Routers, settings, capability, media headers | SAFE product manifests, and the L1B ortho routes and settings |

To see the pack work, start with {doc}`/get-started/similar-chips`: it embeds five
days of Sentinel-2 L2A scenes of a port on a GPU and finds the chips that show ships.

The host-local ingestion pipeline in `packs/sentinel/pipelines/ingest/` is a separate
package with its own environment. The maritime pack requires this pack, and the Clay pack uses its `sentinel2` input type.

```{toctree}
:maxdepth: 1

ingest-pipeline
l1b-ortho
l1b-similarity
serve-your-l1b-data
```

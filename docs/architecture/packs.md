<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Packs

:::{figure} /diagrams/packs.svg
:alt: Packs
:width: 100%
:::

Packs are optional sensor, domain and model extensions in `packs/`. The toolkit never
imports them; they register through the part registry ({doc}`parts`).

## Sentinel

`packs/sentinel/`. Sentinel-1 and Sentinel-2. Host-local acquisition from Copernicus Data
Space into managed storage, catalog and media publication, product manifests, L1B ortho
products, the `sentinel2` encoder input and a batch ingest pipeline. Adds
`GET /v1/media/records/{collection}/{record_id}/product-manifest` and `.../l1b-ortho`, and
the `geonemo-services sentinel` commands.

:::{figure} /diagrams/flow-sentinel-ingest.svg
:alt: Sentinel acquisition and ingest
:width: 100%
:::

Acquisition runs on the host with the pack's commands; the toolkit only receives verified
records.

| Step | What happens |
|---|---|
| 1-4 | `plan`: read a request file, discover products over STAC, read the exact file inventory over S3, group the products and record an immutable plan |
| 5-7 | `sync`: download the planned files, stage and hash each product, publish it atomically and write its receipt |
| 8 | `verify`: check the files against their receipts |
| 9-11 | `catalog`: publish verified metadata and media in batches with an `Idempotency-Key` (`POST /v1/catalog/ingest`). The toolkit serves catalog and media records; product manifests come from the pack |
| 12-13 | Optional: the host-local GPU ingest pipeline reads SAFE files, cuts chips and embeds them; the vectors are imported with `POST /v1/retrieval/corpora/{corpus_id}/imports` |

Retrieval can also embed Sentinel-2 products itself: the pack registers the `sentinel2`
input type and a product resolver.

## Maritime

`packs/maritime/`. Requires the Sentinel pack. The vessel-detection tool family
(`/v1/vessel-detection`, `vessel_detection_*`, `sentinel_1_vessel*`, `sentinel_2_vessel*`),
Sentinel-1 and Sentinel-2 detector images, Ship report schemas and renderers
(`/v1/gkb/artifacts/{artifact_id}/ship-visualization`) and the maritime skills. Runs as
`vessel-controller` and `vessel-storage-init`.

## Clay

`packs/clay/`. A model pack: the Clay encoder behind the embedding service and shared
retrieval. Adds the `clay-triton` container. Swappable by configuration.

## Nemotron

`packs/nemotron/`. A model pack: Nemotron VL text and image embeddings behind the embedding
service and shared retrieval. Adds the `nemotron-vl` container.

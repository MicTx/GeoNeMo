<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Sentinel-2 ingestion pipeline

Build a searchable geospatial embedding index from Sentinel-2 L2A imagery or
explicitly configured L1B products. See [L1B preparation and ingestion](L1B.md)
for the source-only cugeo runtime and required auxiliary data.
`cugeo.pipeline` owns ingestion, model input preparation, embedding, vector
storage, and retrieval. It uses `cugeo.raster` for GPU JPEG2000 reads and
`cugeo.proj` for coordinate transformation. A separate TCI pipeline supports
NVIDIA NIM image embeddings.

## Installation

Use Python 3.12. The pipeline builds cuGeo's `cugeo-raster` and `cugeo-proj` from a local
checkout of cuGeo `main`. Fetch it from the repository root. The default source is
`https://github.com/NVIDIA/cugeo.git`. Set `CUGEO_REPOSITORY` to use a mirror.

```bash
sh packs/sentinel/scripts/fetch-cugeo.sh
```

Install the native prerequisites described in `cugeo-raster/README.md` and
`cugeo-proj/README.md` of that checkout (`packs/sentinel/pipelines/cugeo/`). Then, from this
directory on a Linux CUDA 13 host:

```bash
uv venv --python 3.12
sdk=$(python3 -c 'import tomllib; print(tomllib.load(open("../cugeo/cugeo-raster/pyproject.toml", "rb"))["project"]["optional-dependencies"]["nvjpeg2k"][0])')
uv pip install "$sdk" 'setuptools>=77' wheel cupy-cuda13x
CUGEO_PROJ_BUILD_CUDA=1 CUGEO_PROJ_CUDA_MAJOR=13 \
  uv pip install --reinstall ../cugeo/cugeo-proj
uv lock --upgrade-package cugeo-proj --upgrade-package cugeo-raster
NVJPEG2K_ROOT="$PWD/.venv/lib/python3.12/site-packages/nvidia/nvjpeg2k" \
CUGEO_RASTER_BUILD_NVJPEG2K=1 CUGEO_PROJ_BUILD_CUDA=1 CUGEO_PROJ_CUDA_MAJOR=13 \
uv sync --locked --extra dev --extra raster-gpu --extra cuvs --extra clay \
  --no-build-isolation-package cugeo-raster --reinstall-package cugeo-raster
```

The bootstrap installs the codec SDK and CUDA-enabled projection wheel before
building the native raster wheel.
`raster-gpu` supplies CUDA Python and nvJPEG2000 runtime dependencies;
`CUGEO_RASTER_BUILD_NVJPEG2K=1` compiles the decoder. Keep `NVJPEG2K_ROOT`
pointed at that SDK when rebuilding. The uv project builds both cuGeo
libraries, including GDAL-compatible bilinear edge handling, from the checkout at
`packs/sentinel/pipelines/cugeo/`. The fetch helper requires a new destination. To
refresh a checkout, move the previous checkout aside first. The source build
requires the cuGeo toolchain prerequisites linked above, including Cargo/Rust
1.85.1 and CUDA 13 for GPU decoding.

This package runs as a host-local batch worker under `packs/sentinel/pipelines/ingest/`, with
its own environment and lockfile. It retains the `cugeo.pipeline` Python namespace
and `cugeo-pipeline` command. Its producer stores are separate from the shared
Services embedding/retrieval lifecycle. Publish verified source metadata and
explicitly import producer-attested vectors through Services to make them available
to API and agent consumers; this CLI does not publish them automatically.

NeMo Retriever is pinned to `2026.9.29.dev679`. Clay uses the upstream v1.5
checkpoint, downloaded on first use from Hugging Face revision
`70200ebcccdf67bf2a0cb9984c77ddee26c10ed2`. Set `HF_TOKEN` when access requires it.
`CUGEO_PIPELINE_CLAY_DIR` overrides the default `~/.cache/cugeo/clay` checkpoint
root; the checkpoint resides under `v1.5/clay-v1.5.ckpt`. The pipeline refuses a
checkpoint, downloaded or local, whose SHA-256 is not
`21432069250b9b3f9a65ffd0071c5ad56b793247285ab0604edf7f531d4798d0`.

The [external acquisition inventory](../../../../docs/external-acquisition.md) covers the
first-use checkpoint download and hosted embedding endpoint.

> NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials. Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.

## Container image

CI builds a Linux amd64 GPU worker from
`packs/sentinel/pipelines/images/ingest/Dockerfile` (relative to the repository root). The image includes Python 3.12, CUDA 13, the locked NeMo
Retriever, Clay/PyTorch and cuVS dependencies, and cuGeo's nvJPEG2000 decoder.
It runs `cugeo-pipeline` as UID/GID 10001. Model checkpoints, imagery, stores,
and credentials are supplied at runtime. TensorRT plans and its optional
Python extra are not included; the default encoder is PyTorch.

MR pipelines build on the `cuda-pipeline-build` runners,
with explicit runner admission and the local Docker socket. They build a
candidate under `ci-cache-review/pipeline` and run
offline CPU packaging checks. Protected `main` publishes
`<project registry>/pipeline:<commit-sha>` only
after the complete delivery validation gate passes. The build job records
the tested digest in `artifacts/ci-images/pipeline.env`; the publication job
records the release digest in `pipeline-release.txt`. Use that digest for
reproducible runs. These checks do not qualify GPU ingestion or model accuracy.

For an explicitly selected GPU and directories owned by UID 10001:

```bash
docker run --rm --gpus device=0 --shm-size=2g \
  --mount type=bind,src=/absolute/imagery,dst=/data,readonly \
  --mount type=bind,src=/absolute/work,dst=/work \
  --mount type=bind,src=/absolute/cache,dst=/home/pipeline/.cache \
  <project registry>/pipeline@sha256:<digest> \
  pipeline /data/product.SAFE --db-uri /work/cuvs --num-gpus 1
```

The host needs NVIDIA Container Toolkit and a driver compatible with CUDA 13.
The cache mount retains Clay weights between runs; supply `HF_TOKEN` through
your runtime secret mechanism if needed. Run `--help` without a GPU for CLI
help. Building needs the cuGeo checkout as the named build context `cugeo`
(`--build-context cugeo=packs/sentinel/pipelines/cugeo`). Pass the resolved SHA
as `--build-arg CUGEO_BUILD_REVISION=<sha>`. The image checks the context against
that SHA and records it in the `io.geonemo.cugeo.revision` label. The
[L1B image builder](../../examples/l1b-similarity/README.md) fetches cuGeo once and
builds both images from that checkout. Builders behind a TLS inspection proxy can
supply a complete trusted CA bundle through the optional `build_ca` BuildKit
secret (`GEONEMO_PIPELINE_BUILD_CA` in CI); it is not copied into the image.
The image is a batch worker and is not added to Services Compose or deployed
by this change.

## L2A ingestion and search

Pass an unpacked, single-granule Sentinel-2 L2A SAFE product:

```bash
uv run cugeo-pipeline info /data/product.SAFE
uv run cugeo-pipeline pipeline /data/product.SAFE --limit 50 --num-gpus 1
uv run cugeo-pipeline search --chip-id <stored-chip-id> --top-k 5
```

The fused actor reads native 10 m and 20 m bands into device buffers, applies
SAFE radiometric offsets and quantification, then performs nodata-aware
bilinear sampling before normalization with Clay's L2A sensor statistics.
The model band order is B02, B03, B04, B05, B06, B07, B08, B8A, B11, B12.
The default CUDA encoder uses upstream PyTorch with FP16 autocast and the
complete spectral patch embedding in FP32 (`fp16-patch32`). The patch module
runs with autocast and TF32 disabled; output vectors are normalized in FP32.
The CLI defaults to 128-pixel chips; `--size 256` selects 256-pixel L2A chips. Decode,
preparation, and embedding share one actor so Ray carries product paths
rather than pixel buffers.

```python
from cugeo.pipeline import create_sentinel_ingestor

reads = (
    create_sentinel_ingestor(num_gpus=1, clay_batch_size=64)
    .products("/data/products")
    .ingest()
)
print(reads[["path", "chips", "embeddings", "cuvs_rows"]])
```

For strict FP32 inference, pass `clay_precision="fp32"` to
`create_sentinel_ingestor`, or select it on the command line:

```bash
uv run cugeo-pipeline pipeline /data/product.SAFE --clay-precision fp32 --db-uri ./cuvs_fp32
```

Search uses an existing L2A chip's stored vector in cuVS; it requires no
embedding endpoint or credentials.
Each payload records its source, location, sensing time, and embedding recipe.
cuVS rejects appends with incompatible dimensions, metric, model, sensor,
preprocessing, precision, implementation, chip size, or normalization. Start a
new table when switching from earlier RGB embeddings or changing that recipe.
Re-ingestion appends rows; duplicate chip IDs make stored-chip queries
ambiguous and are rejected. Use a new table for a fresh ingestion.

The production raster backend is `cugeo_raster`. `run_mode="inprocess"`
executes without Ray scheduling and still requires the selected GPU dependencies.
`reference_manifest` selects published-reference chip locations and strict
PyTorch FP32 inference with 256-pixel chips. It rejects other precision settings.

High-level ingestion holds a host-local table lease through completed writes.
Append runs can overlap; an overwrite run rejects concurrent ingestion to that
table, including Clay and document uploads. Failed replacement writes preserve
the committed generation. Lock files must remain in place between runs.

NIM recipes record the model, endpoint origin/path, output dimension and image
preprocessing. cuVS rejects incompatible appends, including untagged older
vectors. TCI chipping and prewritten PNG ingestion have distinct recipes; use
separate tables for them. Endpoint queries and credentials are excluded from
stored recipes. Preflight rejects HTTP redirects; configure the final endpoint.
LanceDB retains recipe metadata without enforcing cuVS recipe checks.

## TensorRT

TensorRT is an explicit alternative using a fixed batch-64, ten-band H100 BF16
engine; smaller batches are padded and larger batches are split. Other chip
sizes use PyTorch on the same device. Install the `tensorrt` extra in addition
to `clay` and supply an externally built plan for the target GPU and compatible
TensorRT runtime:

```bash
uv run cugeo-pipeline pipeline /data/product.SAFE --clay-impl tensorrt
```

The default engine path is
`~/.cache/cugeo/clay/tensorrt/clay-v1.5-l2a-b64-h100-bf16.engine`.
`CUGEO_PIPELINE_CLAY_TRT_ENGINE` overrides it. The on-demand parity test compares
full and partial batches against PyTorch FP32, requiring minimum cosine
similarity above 0.995 and mean above 0.999.

## NIM and document ingestion

`nim-pipeline` and `create_geo_ingestor` use the TCI graph with NVIDIA's hosted
image embedding endpoint. Supply `NVIDIA_API_KEY`. Each Ray worker
reserves one GPU by default for native raster decoding; hosted embedding
does not remove that decode requirement.
`CUGEO_PIPELINE_EMBED_ENDPOINT` and `CUGEO_PIPELINE_EMBED_MODEL` select an
alternative endpoint and its model. Ingestion checks admission with a small
PNG image before reading imagery or overwriting the store. Keep NIM vectors
in a separate table from Clay vectors; the search command supports stored
L2A vectors in cuVS.

Document ingestion rejects missing, non-finite, or wrong-width embeddings
before opening either vector-store backend, preserving an existing store.

```bash
uv run cugeo-pipeline nim-pipeline /data/product.SAFE --limit 50
```

Use `--backend lancedb` for CPU vector storage. The `chip` and `ingest`
commands write PNG chips and pass them to NeMo's document ingestor with
image-only embedding and OCR, table, and chart extraction disabled. Raster
reads still use `cugeo.raster`. These TCI/PNG paths do not accept raw L1B sensor
geometry. Use the spectral `pipeline --l1b-manifest` path for L1B products.

The CLI and the Python ingestion, search, and chipping entry points tee output
to `outputs/logs/` in the working directory. Set
`CUGEO_PIPELINE_SESSION_LOG=off` to disable this or set it to a log filename.
GPU visibility follows `CUDA_VISIBLE_DEVICES`.

## Storage and development

cuVS 26.10 or newer stores each fragment as one Parquet table containing
normalized float32 vector lists and their payloads. Product batches are staged privately
and published together after the product succeeds. Concurrent writers update
the manifest under a lock; a failed product publishes none of its batches.
For cuVS replacement, existing committed rows remain searchable until the first
nonempty replacement batch or product commits successfully; empty or failed
writes preserve them. Later batches append to the replacement.
Search builds the index lazily, using brute force for small collections and
CAGRA for larger ones. Rebuild serialized indexes after incompatible cuVS
upgrades. `where` filtering uses pandas expressions with cuVS and SQL with
LanceDB. GPU decoding, Clay inference, and cuVS search require a supported
NVIDIA GPU and are unavailable on macOS.

```bash
uv run --extra dev pytest tests -q
uv run --extra dev ruff check .
uv build
```

The default pytest suite is the merge tier and includes generated SAFE metadata
fixtures. Native projection and GPU tests skip explicitly when prerequisites
are absent. Run the on-demand GPU checks with the `dev`, `raster-gpu`, `cuvs`,
`clay` and `tensorrt` extras on the target host; provide the Clay
checkpoint and matching plan at the paths above. The tensor parity check uses
the upstream PyTorch encoder as its reference and covers full and partial
batches. The PyTorch precision check accepts a locally cached checkpoint
without a TensorRT plan and checks 128- and 256-pixel chips. Set
`CUGEO_PIPELINE_SAFE_PRODUCT` to an L2A product to also check CLI ingestion
and stored precision metadata, and TCI windows against Pillow's OpenJPEG
decoder. CUDA checks compare native raster pixels with
fixture input arrays,
coordinates with PROJ, and cuVS filtered search with NumPy neighbors. Native
pixel fixtures require the native lossless JPEG2000 writer and decoder. These
checks do not assert release qualification merely because the host suite passes.

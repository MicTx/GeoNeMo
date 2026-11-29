<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# cugeo-pipeline contributor guide

Read the repository [AGENTS.md](../../../../AGENTS.md) and this library's
[README.md](README.md) before changing the pipeline.

## Ownership

`cugeo-pipeline` owns Sentinel-2 orchestration, image chip records, Clay/NIM
embedding adapters, vector-store adapters, and retrieval.
Raster decoding belongs to `cugeo-raster`; coordinate transformation belongs
to `cugeo-proj`. Use those libraries' public Python interfaces. Do not copy
native raster or projection implementations into this library.

## Layout

- This directory: the `cugeo.pipeline` namespace package, mapped by setuptools. `safe.py` parses identity and sensing metadata;
  `l1b.py` handles discovery and isolated archive materialization;
  `chipper.py` creates chip records; `geo.py`
  adapts coordinate arrays to cugeo-proj.
- `geo_ingestor.py`, `pipeline.py`, and `rasterize.py`: the SAFE/TCI graph.
- `sentinel_ingestor.py` and `sentinel_pipeline.py`: the fused spectral graph;
  `sentinel_l2a.py` assembles ten spectral bands, and `sentinel_l1b.py` composes
  the cuGeo L1B correction workflow using the selected cuGeo checkout and explicit resources.
- `clay_embed.py`, `clay_tensorrt.py`: embedding adapters.
- `clay_reference.py`: reference manifests, radiometry, and model input sampling.
- `vectorstore/`, `ingest.py`, `query.py`, and `cli.py`: persistence,
  document ingestion, query, and command interfaces.
- `ingest_report.py`: ingestion totals; `session_log.py`: operational session logs.
- `data`: packaged sensor statistics and metadata. Weights and
  TensorRT engine plans are external.
- `MANIFEST.in`: includes contributor guidance and tests in source distributions.
- `tests`: pytest regression tests; run the default suite before submitting changes. External
  corpus and GPU tests skip explicitly when their prerequisites are missing.

## Reference and toolchain

NeMo Retriever `2026.9.29.dev679` defines graph/operator and VDB interfaces.
The Clay v1.5 upstream PyTorch encoder defines embedding semantics. Sentinel
SAFE XML defines product identity and sensing metadata; cugeo-raster owns
grid, spectral-asset, radiometry and georeferencing metadata. Projection
answers follow cugeo-proj's PROJ reference; raster answers follow
cugeo-raster's GDAL reference. Use those independent references when
adding numerical checks, and document tolerances for approximate encoders.

Python is `>=3.12,<3.13`, matching NeMo Retriever's requirements. The optional GPU path uses
CUDA 13, PyTorch >=2.9, and cuVS >=26.10. Dependencies and extras are owned
by `pyproject.toml`. Run Python and development checks through this library's
uv project. Keep this environment separate from the Services API environment. This package is
a host-local batch worker; changes do not authorize service deployment or live data mutation.

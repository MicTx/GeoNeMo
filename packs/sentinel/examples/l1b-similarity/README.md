<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# L1B similarity example

Scripts for the Sentinel pack's L1B workflow. The guides are in the pack's published
documentation, `packs/sentinel/docs/`:

- `l1b-similarity.md` runs the sample end to end: L1B to Clay vectors, pinning, serving and
  finding similar chips.
- `serve-your-l1b-data.md` sets up your own granules for ortho images and embeddings.

| File | Use |
|---|---|
| `build-l1b-image.sh` | Builds both images using one checkout of the latest cuGeo `main` |
| `synthetic_table.py` | Writes a synthetic vector table without a GPU |
| `retrieval_config.py` | Pins a vector table as a retrieval dataset configuration |
| `find_similar_chips.py` | Searches for similar chips and records a GKB finding |
| `l1b-index.example.json` | A starting point for the L1B index |
| `l1b-image/` | Image build context |

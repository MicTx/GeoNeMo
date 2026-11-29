<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Nemotron pack

The Nemotron pack (`geonemo-pack-nemotron`, imported as `geonemo.packs.nemotron`) adds
NVIDIA Nemotron VL embeddings for text and images (`nvidia/llama-nemotron-embed-vl-1b-v2`,
2,048 dimensions) to the Toolkit. It has no routes or commands.

| Registered through | What it adds |
|---|---|
| `add_embedding_adapter("nemotron-vl", ...)` | An OpenAI-compatible request codec with query and passage roles. Image queries are not supported; images are passages |
| `add_retrieval_model("nemotron", ...)` | Whole-document preparation of PNG, JPEG, WebP, plain text and Markdown inputs |

Settings in the private retrieval configuration, identical in API and worker processes:

| Key | Effect |
|---|---|
| `nemotron_profile_id` | Enables the model with an embedding profile |
| `nemotron_text_chunk_chars` | Optional. Adds a text-chunking recipe, 64 to 16,384 code points per chunk |
| `nemotron_raster` | Optional. Adds native TIFF windows. See {doc}`retrieval-raster-extension` |

Each optional key adds a distinct recipe and embedding space; whole-document Nemotron and
other models keep theirs. The pack is the smallest worked example in
{doc}`/extend/embedding-adapter`.

```{toctree}
:maxdepth: 1

retrieval-raster-extension
```

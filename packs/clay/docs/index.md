<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Clay pack

The Clay pack (`geonemo-pack-clay`, imported as `geonemo.packs.clay`) adds the Clay v1.5
Sentinel-2 L2A encoder to the Toolkit. Its `sentinel2` input type comes from the Sentinel pack,
so list both packs.

| Registered through | What it adds |
|---|---|
| `add_embedding_adapter("clay-triton", ...)` | A request codec for a locally hosted Triton server |
| `add_retrieval_model("clay", ...)` | Sentinel-2 SAFE preparation, a ten-band tensor codec and an encoder for shared retrieval |
| `add_settings(...)` | `clay_enabled` and `clay_gpu_uuid` |
| `on_runtime("tools", ...)` | The GPU that admits locally hosted embeddings |

Clay is an encoder in the shared embedding-retrieval service, not a separate API. The
adapter and model registration are the worked example in {doc}`/extend/embedding-adapter`.

```{toctree}
:maxdepth: 1

local-clay
```

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Similar chips sample

Scripts for the get-started tutorial, `docs/get-started/similar-chips.md`: download five
days of Sentinel-2 L2A scenes of a port, embed the harbor's chips on a GPU, serve the
vectors on the local stack and find the chips that look most like one that shows a ship.

| File | Use |
|---|---|
| `build-pipeline-image.sh` | Builds the pipeline image locally |
| `fetch-scenes.py` | Downloads clear L2A scenes of one tile over a range of days |
| `embed-scenes.sh` | Embeds the chips of those scenes inside an area, on a GPU |
| `serve-table.sh` | Serves the vector table on the local stack and writes the MCP scope file |
| `show-matches.sh`, `render_matches.py` | Draw the example chip and its matches as one picture |

The agent's MCP calls are in `docs/examples/similar_chips_tour.py`. The L1B variant of
this sample is in `../l1b-similarity/`.

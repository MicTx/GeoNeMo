<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Bilinear boundary oracle

`bilinear_edges.json` is copied byte for byte from cuGeo revision `17be2af92202e6405f33b2743488ec59b2645da3`,
`cugeo-raster/tests/data/bilinear_edges.json`. It contains GDAL 3.8.4 warp
results, independent of the pipeline and CUDA implementation.

To regenerate with the public cuGeo source, run
`sh packs/sentinel/scripts/fetch-cugeo.sh` from the GeoNeMo root. Install GDAL 3.8.4
Python bindings and NumPy in its oracle environment, and run
`python cugeo-raster/scripts/generate_bilinear_edges.py generate` from its
root. Compare the generated JSON with this fixture before updating it. The generator and GDAL version remain
owned by cuGeo; ordinary pipeline tests require neither GDAL nor a sibling
checkout.

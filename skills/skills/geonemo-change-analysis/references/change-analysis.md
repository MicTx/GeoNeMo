<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Change-analysis interpretation

Use observable pixels only. A changed pixel is not automatically an object, cause, or durable
land-cover transition.

Report:

- exact source references and acquisition times supplied by the host;
- analysis extent, common observable fraction, per-source observable coverage, and grid resolution;
- the per-scene robust normalization and material-change threshold;
- changed area, region count, and bounded region evidence;
- mask and difference artifact hashes;
- coverage gaps, nodata/cloud limitations, resampling, and likely confounders.

`metadata_aligned` means the comparison used authoritative CRS and affine transforms. It is not an
independent sub-pixel registration measurement. Scene-wise percentile normalization reduces
radiometric differences but may suppress scene-wide brightness changes or amplify low-contrast
noise. Semantic model output can suggest what a region depicts; it cannot replace the measured
mask or prove causation.

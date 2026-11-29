<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Status and count semantics

- Build an observation only from a terminal succeeded run and a cursor-exhausted exact result.
- Interpret `total=0` as zero detector-retained candidates for that successful run.
- Treat failed or cancelled runs as unknown outcomes, never zero observations.
- Do not synthesize the former complete/partial/unusable coverage semantics. The GeoNeMo server v1 does not
  expose window completion or observable coverage.
- Call report aggregates `sum_retained_candidates`. Detections across products may refer to the
  same physical vessel and are not deduplicated identities.
- Use `completed_at` only as detector processing completion. It is not acquisition time.
- If exact catalog context supplies acquisition time or source geometry, preserve it separately and
  never claim it describes analyzed or observable coverage.

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Rendering policy

The `geo_change.v3` adapter gives status, exact media-asset sources, quality, measurement, regions, evidence,
provenance, limitations, and warnings first-class sections. Other schemas use a stable generic
adapter and receive an explicit generic-adapter warning.

Rendering rules:

- Preserve the manifest exactly and compute its hash from canonical JSON.
- Never dereference a URL or a path found inside the manifest.
- Hash only evidence files explicitly listed in the renderer input and constrained beneath staging.
- Escape HTML content. Keep unknown structured fields as canonical JSON rather than guessing
  semantics.
- Always render status, limitations, warnings, uncertainty, provenance, and truncation, including
  an explicit `not supplied` value where absent.
- Do not imply independent validation, publication, or operational approval.

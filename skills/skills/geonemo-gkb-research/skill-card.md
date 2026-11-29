<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# GeoNeMo GKB Research skill card

- **Owner:** GeoNeMo maintainers
- **Version / license:** 2.0.0 / MIT
- **Purpose:** Discover and exact-read durable GeoNeMo knowledge with complete context and lineage.
- **Dependencies:** Host `gkb_search` and `gkb_read` capabilities.
- **Network / credentials:** Host-owned only; the skill contains no executable code or secrets.
- **Outputs:** Stable artifact citations, scoped synthesis, lineage, contradictions, limitations,
  completeness, and provenance.
- **Risks:** Treating snippets as authority, overlooking supersession, incomplete paging, or
  interpreting unknown extensions.
- **Mitigations:** Mandatory exact reads, stable-ID citations, lineage traversal, explicit
  completeness, and opaque extension handling.
- **Trust tier:** Evaluation and static scanning; no NVIDIA verification, benchmark, or
  signature is claimed.

Consequential conclusions require human review.

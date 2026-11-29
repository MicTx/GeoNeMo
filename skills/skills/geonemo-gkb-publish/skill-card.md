<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# GeoNeMo GKB Publish skill card

- **Owner:** GeoNeMo maintainers
- **Version / license:** 2.0.0 / MIT
- **Purpose:** Assess measures and perform explicit, immutable, idempotent knowledge publication.
- **Dependencies:** Host exact-read and capability-gated `gkb_publish`; Python 3.12 for offline
  assessment.
- **Network / credentials:** Host-owned only. The bundled script is offline and reads no secrets.
- **Outputs:** Baseline assessments or durable artifact IDs, content hashes, lineage, warnings, and
  idempotency disposition.
- **Risks:** Unauthorized writes, replay conflict, incompatible measures, incomplete history, or
  loss of evidence and limitations.
- **Mitigations:** Explicit `gkb.write`, stable idempotency, exact reads, finite/unit-compatible
  assessment, immutable supersession, and fail-closed conflicts.
- **Trust tier:** Evaluation and static scanning; no NVIDIA verification, benchmark, or
  signature is claimed.

Publication and consequential assessments require human review.

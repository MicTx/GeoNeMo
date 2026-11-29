<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# GeoNeMo Change Analysis skill card

- **Owner:** GeoNeMo maintainers
- **Version / license:** 2.0.0 / MIT
- **Purpose:** Measure material optical-EO change and optionally interpret bounded evidence.
- **Dependencies:** Host catalog/media and optional vision capabilities; Python 3.12 with locked
  NumPy, Pillow, and Rasterio for deterministic analysis.
- **Network / credentials:** Host-owned only. The bundled script is offline and reads no secrets.
- **Outputs:** `geo_change.v3`, exact media-asset provenance, bounded evidence artifacts, quality, limitations, hashes, and
  provenance.
- **Risks:** Misregistration, unobservable pixels, radiometric confounders, semantic overclaiming,
  or treating unsupported data as no change.
- **Mitigations:** Authoritative georeferencing, explicit observability, conservative status
  semantics, deterministic masks, and separation of measurement from model interpretation.
- **Trust tier:** Testing and static scanning; no NVIDIA verification, benchmark, or
  signature is claimed.

Human review is required before operational use.

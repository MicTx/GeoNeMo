<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# GeoNeMo Report Generation skill card

- **Owner:** GeoNeMo maintainers
- **Version / license:** 2.1.0 / MIT
- **Purpose:** Produce bounded deterministic Markdown and HTML from an exact GeoNeMo result.
- **Dependencies:** Python 3.12; no third-party packages, network, or credentials for generic
  rendering. Default single-scene Sentinel-2 vessel reports require the available sensor skill
  and its host media capabilities instead.
- **Outputs:** Agent-owned local report artifacts and link, canonical manifest hash, evidence
  hashes, warnings, and rendering provenance.
- **Risks:** Omitting uncertainty, following unsafe references, evidence substitution, HTML
  injection, making new analytical claims, or substituting a generic report for vessel imagery.
- **Mitigations:** Exact manifest input, constrained staged evidence, HTML escaping, stable generic
  rendering, explicit non-validation disclaimer, and routing ordinary single-scene Sentinel-2
  vessel reports to the sensor skill while preserving explicit format choices.
- **Trust tier:** Evaluation and static scanning; no NVIDIA verification, benchmark, or
  signature is claimed.

Human review is required before operational publication.

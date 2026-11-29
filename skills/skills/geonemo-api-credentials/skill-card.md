<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# GeoNeMo API Credentials skill card

- **Owner:** GeoNeMo maintainers
- **Version / license:** 1.0.0 / MIT
- **Purpose:** Configure and independently verify audience-bound GeoNeMo API authorization.
- **Dependencies:** Host secret handling, approved TLS trust, HTTPS access, and the existing
  `geonemo-client` CLI/Python package or a host HTTP client.
- **Network / credentials:** Host-owned only; no executable code, credential values, or store.
- **Outputs:** Sanitized endpoint/client configuration, identity, scopes, capability evidence,
  independent connection states, and remaining user action.
- **Risks:** Wrong token audience, secret disclosure, stale HTTP endpoints, TLS bypass,
  unnecessary token issuance, and declaring success from configuration alone.
- **Mitigations:** Existing-credential reuse, non-echoing import, separate API/MCP credentials,
  approved CA trust, actual identity/discovery checks, and bounded failure handling.
- **Trust tier:** Offline deterministic evaluation and static scanning; no live OAuth-client
  interoperability, NVIDIA verification, benchmark, or signature is claimed.

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# GeoNeMo MCP Credentials skill card

- **Owner:** GeoNeMo maintainers
- **Version / license:** 1.0.0 / MIT
- **Purpose:** Configure and verify authenticated GeoNeMo HTTP MCP clients independently of API login.
- **Dependencies:** Existing MCP client, host secret handling, approved TLS trust, and HTTPS access.
- **Network / credentials:** Host-owned only; no executable code, credential values, or store.
- **Outputs:** Sanitized client/server configuration, independent API/MCP states, initialization
  and tool-discovery evidence, and remaining user action.
- **Risks:** API/MCP token substitution, literal secrets in config, stale process environment,
  TLS bypass, and treating configuration or tool discovery as permission to execute tools.
- **Mitigations:** Separate audiences and credential stores, native OAuth or secret references,
  client-specific trust, actual configured-client verification, and read-only checks.
- **Trust tier:** Offline deterministic evaluation and static scanning; no live OAuth-client
  interoperability, NVIDIA verification, benchmark, or signature is claimed.

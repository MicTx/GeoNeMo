// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Discovery capability sets for tests, in the server's order.

/** What the toolkit alone lists, without optional parts. */
export const TOOLKIT_CAPABILITIES = [
  "gkb", "gkb_projection", "catalog", "media", "console", "embedding", "retrieval", "status", "mcp",
] as const;

/** The toolkit with every optional part: monitoring, the maritime pack and the agent service. */
export const ALL_CAPABILITIES = [
  ...TOOLKIT_CAPABILITIES, "telemetry", "vessel_detection", "agent_service", "inference_connections",
] as const;

export function discoveryWith(names: readonly string[], unavailable: readonly string[] = []) {
  return {
    service: "geonemo-services", api_version: "v1", server_version: "test",
    server_identity: "test", environment: "isolated-development",
    environment_label: "Isolated development", trusted_network: true,
    endpoints: { api: "/v1" },
    capabilities: [
      ...names.map((name) => ({ name, available: true, routes: [] })),
      ...unavailable.map((name) => ({ name, available: false, routes: [] })),
    ],
  };
}

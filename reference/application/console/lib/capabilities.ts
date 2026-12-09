// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * Capabilities the console reads from Services discovery (`GET /v1/console/discovery`).
 *
 * The toolkit lists its own areas; optional parts add theirs (`add_capability` in each
 * part's `part.py`). The console shows a page only when the deployment provides every
 * capability the page needs.
 */
export const CAPABILITY = {
  gkb: "gkb",
  catalog: "catalog",
  retrieval: "retrieval",
  status: "status",
  mcp: "mcp",
  /** The reference application's monitoring part. */
  telemetry: "telemetry",
  /** The reference orchestration's agent service. */
  agentService: "agent_service",
  /** Users' private inference connections, served by the agent service part. */
  inferenceConnections: "inference_connections",
  /** The maritime pack. */
  vesselDetection: "vessel_detection",
} as const;

import { english, type MessageKey, type Translator } from "@/lib/i18n/messages";

const LABELS: Readonly<Partial<Record<string, MessageKey>>> = {
  [CAPABILITY.gkb]: "GKB",
  [CAPABILITY.catalog]: "catalog",
  [CAPABILITY.retrieval]: "embedding retrieval",
  [CAPABILITY.status]: "status",
  [CAPABILITY.mcp]: "MCP tools",
  [CAPABILITY.telemetry]: "monitoring",
  [CAPABILITY.agentService]: "agent service",
  [CAPABILITY.inferenceConnections]: "inference connections",
  [CAPABILITY.vesselDetection]: "maritime pack (vessel detection)",
};

export function capabilityLabel(name: string, t: Translator = english.t): string {
  const key = Object.hasOwn(LABELS, name) ? LABELS[name] : undefined;
  return key ? t(key) : name;
}

/** The names of the capabilities a discovery document lists as available. */
export function availableCapabilities(discovery: unknown): ReadonlySet<string> {
  const names = new Set<string>();
  const listed = (discovery as { capabilities?: unknown } | null | undefined)?.capabilities;
  if (!Array.isArray(listed)) return names;
  for (const capability of listed) {
    const { name, available } = (capability ?? {}) as { name?: unknown; available?: unknown };
    // The contract's default for `available` is true.
    if (typeof name === "string" && available !== false) names.add(name);
  }
  return names;
}

/** The capabilities in `requires` that `capabilities` lacks. */
export function missingCapabilities(
  capabilities: ReadonlySet<string>,
  requires: readonly string[],
): string[] {
  return requires.filter((name) => !capabilities.has(name));
}

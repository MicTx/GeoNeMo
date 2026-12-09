// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { MessageKey, Translator } from "./messages";

const stateLabels = {
  ready: "ready", degraded: "degraded", failed: "failed", unknown: "unknown", disabled: "disabled",
  starting: "starting", queued: "queued", working: "working", sleeping: "Sleeping", idle: "idle", stopping: "stopping",
  needs_attention: "needs_attention", paused: "paused", stopped: "stopped", expired: "expired",
  pending: "pending", running: "running", succeeded: "succeeded", completed: "completed", cancelled: "cancelled",
  cancelling: "cancelling", warning: "warning", error: "error", critical: "critical",
} as const satisfies Record<string, MessageKey>;

/** Apply only to typed status fields, not IDs, free-form content, or raw diagnostics. */
export function stateLabel(state: string, t: Translator): string {
  return Object.hasOwn(stateLabels, state) ? t(stateLabels[state as keyof typeof stateLabels]) : state;
}

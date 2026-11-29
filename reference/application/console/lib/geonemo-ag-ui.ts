// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { HttpAgent, type AgentSubscriber, type RunAgentParameters } from "@ag-ui/client";
import type { AgentMessage, MessageReference } from "./agents-api";

export function conversationMessagesToAgUi(messages: readonly AgentMessage[]) {
  return messages
    .filter((message) => message.role === "user" || message.role === "assistant")
    .map((message) => ({
      id: message.id,
      role: message.role as "user" | "assistant",
      content: message.content,
      metadata: message.references?.length ? { references: message.references } : undefined,
    }));
}

type GeoNemoAgentOptions = {
  conversationId: string;
  references: () => readonly MessageReference[];
  onRunStart?: () => void;
  onRunFinished?: () => void;
};

/** Keeps GeoNeMo's validated reference metadata at the protocol boundary. */
export class GeoNemoHttpAgent extends HttpAgent {
  private readonly currentReferences: () => readonly MessageReference[];
  private readonly onRunStart?: () => void;
  private readonly onRunFinished?: () => void;
  private activeDurableRunId: string | null = null;

  constructor({ conversationId, references, onRunStart, onRunFinished }: GeoNemoAgentOptions) {
    super({
      url: `/api/services/v1/conversations/${encodeURIComponent(conversationId)}/ag-ui`,
      threadId: conversationId,
      headers: { Accept: "text/event-stream" },
    });
    this.currentReferences = references;
    this.onRunStart = onRunStart;
    this.onRunFinished = onRunFinished;
    this.fetch = async (input, init) => {
      const response = await fetch(input, init);
      this.activeDurableRunId = response.headers.get("x-geonemo-run-id");
      return response;
    };
  }

  /** Explicit cancellation is separate from abortRun, which may mean page navigation. */
  async cancelDurableRun() {
    const runId = this.activeDurableRunId;
    if (!runId) return;
    await fetch(`/api/services/v1/runs/${encodeURIComponent(runId)}/cancel`, {
      method: "POST",
    });
  }

  override async runAgent(parameters?: RunAgentParameters, subscriber?: AgentSubscriber) {
    this.onRunStart?.();
    const references = this.currentReferences();
    try {
      return await super.runAgent({
        ...parameters,
        forwardedProps: {
          ...(parameters?.forwardedProps ?? {}),
          references,
        },
      }, subscriber);
    } finally {
      this.activeDurableRunId = null;
      this.onRunFinished?.();
    }
  }
}

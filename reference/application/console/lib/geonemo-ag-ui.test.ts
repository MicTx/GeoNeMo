// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { afterEach, describe, expect, it, vi } from "vitest";
import { conversationMessagesToAgUi, GeoNemoHttpAgent } from "./geonemo-ag-ui";

describe("GeoNeMo AG-UI client", () => {
  afterEach(() => vi.restoreAllMocks());

  it("targets the bounded conversation endpoint and forwards scoped references", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValue(new Response([
      'data: {"type":"RUN_STARTED","threadId":"conversation-1","runId":"run-1"}',
      "",
      'data: {"type":"RUN_FINISHED","threadId":"conversation-1","runId":"run-1"}',
      "",
      "",
    ].join("\n"), { status: 200, headers: { "Content-Type": "text/event-stream" } }));
    const finished = vi.fn();
    const agent = new GeoNemoHttpAgent({
      conversationId: "conversation-1",
      references: () => [{ type: "catalog_record", id: "record-1", collection: "imagery" }],
      onRunFinished: finished,
    });

    await agent.runAgent({ runId: "run-1" });

    expect(fetchMock).toHaveBeenCalledWith(
      "/api/services/v1/conversations/conversation-1/ag-ui",
      expect.objectContaining({ method: "POST" }),
    );
    const [, init] = fetchMock.mock.calls[0];
    expect(JSON.parse(String(init?.body))).toEqual(expect.objectContaining({
      threadId: "conversation-1",
      runId: "run-1",
      forwardedProps: {
        references: [{ type: "catalog_record", id: "record-1", collection: "imagery" }],
      },
    }));
    expect(finished).toHaveBeenCalledOnce();
  });

  it("loads only displayable durable messages and retains reference metadata", () => {
    expect(conversationMessagesToAgUi([
      { id: "system-1", conversation_id: "conversation-1", sequence: 1, role: "system", content: "private", references: [], created_at: "2026-09-23T00:00:00Z" },
      { id: "user-1", conversation_id: "conversation-1", sequence: 2, role: "user", content: "Inspect this", references: [{ type: "gkb_artifact", id: "artifact-1", collection: null }], created_at: "2026-09-23T00:00:01Z" },
      { id: "assistant-1", conversation_id: "conversation-1", sequence: 3, role: "assistant", content: "Done", references: [], created_at: "2026-09-23T00:00:02Z" },
    ])).toEqual([
      {
        id: "user-1",
        role: "user",
        content: "Inspect this",
        metadata: { references: [{ type: "gkb_artifact", id: "artifact-1", collection: null }] },
      },
      { id: "assistant-1", role: "assistant", content: "Done", metadata: undefined },
    ]);
  });

  it("cancels the durable run only through the explicit cancellation method", async () => {
    let closeStream: (() => void) | undefined;
    const stream = new ReadableStream({
      start(controller) {
        controller.enqueue(new TextEncoder().encode([
          'data: {"type":"RUN_STARTED","threadId":"conversation-1","runId":"client-run-1"}',
          "",
          "",
        ].join("\n")));
        closeStream = () => controller.close();
      },
    });
    const fetchMock = vi.spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(new Response(stream, {
        status: 200,
        headers: {
          "Content-Type": "text/event-stream",
          "X-GeoNemo-Run-Id": "durable-run-1",
        },
      }))
      .mockResolvedValueOnce(new Response("{}", { status: 200 }));
    const agent = new GeoNemoHttpAgent({
      conversationId: "conversation-1",
      references: () => [],
    });

    const running = agent.runAgent({ runId: "client-run-1" });
    await vi.waitFor(() => expect(fetchMock).toHaveBeenCalledOnce());
    await agent.cancelDurableRun();

    expect(fetchMock).toHaveBeenNthCalledWith(
      2,
      "/api/services/v1/runs/durable-run-1/cancel",
      { method: "POST" },
    );
    closeStream?.();
    await running;
  });
});

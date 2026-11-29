// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { afterEach, describe, expect, it, vi } from "vitest";
import { agentsApi } from "./agents-api";

describe("agent API client", () => {
  it("opts into monitoring and launch requirements without changing legacy API paths", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch").mockImplementation(async () => new Response("{}"));
    await agentsApi.getInstance("agent/id");
    expect(fetchMock.mock.lastCall?.[0]).toBe("/api/services/v1/agent-instances/agent%2Fid");
    await agentsApi.monitoringInstance("agent/id");
    expect(fetchMock.mock.lastCall?.[0]).toBe("/api/services/v1/agent-instance-monitoring/agent%2Fid");
    await agentsApi.monitoringHistory("agent/id", 25);
    expect(fetchMock.mock.lastCall?.[0]).toBe("/api/services/v1/agent-instance-monitoring/agent%2Fid/history?limit=25&offset=25");
    await agentsApi.monitoringInstances("live_only=true");
    expect(fetchMock.mock.lastCall?.[0]).toBe("/api/services/v1/agent-instance-monitoring?live_only=true");
    await agentsApi.launchRequirements("agent/id", "release/id");
    expect(fetchMock.mock.lastCall?.[0]).toBe("/api/services/v1/agent-definitions/agent%2Fid/launch-requirements?release_id=release%2Fid");
  });
  afterEach(() => vi.restoreAllMocks());

  it("requests editor options for the selected agent with an encoded identifier", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValue(new Response(JSON.stringify({ model_ids: [], skills: [], tools: [] })));
    await agentsApi.definitionOptions("agent/id & scope");
    expect(fetchMock.mock.calls[0]?.[0]).toBe("/api/services/v1/agent-definitions/agent%2Fid%20%26%20scope/editor-options");
  });

  it("uses the native agent-root multipart contract without overriding its boundary", async () => {
    const response = {
      id: "import-1",
      status: "ready",
      agent_name: "observer",
      description: "Observer",
    };
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValue(new Response(JSON.stringify(response), { status: 201 }));
    const archive = new File(["archive"], "observer.tar.gz", { type: "application/gzip" });

    await agentsApi.createImport(archive, `registry.example/observer@sha256:${"a".repeat(64)}`, {
      sourceRepository: "https://git.example/observer",
      sourceRevision: "revision-1",
    });

    const [, init] = fetchMock.mock.calls[0];
    expect(init?.body).toBeInstanceOf(FormData);
    const body = init?.body as FormData;
    expect(body.get("agent_root")).toBe(archive);
    expect(body.get("image_ref")).toBe(`registry.example/observer@sha256:${"a".repeat(64)}`);
    expect(body.get("source_repository")).toBe("https://git.example/observer");
    expect(body.get("source_revision")).toBe("revision-1");
    expect(new Headers(init?.headers).has("Content-Type")).toBe(false);
  });

  it("parses the backend's one-shot SSE event response", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(new Response([
      "id: 1",
      "event: run.queued",
      'data: {"run_id":"run-1","sequence":1,"event":"run.queued","data":{},"created_at":"2026-09-11T00:00:00Z"}',
      "",
      "",
    ].join("\n"), { status: 200, headers: { "Content-Type": "text/event-stream" } }));

    await expect(agentsApi.runEvents("run-1", 0)).resolves.toEqual([expect.objectContaining({
      run_id: "run-1",
      sequence: 1,
      event: "run.queued",
    })]);
  });

  it("turns FastAPI validation details into a readable Console error", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(new Response(JSON.stringify({
      detail: [{ loc: ["body", "collections"], msg: "Field required", type: "missing" }],
    }), { status: 422, headers: { "Content-Type": "application/json" } }));

    await expect(agentsApi.getAgent("agent-1")).rejects.toThrow("body.collections: Field required");
  });

  it("sends typed references through the turn endpoint", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValue(new Response(JSON.stringify({
      run: { id: "run-1" },
      events_url: "/v1/runs/run-1/events",
    }), { status: 202, headers: { "Content-Type": "application/json" } }));

    await agentsApi.createRun("conversation-1", "Inspect this", "turn-request-1", [{
      type: "catalog_record",
      id: "record-1",
      collection: "imagery",
    }]);

    expect(fetchMock).toHaveBeenCalledWith(
      "/api/services/v1/conversations/conversation-1/turns",
      expect.objectContaining({
        method: "POST",
        headers: expect.any(Headers),
        body: JSON.stringify({ message: "Inspect this", references: [{ type: "catalog_record", id: "record-1", collection: "imagery" }] }),
      }),
    );
    const [, init] = fetchMock.mock.calls[0];
    expect(new Headers(init?.headers).get("Idempotency-Key")).toBe("turn-request-1");
  });

  it("reads the durable conversation session through the Console BFF", async () => {
    const session = {
      conversation_id: "conversation-1",
      status: "open",
      active_run_id: null,
      last_event_sequence: 0,
    };
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValue(new Response(JSON.stringify(session), {
      status: 200,
      headers: { "Content-Type": "application/json" },
    }));

    await expect(agentsApi.getConversationSession("conversation-1")).resolves.toEqual(session);
    expect(fetchMock).toHaveBeenCalledWith(
      "/api/services/v1/conversations/conversation-1/session",
      expect.any(Object),
    );
  });

  it("downloads edited definition YAML using the server filename", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValue(new Response("name: custom\n", {
      status: 200,
      headers: {
        "Content-Type": "application/yaml",
        "Content-Disposition": 'attachment; filename="imagery-guide-agent.yaml"',
      },
    }));
    const update = {
      description: "Custom guide",
      system_instructions: "Help the user.",
      task_instructions: "",
      model_id: "nvidia/llama",
      temperature: 0.2,
      skills: [],
      allowed_tools: [],
      timeout_seconds: 300,
      max_turns: 24,
      lifecycle: "active" as const,
      interaction_modes: ["chat"],
      expected_definition_digest: `sha256:${"a".repeat(64)}`,
    };

    const result = await agentsApi.downloadCustomDefinition("agent-1", update);

    expect(result.filename).toBe("imagery-guide-agent.yaml");
    await expect(result.blob.text()).resolves.toBe("name: custom\n");
    expect(fetchMock).toHaveBeenCalledWith(
      "/api/services/v1/agent-definitions/agent-1/download",
      expect.objectContaining({ method: "POST", body: JSON.stringify(update) }),
    );
  });
});

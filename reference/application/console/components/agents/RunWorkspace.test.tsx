// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { agentsApi, type AgentConversation, type AgentRun } from "@/lib/agents-api";
import { RunWorkspace } from "./RunWorkspace";

vi.mock("@/lib/agents-api", () => ({
  agentsApi: {
    getRun: vi.fn(),
    runEvents: vi.fn(),
    getConversation: vi.fn(),
    cancelRun: vi.fn(),
  },
}));

const conversation: AgentConversation = {
  id: "conversation-1",
  agent_id: "agent-1",
  deployment_id: "deployment-1",
  release_id: "release-1",
  project_id: "maritime-research",
  title: "Vessel review",
  created_at: "2026-09-11T00:00:00Z",
  updated_at: "2026-09-11T00:01:00Z",
};

const run: AgentRun = {
  id: "run-1",
  conversation_id: conversation.id,
  deployment_id: "deployment-1",
  status: "succeeded",
  input_message_id: "input-1",
  input_sequence: 1,
  output_message_id: "output-1",
  platform_session_id: "platform-session-1",
  trace_id: "trace-1",
  trace_url: "http://phoenix.example/projects/geonemo/traces/trace-1",
  error: null,
  cancel_requested: false,
  created_at: "2026-09-11T00:00:00Z",
  started_at: "2026-09-11T00:00:01Z",
  completed_at: "2026-09-11T00:01:00Z",
};

describe("Durable run view", () => {
  beforeEach(() => {
    vi.resetAllMocks();
    vi.mocked(agentsApi.getRun).mockResolvedValue(run);
    vi.mocked(agentsApi.runEvents).mockResolvedValue([{ run_id: run.id, sequence: 1, event: "run.succeeded", data: { output_message_id: "output-1" }, created_at: run.completed_at! }]);
    vi.mocked(agentsApi.getConversation).mockResolvedValue({ conversation, messages: [
      { id: "input-1", conversation_id: conversation.id, run_id: run.id, sequence: 1, role: "user", content: "Find the newest vessels", created_at: run.created_at },
      { id: "output-1", conversation_id: conversation.id, run_id: run.id, sequence: 2, role: "assistant", content: "I found three candidate vessels.", created_at: run.completed_at! },
    ] });
  });

  it("renders persisted input, output, events, and Phoenix trace linkage", async () => {
    render(<RunWorkspace runId="run-1" />);
    expect(await screen.findByText("Find the newest vessels")).toBeVisible();
    expect(screen.getByText("I found three candidate vessels.")).toBeVisible();
    expect(screen.getByText("run.succeeded")).toBeVisible();
    expect(screen.getByRole("link", { name: /Open trace in Phoenix/i })).toHaveAttribute("href", run.trace_url);
    expect(screen.getByRole("link", { name: "Back to agent" })).toHaveAttribute("href", "/agents/agent-1");
  });
});

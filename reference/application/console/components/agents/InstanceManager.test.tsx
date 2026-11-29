// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { agentsApi, type AgentInstance } from "@/lib/agents-api";
import { withCapabilities } from "@/test-utils";
import { InstanceManager } from "./InstanceManager";

vi.mock("@/lib/agents-api", () => ({
  agentsApi: { listInstances: vi.fn(), submitInstanceTask: vi.fn() },
}));

const instance: AgentInstance = {
  can_control: true, event_wakes_available: false,
  work_mode: "interactive", run_immediately: true, publication_requested: false,
  id: "instance-1", name: "Investigator", agent_id: "agent-1",
  definition_name: "Observer", project_id: "default", collections: ["imagery"],
  status: "idle", specialization: { interaction_modes: [] },
  ttl_seconds: null, swarm_name: null, error: null,
  release_id: "release-1", definition_digest: `sha256:${"a".repeat(64)}`,
  deployment_id: "deployment-1", conversation_id: "conversation-1",
  initial_prompt: "Inspect imagery", current_prompt: null,
  active_run: null, last_run: null, last_activity: null,
  resources: { available: false, reason: "not_sampled" },
  created_at: "2026-10-01T00:00:00Z", updated_at: "2026-10-01T00:00:00Z",
};

afterEach(() => { vi.unstubAllGlobals(); vi.resetAllMocks(); });

describe("Instance follow-ups", () => {
  it("links an agent's name to its monitoring page only when the deployment has monitoring", async () => {
    vi.mocked(agentsApi.listInstances).mockResolvedValue({
      items: [instance], total: 1, limit: 25, offset: 0, generated_at: "now",
    });
    const { unmount } = render(<InstanceManager />, { wrapper: withCapabilities() });
    expect(await screen.findByRole("link", { name: "Investigator" })).toHaveAttribute("href", "/agents/monitoring/instance-1");
    unmount();
    render(<InstanceManager />, { wrapper: withCapabilities(["agent_service"]) });
    expect(await screen.findByText("Investigator")).toBeVisible();
    expect(screen.queryByRole("link", { name: "Investigator" })).not.toBeInTheDocument();
  });

  it("submits without randomUUID, retains the retry key, and gives subsequent tasks fresh keys", async () => {
    vi.stubGlobal("crypto", { getRandomValues: crypto.getRandomValues.bind(crypto) });
    vi.mocked(agentsApi.listInstances).mockResolvedValue({
      items: [instance], total: 1, limit: 25, offset: 0, generated_at: "now",
    });
    vi.mocked(agentsApi.submitInstanceTask)
      .mockRejectedValueOnce(new Error("Temporary failure"))
      .mockResolvedValue({ id: "run-1", status: "queued" } as Awaited<ReturnType<typeof agentsApi.submitInstanceTask>>);
    render(<InstanceManager />);
    const prompt = await screen.findByLabelText("Follow-up task for Investigator");
    fireEvent.change(prompt, { target: { value: "Check the next scene" } });
    fireEvent.click(screen.getByRole("button", { name: "Submit follow-up" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Temporary failure");
    const firstKey = vi.mocked(agentsApi.submitInstanceTask).mock.calls[0][2];
    expect(firstKey).toMatch(/^[0-9a-f-]{36}$/);
    expect(prompt).toHaveValue("Check the next scene");
    fireEvent.click(screen.getByRole("button", { name: "Submit follow-up" }));
    expect(await screen.findByRole("status")).toHaveTextContent("Follow-up queued.");
    expect(vi.mocked(agentsApi.submitInstanceTask).mock.calls[1]).toEqual([
      "instance-1", "Check the next scene", firstKey,
    ]);
    expect(prompt).toHaveValue("");
    // An explicit new submission of the same prompt is a distinct task.
    fireEvent.change(prompt, { target: { value: "Check the next scene" } });
    fireEvent.click(screen.getByRole("button", { name: "Submit follow-up" }));
    expect(await screen.findByRole("status")).toHaveTextContent("Follow-up queued.");
    expect(vi.mocked(agentsApi.submitInstanceTask).mock.calls).toHaveLength(3);
    expect(vi.mocked(agentsApi.submitInstanceTask).mock.calls[2][2]).not.toBe(firstKey);
  });
});

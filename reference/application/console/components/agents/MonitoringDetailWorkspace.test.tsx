// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { agentsApi, type AgentFailure, type InstanceMonitoringDetail } from "@/lib/agents-api";
import { MonitoringDetailWorkspace } from "./MonitoringDetailWorkspace";

vi.mock("./TraceExplorer", () => ({ TraceExplorer: () => null }));
vi.mock("./WakeControls", () => ({ WakeControls: () => null }));
vi.mock("@/lib/agents-api", () => ({ agentsApi: { monitoringInstance: vi.fn(), monitoringHistory: vi.fn() } }));

const failure: AgentFailure = {
  code: "collection_scope_required", stage: "startup",
  summary: "No imagery collection was selected for tools that require one.",
  recovery: "Launch a new agent with at least one imagery collection selected.",
  run_id: "failed-run", trace_id: "trace-1", occurred_at: "2026-10-16T20:40:25Z",
};
const detail = {
  instance: {
    id: "instance-1", deployment_id: "deployment-1", name: "Test Nemo Agent",
    agent_id: "definition-1", definition_name: "Vessel observer", project_id: "default",
    collections: [], status: "idle", specialization: {}, resources: { available: false },
    failure,
  }, resource_history: [], activities: [],
} as unknown as InstanceMonitoringDetail;

describe("Agent failure explanations", () => {
  beforeEach(() => {
    vi.resetAllMocks();
    vi.mocked(agentsApi.monitoringInstance).mockResolvedValue(detail);
    vi.mocked(agentsApi.monitoringHistory).mockResolvedValue({
      items: [{ run: { id: "failed-run", deployment_id: "deployment-1", status: "failed", created_at: "2026-10-16T20:40:20Z", error: "Task failed. Execution details are retained in host logs." }, prompt: "Find imagery", failure }],
      total: 1, limit: 25, offset: 0,
    } as Awaited<ReturnType<typeof agentsApi.monitoringHistory>>);
  });

  it("puts the cause and next step above configuration and preserves it in past work", async () => {
    render(<MonitoringDetailWorkspace agentId="instance-1" />);
    const alert = await screen.findByRole("alert", { name: "Failure explanation" });
    expect(within(alert).getByText(failure.summary)).toBeVisible();
    expect(within(alert).getByText(failure.recovery)).toBeVisible();
    expect(within(alert).getByText(/Failed stage: startup/)).toBeVisible();
    expect(alert.compareDocumentPosition(screen.getByText("Captured instructions and settings")) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(screen.getAllByText(failure.summary)).toHaveLength(2);
    expect(screen.queryByText(/Execution details are retained in host logs/)).not.toBeInTheDocument();
    const writeText = vi.fn().mockResolvedValue(undefined);
    Object.defineProperty(navigator, "clipboard", { value: { writeText }, configurable: true });
    fireEvent.click(within(alert).getByRole("button", { name: "Copy diagnostics" }));
    await waitFor(() => expect(writeText).toHaveBeenCalledWith(expect.stringContaining("Run: failed-run")));
    expect(writeText.mock.calls[0][0]).toContain("Agent: instance-1");
    expect(writeText.mock.calls[0][0]).toContain("Deployment: deployment-1");
    expect(writeText.mock.calls[0][0]).toContain("Trace: trace-1");
  });

  it("keeps identifiers available when clipboard access is denied", async () => {
    render(<MonitoringDetailWorkspace agentId="instance-1" />);
    const alert = await screen.findByRole("alert", { name: "Failure explanation" });
    Object.defineProperty(navigator, "clipboard", { value: { writeText: vi.fn().mockRejectedValue(new Error("denied")) }, configurable: true });
    fireEvent.click(within(alert).getByRole("button", { name: "Copy diagnostics" }));
    expect(await within(alert).findByRole("status")).toHaveTextContent("Select and copy");
    fireEvent.click(within(alert).getByText("Diagnostic details"));
    expect(within(alert).getByText(/Run: failed-run/)).toBeVisible();
  });

  it("retains the past failure after a newer task succeeds without a current alert", async () => {
    vi.mocked(agentsApi.monitoringInstance).mockResolvedValue({ ...detail, instance: { ...detail.instance, failure: null } });
    render(<MonitoringDetailWorkspace agentId="instance-1" />);
    await screen.findByText(failure.summary);
    expect(screen.queryByRole("alert", { name: "Failure explanation" })).not.toBeInTheDocument();
    expect(screen.getByText(failure.summary)).toBeVisible();
  });
});

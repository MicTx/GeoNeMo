// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi, afterEach } from "vitest";
import type { AgentInstance } from "@/lib/agents-api";
import { MonitoringWorkspace } from "./MonitoringWorkspace";
const push = vi.fn();
vi.mock("./TraceExplorer", () => ({ TraceExplorer: () => null }));
const instance = { id: "instance-1", name: "North investigator", agent_id: "agent-1", definition_name: "Imagery guide", collections: ["north"], project_id: "project", status: "working", swarm_name: "Coast", specialization: {}, resources: { available: false, reason: "not_sampled" }, active_run: { id: "run-1", status: "running" }, last_activity: null } as AgentInstance;
vi.mock("next/navigation", () => ({ useRouter: () => ({ push }), useSearchParams: () => new URLSearchParams() }));
vi.mock("@tanstack/react-query", () => ({ useQuery: () => ({ data: { items: [instance, { ...instance, id: "instance-2", failure: null, name: "South investigator", status: "idle", active_run: null, swarm_name: null, last_activity: { run_id: "old-run", summary: "Previous task activity", name: "old tool" } }], total: 2 }, error: null, isPending: false, isFetching: false, refetch: vi.fn() }) }));
describe("Agent monitoring fleet", () => {
  afterEach(() => { instance.status = "working"; instance.failure = null; instance.active_run = { id: "run-1", status: "running" } as AgentInstance["active_run"]; });
  it("shows the failure reason for an idle container whose latest task failed", () => {
    instance.status = "idle";
    instance.active_run = null;
    instance.failure = { code: "collection_scope_required", stage: "startup", summary: "No imagery collection was selected.", recovery: "Launch with a collection.", run_id: "failed-run" };
    render(<MonitoringWorkspace />);
    expect(screen.getByText("Latest task failed")).toBeVisible();
    expect(screen.getByText("No imagery collection was selected.")).toBeVisible();
  });
  it("shows an attention state even while the previous model run is still active", () => {
    instance.status = "needs_attention";
    render(<MonitoringWorkspace />);
    expect(screen.getByText("needs_attention")).toHaveClass("text-red-300");
    expect(screen.getByText("Needs attention; inspect task details")).toBeVisible();
    expect(screen.queryByText("Preparing agent")).not.toBeInTheDocument();
  });
  it("shows distinct instances of one definition with status bubbles and accessible links", () => {
    render(<MonitoringWorkspace />);
    expect(screen.getByRole("link", { name: "View history for North investigator" })).toHaveAttribute("href", "/agents/monitoring/instance-1");
    expect(screen.getByRole("link", { name: "View history for South investigator" })).toHaveAttribute("href", "/agents/monitoring/instance-2");
    expect(screen.getByText("working")).toHaveClass("rounded-full");
    expect(screen.getByText("idle")).toBeVisible();
    expect(screen.getByText("Available for follow-up")).toBeVisible();
    expect(screen.queryByText("Previous task activity")).not.toBeInTheDocument();
    fireEvent.click(screen.getByTestId("agent-row-instance-1"));
    expect(push).toHaveBeenLastCalledWith("/agents/monitoring/instance-1");
    expect(screen.queryByRole("button", { name: /Launch|Stop|Submit/ })).not.toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("Group by"), { target: { value: "swarm" } });
    expect(screen.getByRole("heading", { name: "Coast 1" })).toBeVisible();
    expect(screen.getByRole("heading", { name: "Ungrouped 1" })).toBeVisible();
  });
});

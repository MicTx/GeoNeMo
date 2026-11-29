// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { agentsApi } from "@/lib/agents-api";
import { TOOLKIT_CAPABILITIES } from "@/lib/capability-fixtures";
import { withCapabilities } from "@/test-utils";
import { ExecutionMonitor } from "./ExecutionMonitor";

vi.mock("@/lib/agents-api", () => ({ agentsApi: { executionTasks: vi.fn(), controlExecution: vi.fn(), stopInstance: vi.fn() } }));
afterEach(() => vi.resetAllMocks());

it("shows generic waits and outputs, and resumes a paused execution", async () => {
  vi.mocked(agentsApi.executionTasks).mockResolvedValue({ total: 1, paused: true, items: [{
    id: "task", instance_id: "instance", activation_id: "activation", key: "audit",
    input: "Audit", checkpoint: {}, status: "waiting", dependencies: [{ kind: "operation", id: "owned-operation" }],
    attempts: 1, lease_epoch: 1, receipts: [], outputs: [{ label: "Audit report", path: "/gkb/audit" }],
    created_at: "2026-10-10T00:00:00Z", updated_at: "2026-10-10T00:00:00Z",
  }] });
  render(<ExecutionMonitor instanceId="instance" canControl />, { wrapper: withCapabilities() });
  expect(await screen.findByText("Waiting for operation")).toBeVisible();
  expect(screen.getByRole("link", { name: "Audit report" })).toHaveAttribute("href", "/gkb/audit");
  fireEvent.click(screen.getByRole("button", { name: "Resume" }));
  await waitFor(() => expect(agentsApi.controlExecution).toHaveBeenCalledWith("instance", "resume"));
});

it("shows an output's label without a link when the deployment does not serve its page", async () => {
  vi.mocked(agentsApi.executionTasks).mockResolvedValue({ total: 1, paused: false, items: [{
    id: "task", instance_id: "instance", activation_id: "activation", key: "survey",
    input: "Survey", checkpoint: {}, status: "complete", dependencies: [],
    attempts: 1, lease_epoch: 1, receipts: [],
    outputs: [{ label: "Vessel report", path: "/vessel-reports/coast/run-1/report.html" }, { label: "Finding", path: "/gkb/finding" }],
    created_at: "2026-10-10T00:00:00Z", updated_at: "2026-10-10T00:00:00Z",
  }] });
  render(<ExecutionMonitor instanceId="instance" canControl={false} />, {
    wrapper: withCapabilities([...TOOLKIT_CAPABILITIES, "agent_service", "telemetry"]),
  });
  expect(await screen.findByText("Vessel report")).toBeVisible();
  expect(screen.queryByRole("link", { name: "Vessel report" })).not.toBeInTheDocument();
  expect(screen.getByRole("link", { name: "Finding" })).toHaveAttribute("href", "/gkb/finding");
});

it("keeps owner controls unavailable to viewers", async () => {
  vi.mocked(agentsApi.executionTasks).mockResolvedValue({ total: 0, paused: false, items: [] });
  render(<ExecutionMonitor instanceId="instance" canControl={false} />);
  await screen.findByText("0 tasks");
  expect(screen.queryByRole("button", { name: "Pause" })).not.toBeInTheDocument();
  expect(screen.queryByRole("button", { name: "Retry failed tasks" })).not.toBeInTheDocument();
});

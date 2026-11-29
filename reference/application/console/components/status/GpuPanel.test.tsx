// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { fireEvent, render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { GpuPanel } from "./GpuPanel";
import { gpuApi, type GpuStatus } from "@/lib/gpu-api";
import { ALL_CAPABILITIES, TOOLKIT_CAPABILITIES } from "@/lib/capability-fixtures";
import { withCapabilities } from "@/test-utils";

vi.mock("@/lib/gpu-api", () => ({ gpuApi: { status: vi.fn(), setEnabled: vi.fn() } }));

function status(): GpuStatus {
  const at = Date.now() / 1000;
  return { revision: 1, applied_revision: 1, observed_at: at, can_manage: true, history: [], gpus: [
    { uuid: "GPU-one", index: 1, model: "H100 NVL", selected: true, enabled: true, present: true,
      reserved: true, state: "enabled", sampled_at: at, memory_total_bytes: 96 * 1073741824,
      memory_used_bytes: 2 * 1073741824, utilization_percent: 35, temperature_celsius: 50,
      owners: [{ id: "clay", name: "clay", kind: "embedding_model", model: "clay-v1.5", gpu_process_observed: true }],
      requests: [{ id: "inference", uuid: "GPU-one", started_at: at, metadata: { kind: "embedding", model: "clay-v1.5", agent_id: "agent-one" } }] },
    { uuid: "GPU-seven", index: 7, model: "H100 NVL", selected: false, enabled: false, present: true,
      reserved: false, state: "disabled", sampled_at: null, memory_total_bytes: 96 * 1073741824,
      owners: [{ id: "ci", name: "CI runner", kind: "external", gpu_process_observed: true }], requests: [] },
  ] };
}

beforeEach(() => {
  vi.resetAllMocks();
  vi.mocked(gpuApi.status).mockResolvedValue(status());
});

describe("GPU panel", () => {
  it("shows fresh measurements, owners and launch boundaries", async () => {
    render(<GpuPanel />, { wrapper: withCapabilities() });
    await screen.findByText("35%");
    expect(screen.getByText("2.0 GiB / 96.0 GiB")).toBeVisible();
    expect(screen.getByText("External · CI runner")).toBeVisible();
    expect(screen.getByRole("switch", { name: "Allow new work on GPU 7" })).toBeDisabled();
    fireEvent.click(screen.getAllByText("Activity and device details")[0]);
    expect(screen.getByRole("link", { name: "Agent agent-on" })).toHaveAttribute("href", "/agents/monitoring/agent-one");
  });

  it.each([
    ["has neither the agent service nor telemetry", TOOLKIT_CAPABILITIES],
    ["lacks telemetry", ALL_CAPABILITIES.filter((name) => name !== "telemetry")],
    ["lacks the agent service", ALL_CAPABILITIES.filter((name) => name !== "agent_service")],
  ])("names the agent without a link when the deployment %s", async (_, capabilities) => {
    render(<GpuPanel />, { wrapper: withCapabilities(capabilities) });
    await screen.findByText("35%");
    fireEvent.click(screen.getAllByText("Activity and device details")[0]);
    expect(screen.getByText("Agent agent-on")).toBeVisible();
    expect(screen.queryByRole("link", { name: "Agent agent-on" })).not.toBeInTheDocument();
  });

  it("keeps controls pending until applied and refreshes draining state", async () => {
    let apply!: (value: { revision: number; applied_revision: number }) => void;
    vi.mocked(gpuApi.setEnabled).mockReturnValue(new Promise((resolve) => { apply = resolve; }));
    const next = status();
    next.revision = next.applied_revision = 2;
    next.gpus[0].enabled = false;
    next.gpus[0].state = "draining";
    render(<GpuPanel />);
    const toggle = await screen.findByRole("switch", { name: "Allow new work on GPU 1" });
    fireEvent.click(toggle);
    expect(gpuApi.setEnabled).toHaveBeenCalledWith("GPU-one", false, 1);
    expect(toggle).toBeDisabled();
    expect(toggle).toHaveTextContent("Applying…");
    vi.mocked(gpuApi.status).mockResolvedValue(next);
    apply({ revision: 2, applied_revision: 2 });
    await screen.findByText("Draining — no new work");
    expect(toggle).toHaveAttribute("aria-checked", "false");
  });

  it("keeps prior observations but disables controls after refresh failure", async () => {
    render(<GpuPanel />);
    await screen.findByText("35%");
    vi.mocked(gpuApi.status).mockRejectedValue(new Error("GPU policy unavailable"));
    fireEvent.click(screen.getByRole("button", { name: "Refresh GPUs" }));
    await screen.findByText(/Controls are unavailable/);
    expect(screen.getByRole("switch", { name: "Allow new work on GPU 1" })).toBeDisabled();
    expect(screen.queryByText("35%")).not.toBeInTheDocument();
  });

  it("reports conflicts without optimistic changes", async () => {
    vi.mocked(gpuApi.setEnabled).mockRejectedValue(new Error("GPU policy changed; refresh before editing"));
    render(<GpuPanel />);
    const toggle = await screen.findByRole("switch", { name: "Allow new work on GPU 1" });
    fireEvent.click(toggle);
    await screen.findByText(/GPU policy changed/);
    expect(toggle).toHaveAttribute("aria-checked", "true");
    expect(toggle).toBeDisabled();
  });

  it("keeps ordinary users read-only and stale metrics unavailable", async () => {
    const snapshot = status();
    snapshot.can_manage = false;
    snapshot.gpus[0].sampled_at = Date.now() / 1000 - 30;
    vi.mocked(gpuApi.status).mockResolvedValue(snapshot);
    render(<GpuPanel />);
    await screen.findByText(/require an authorized operator/);
    expect(screen.getByRole("switch", { name: "Allow new work on GPU 1" })).toBeDisabled();
    expect(screen.queryByText("35%")).not.toBeInTheDocument();
  });
});

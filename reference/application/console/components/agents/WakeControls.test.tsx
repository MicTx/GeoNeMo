// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { WakeControls } from "./WakeControls";
import { agentsApi, type AgentInstance } from "@/lib/agents-api";

vi.mock("@/lib/agents-api", () => ({ agentsApi: { wakeInstance: vi.fn(), setWakePolicy: vi.fn(), wakeHistory: vi.fn() } }));
const instance = { id: "sleeping-agent", status: "sleeping", event_wakes_available: true, can_control: true, specialization: { allowed_tools: ["gkb_read"] }, wake_policy: { catalog_changes: true, gkb_project_changes: false, debounce_seconds: 60 }, sleeping_since: "2026-10-07T00:00:00Z" } as unknown as AgentInstance;

describe("Sleeping agent controls", () => {
  it("shows sleeping triggers and retains a manual-wake retry key", async () => {
    vi.mocked(agentsApi.wakeInstance).mockRejectedValueOnce(new Error("Try again")).mockResolvedValue(instance);
    const reload = vi.fn().mockResolvedValue(undefined);
    render(<WakeControls instance={instance} reload={reload} />);
    expect(screen.getByText(/Sleeping since/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Wake now" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Try again");
    const key = vi.mocked(agentsApi.wakeInstance).mock.calls[0][1];
    fireEvent.click(screen.getByRole("button", { name: "Wake now" }));
    await vi.waitFor(() => expect(reload).toHaveBeenCalled());
    expect(vi.mocked(agentsApi.wakeInstance).mock.calls[1]).toEqual([instance.id, key]);
  });
  it("keeps wake and policy controls owner-only", () => {
    render(<WakeControls instance={{ ...instance, can_control: false }} reload={vi.fn()} />);
    expect(screen.queryByRole("button", { name: "Wake now" })).not.toBeInTheDocument();
    expect(screen.queryByRole("checkbox")).not.toBeInTheDocument();
  });
  it("cannot enable GKB without the role's read capability", () => {
    render(<WakeControls instance={{ ...instance, specialization: { allowed_tools: [] } }} reload={vi.fn()} />);
    expect(screen.getByRole("checkbox", { name: "GKB project changes" })).toBeDisabled();
  });
});

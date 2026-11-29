// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { withCapabilities } from "@/test-utils";
import { AgentSurfaceNav, MetricValue, TinyChart } from "./AgentSurfaceNav";

describe("agent surface navigation", () => {
  it("exposes all three focused surfaces and the current page", () => {
    render(<AgentSurfaceNav active="monitoring" />, { wrapper: withCapabilities() });
    expect(screen.getByRole("navigation", { name: "Agent surfaces" })).toBeVisible();
    expect(screen.getByRole("link", { name: /Definitions/ })).toHaveAttribute("href", "/agents/definitions");
    expect(screen.getByRole("link", { name: /Monitoring/ })).toHaveAttribute("aria-current", "page");
    expect(screen.getByRole("link", { name: /Chat/ })).toHaveAttribute("href", "/agents/chat");
  });

  it("leaves out Monitoring when the deployment has no monitoring part", () => {
    render(<AgentSurfaceNav active="definitions" />, { wrapper: withCapabilities(["agent_service"]) });
    expect(screen.getByRole("link", { name: /Definitions/ })).toHaveAttribute("aria-current", "page");
    expect(screen.getByRole("link", { name: /Chat/ })).toBeVisible();
    expect(screen.queryByRole("link", { name: /Monitoring/ })).not.toBeInTheDocument();
  });

  it("distinguishes unavailable metrics from measured zero", () => {
    const { rerender } = render(<MetricValue value={null} />);
    expect(screen.getByText("Unavailable")).toBeVisible();
    rerender(<MetricValue value={0} suffix="%" />);
    expect(screen.getByText("0%")).toBeVisible();
  });

  it("gives charts an accessible summary", () => {
    render(<TinyChart label="GPU utilization" values={[0, 25, 50]} />);
    expect(screen.getByRole("img", { name: "GPU utilization, 3 samples" })).toBeVisible();
  });
});

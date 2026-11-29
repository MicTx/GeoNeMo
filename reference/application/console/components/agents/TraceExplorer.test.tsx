// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { TraceExplorer } from "./TraceExplorer";
const replace = vi.fn();
vi.mock("next/navigation", () => ({ useRouter: () => ({ replace }), usePathname: () => "/agents/monitoring", useSearchParams: () => new URLSearchParams("agent_id=definition-A") }));
vi.mock("@tanstack/react-query", () => ({ useQuery: ({ queryKey }: { queryKey: string[] }) => queryKey[0] === "agent-definitions" ? { data: { items: [{ id: "definition-A", name: "Coast observer" }] } } : { data: { items: [{ run_id: "run-A", status: "succeeded", created_at: "2026-10-10T00:00:00Z", context: { agent_id: "definition-A", agent_instance_id: "instance-A", release_id: "release-A", conversation_id: "conversation-A" }, relations: [{ workflow_execution_id: "shared-A" }], phoenix_url: null }], total: 1 }, isPending: false } }));
describe("Agent execution navigation", () => {
  it("keeps durable history during a Phoenix outage and links instance and shared work scopes", () => {
    render(<TraceExplorer />);
    expect(screen.getByText("1 executions in selected scope")).toBeVisible();
    expect(screen.getByRole("link", { name: "instance-A" })).toHaveAttribute("href", "/agents/monitoring/instance-A");
    expect(screen.getByRole("link", { name: "shared-A" })).toHaveAttribute("href", "/agents/monitoring?workflow_execution_id=shared-A");
    expect(screen.getByText("Unavailable")).toBeVisible();
    fireEvent.click(screen.getByRole("button", { name: "conversation-A" }));
    expect(replace).toHaveBeenLastCalledWith("/agents/monitoring?agent_id=definition-A&conversation_id=conversation-A", { scroll: false });
    fireEvent.change(screen.getByLabelText("Instance ID"), { target: { value: "instance-A" } });
    expect(replace).toHaveBeenLastCalledWith("/agents/monitoring?agent_id=definition-A&agent_instance_id=instance-A", { scroll: false });
  });
});

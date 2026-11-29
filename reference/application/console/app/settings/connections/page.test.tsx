// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { inferenceRequest } from "@/lib/inference-api";
import ConnectionsPage from "./page";

vi.mock("@/lib/inference-api", () => ({ inferenceRequest: vi.fn() }));
describe("Private gateway connections", () => {
  beforeEach(() => {
    vi.mocked(inferenceRequest).mockReset();
    vi.mocked(inferenceRequest).mockImplementation(async (path) => path === "inference-gateways" ? { items: [{ id: "nvidia-build", name: "NVIDIA Build" }] } : { items: [] });
  });
  it("submits a private gateway with the user's key and clears the password", async () => {
    render(<ConnectionsPage />);
    await screen.findByRole("option", { name: "NVIDIA Build" });
    fireEvent.change(screen.getByLabelText("Gateway"), { target: { value: "custom" } });
    fireEvent.change(screen.getByLabelText("Gateway base URL", { exact: false }), { target: { value: "https://user-gateway.example/v1" } });
    fireEvent.change(screen.getByLabelText("API key"), { target: { value: "private-test-key" } });
    fireEvent.click(screen.getByLabelText("This gateway supports model discovery"));
    fireEvent.click(screen.getByRole("button", { name: "Add connection" }));
    await waitFor(() => expect(inferenceRequest).toHaveBeenCalledWith("inference-connections", {
      name: "My connection", api_key: "private-test-key", custom_gateway: {
        name: "My connection", base_url: "https://user-gateway.example/v1", protocol: "openai-compatible", authentication: "bearer", models_path: null,
      },
    }));
    await waitFor(() => expect(screen.getByLabelText("API key")).toHaveValue(""));
    expect(screen.queryByText("private-test-key")).not.toBeInTheDocument();
  });
});

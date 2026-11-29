// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import TelemetryPage from "./page";
import { statusTelemetryApi as api } from "@/lib/status-telemetry-api";
import { withCapabilities } from "@/test-utils";

vi.mock("@/lib/status-telemetry-api", () => ({
  statusTelemetryApi: {
    getLogs: vi.fn(),
    getLog: vi.fn(),
    getDiscovery: vi.fn(),
  },
}));

const summary = {
  id: "err_123",
  timestamp: "2026-01-01T00:00:00Z",
  severity: "error" as const,
  component: "provider",
  operation: "complete",
  project_id: "test-project",
  request_id: "req_1",
  run_id: "run_1",
  session_id: "session_1",
  service_id: "geonemo-services",
  job_id: null,
  trace_id: "trace_1",
  span_id: "span_1",
  exception_type: "RuntimeError",
  message: "outer failure",
};

describe("Telemetry page", () => {
  beforeEach(() => {
    window.history.replaceState({}, "", "/telemetry");
    vi.mocked(api.getLogs).mockResolvedValue([summary]);
    vi.mocked(api.getLog).mockResolvedValue({
      ...summary,
      causal_chain: [
        { exception_type: "RuntimeError", module: "builtins", message: "outer failure" },
        { exception_type: "ValueError", module: "builtins", message: "root cause" },
      ],
      stack_trace: "Traceback: root cause",
    });
    vi.mocked(api.getDiscovery).mockResolvedValue({
      server_version: "1.0.0",
      api_version: "v1",
      server_identity: "server-a",
      environment: "production",
      environment_label: "Production",
      trusted_network: true,
      endpoints: { phoenix: "https://phoenix.example.test" },
      capabilities: [],
    });
  });

  it("filters records and expands causal diagnostics", async () => {
    render(<TelemetryPage />, { wrapper: withCapabilities() });
    expect(await screen.findByText("outer failure")).toBeInTheDocument();

    fireEvent.change(screen.getByLabelText("Component"), { target: { value: "provider" } });
    await waitFor(() =>
      expect(api.getLogs).toHaveBeenLastCalledWith(
        expect.objectContaining({ component: "provider" }),
      ),
    );

    fireEvent.click(screen.getByText("outer failure"));
    expect(await screen.findByText("root cause")).toBeInTheDocument();
    expect(screen.getByText("Stack trace")).toBeInTheDocument();
    expect(screen.getByText("Run: run_1")).toBeInTheDocument();
    expect(screen.getByText("Session: session_1")).toBeInTheDocument();
    expect(screen.queryByRole("link", { name: "run_1" })).not.toBeInTheDocument();
    expect(screen.getByRole("link", { name: "View service status" })).toHaveAttribute(
      "href",
      expect.stringContaining("/status?service_id=geonemo-services-api"),
    );
    expect(screen.getByRole("link", { name: "Open trace in Phoenix" })).toHaveAttribute(
      "href",
      "https://phoenix.example.test/trace/trace_1",
    );
  });

  it("names the service without a Status link when the deployment has no status page", async () => {
    render(<TelemetryPage />, { wrapper: withCapabilities(["telemetry"]) });
    fireEvent.click(await screen.findByText("outer failure"));
    expect(await screen.findByText("Service: geonemo-services")).toBeInTheDocument();
    expect(screen.queryByRole("link", { name: "View service status" })).not.toBeInTheDocument();
  });

  it("omits a Status link for an unmonitored producer", async () => {
    vi.mocked(api.getLogs).mockResolvedValueOnce([{ ...summary, service_id: "agent-host" }]);
    vi.mocked(api.getLog).mockResolvedValueOnce({
      ...summary,
      service_id: "agent-host",
      causal_chain: [],
      stack_trace: "",
    });

    render(<TelemetryPage />);
    fireEvent.click(await screen.findByText("outer failure"));
    await waitFor(() => expect(api.getLog).toHaveBeenCalled());
    expect(screen.queryByRole("link", { name: "View service status" })).not.toBeInTheDocument();
  });

  it("loads service and time filters from a Status deep link", async () => {
    window.history.replaceState(
      {},
      "",
      "/telemetry?service_id=harness-api&from=2026-01-01T00%3A00%3A00Z&to=2026-01-02T00%3A00%3A00Z",
    );
    render(<TelemetryPage />);
    await waitFor(() =>
      expect(api.getLogs).toHaveBeenLastCalledWith(
        expect.objectContaining({
          service_id: "harness-api",
          from: "2026-01-01T00:00:00Z",
          to: "2026-01-02T00:00:00Z",
        }),
      ),
    );
  });

  it("keeps the auto-refresh interval stable when a row is selected", async () => {
    const setIntervalSpy = vi.spyOn(window, "setInterval");
    render(<TelemetryPage />);
    await screen.findByText("outer failure");

    fireEvent.change(screen.getByLabelText("Auto refresh"), { target: { value: "5" } });
    await waitFor(() =>
      expect(setIntervalSpy.mock.calls.filter(([, delay]) => delay === 5000)).toHaveLength(1),
    );

    fireEvent.click(screen.getByText("outer failure"));
    expect(await screen.findByText("root cause")).toBeInTheDocument();
    expect(setIntervalSpy.mock.calls.filter(([, delay]) => delay === 5000)).toHaveLength(1);
  });

  it("shows API failures without discarding the current view", async () => {
    vi.mocked(api.getLogs).mockRejectedValueOnce(new Error("API offline"));
    render(<TelemetryPage />);
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Could not load diagnostic records",
    );
  });
});

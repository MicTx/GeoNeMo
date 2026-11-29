// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import StatusPage from "./page";
import { statusTelemetryApi as api } from "@/lib/status-telemetry-api";
import type { StatusServiceHistory, StatusSummary } from "@/lib/types";
import { withCapabilities } from "@/test-utils";

vi.mock("@/lib/status-telemetry-api", () => ({
  statusTelemetryApi: {
    getConsoleCacheNamespace: vi.fn(),
    getStatusSummary: vi.fn(),
    getStatusHistory: vi.fn(),
    getStatusIncidents: vi.fn(),
  },
}));

const summary: StatusSummary = {
  window: "24h",
  generated_at: "2026-07-30T12:00:00Z",
  monitor: { state: "ready", last_cycle_at: "2026-07-30T11:59:00Z", stale: false },
  environment_state: "degraded",
  coverage: 0.95,
  availability: 0.99,
  store_available: true,
  proportions: { ready: 0.94, degraded: 0.01, failed: 0, unknown: 0.05, disabled: 0 },
  containers: [
    {
      container_id: "harness-api",
      display_name: "Harness API",
      state: "degraded",
      required: true,
      services: [
        {
          service_id: "harness-api",
          display_name: "API readiness",
          container_id: "harness-api",
          container_name: "Harness API",
          state: "degraded",
          required: true,
          enabled: true,
          observed_at: "2026-07-30T11:59:00Z",
          latency_ms: 23,
          detail: "Embedding retrieval is unavailable",
          probe_kind: "http",
          logs_service_id: "harness-api",
          coverage: 0.95,
          availability: 0.99,
          proportions: { ready: 0.94, degraded: 0.01, failed: 0, unknown: 0.05, disabled: 0 },
        },
      ],
    },
  ],
};

const history: StatusServiceHistory = {
  service_id: "harness-api",
  display_name: "API readiness",
  window: "24h",
  generated_at: summary.generated_at,
  coverage: 0.95,
  availability: 0.99,
  proportions: summary.proportions,
  timeline: [
    {
      start: "2026-07-30T11:00:00Z",
      end: "2026-07-30T12:00:00Z",
      state: "degraded",
    },
  ],
  incidents: [],
  events: [],
};

describe("Status page", () => {
  beforeEach(() => {
    window.history.replaceState({}, "", "/status");
    sessionStorage.clear();
    vi.mocked(api.getConsoleCacheNamespace).mockResolvedValue(
      "geonemo-services:production:server-a",
    );
    vi.mocked(api.getStatusSummary).mockResolvedValue(summary);
    vi.mocked(api.getStatusHistory).mockResolvedValue(history);
    vi.mocked(api.getStatusIncidents).mockResolvedValue({
      items: [
        {
          incident_id: "inc-1",
          service_id: "harness-api",
          opened_at: "2026-07-30T11:00:00Z",
          detected_at: "2026-07-30T11:02:00Z",
          recovered_at: null,
          current_state: "degraded",
          worst_state: "degraded",
          status: "open",
        },
      ],
      limit: 20,
      offset: 0,
      total: 1,
    });
  });

  it("renders container health, history, incidents, and diagnostic links", async () => {
    render(<StatusPage />, { wrapper: withCapabilities() });

    expect(await screen.findByText("Harness API")).toBeInTheDocument();
    expect(
      screen.getByRole("button", { name: "API readiness: degraded" }),
    ).toBeInTheDocument();
    expect(screen.getByText("99%")).toBeInTheDocument();
    expect(await screen.findByLabelText("harness-api health timeline")).toBeInTheDocument();
    expect(screen.getByText("Embedding retrieval is unavailable")).toBeInTheDocument();
    expect(screen.getByText("Opened", { exact: false })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "View related telemetry" })).toHaveAttribute(
      "href",
      expect.stringContaining("/telemetry?service_id=harness-api"),
    );
  });

  it("stacks service groups in two independent columns and keeps group checks vertical", async () => {
    const service = summary.containers[0].services[0];
    vi.mocked(api.getStatusSummary).mockResolvedValueOnce({
      ...summary,
      containers: [
        {
          ...summary.containers[0],
          container_id: "frontend",
          display_name: "Web frontend",
          services: [
            {
              ...service,
              service_id: "frontend",
              display_name: "Web frontend",
              container_id: "frontend",
              container_name: "Web frontend",
            },
          ],
        },
        {
          ...summary.containers[0],
          services: [
            { ...service, service_id: "harness-api-live", display_name: "API liveness" },
            { ...service, service_id: "harness-api-ready", display_name: "API readiness" },
          ],
        },
        {
          ...summary.containers[0],
          container_id: "embedding-retrieval",
          display_name: "Embedding retrieval",
          services: [
            {
              ...service,
              service_id: "embedding-retrieval",
              display_name: "Embedding retrieval",
              container_id: "embedding-retrieval",
              container_name: "Embedding retrieval",
            },
          ],
        },
      ],
    });

    render(<StatusPage />);

    const leftColumn = await screen.findByTestId("service-column-0");
    const rightColumn = screen.getByTestId("service-column-1");
    expect(within(leftColumn).getByTestId("service-group-frontend")).toBeInTheDocument();
    expect(within(leftColumn).getByTestId("service-group-embedding-retrieval")).toBeInTheDocument();
    const apiGroup = within(rightColumn).getByTestId("service-group-harness-api");
    expect(within(apiGroup).getAllByRole("button")).toHaveLength(2);
  });

  it("requests a new summary and history when the window changes", async () => {
    render(<StatusPage />);
    await screen.findByText("Harness API");
    fireEvent.click(screen.getByRole("button", { name: "7d" }));
    await waitFor(() => expect(api.getStatusSummary).toHaveBeenCalledWith("7d"));
    await waitFor(() => expect(api.getStatusHistory).toHaveBeenCalledWith("harness-api", "7d"));
  });

  it("preserves a validated Telemetry investigation range in return links", async () => {
    window.history.replaceState(
      {},
      "",
      "/status?service_id=harness-api&from=2026-07-30T10%3A00%3A00Z&to=2026-07-30T11%3A00%3A00Z",
    );
    render(<StatusPage />, { wrapper: withCapabilities() });
    const link = await screen.findByRole("link", { name: "View related telemetry" });
    expect(link).toHaveAttribute(
      "href",
      "/telemetry?service_id=harness-api&from=2026-07-30T10%3A00%3A00.000Z&to=2026-07-30T11%3A00%3A00.000Z",
    );
  });

  it("omits the Telemetry link when the deployment has no monitoring part", async () => {
    render(<StatusPage />, { wrapper: withCapabilities(["status"]) });
    expect(await screen.findByText("Harness API")).toBeInTheDocument();
    expect(screen.queryByRole("link", { name: "View related telemetry" })).not.toBeInTheDocument();
  });

  it("omits a Telemetry link when the catalog has no reliable correlation", async () => {
    vi.mocked(api.getStatusSummary).mockResolvedValueOnce({
      ...summary,
      containers: [
        {
          ...summary.containers[0],
          services: [{ ...summary.containers[0].services[0], logs_service_id: null }],
        },
      ],
    });

    render(<StatusPage />);
    expect(await screen.findByText("Harness API")).toBeInTheDocument();
    expect(screen.queryByRole("link", { name: "View related telemetry" })).not.toBeInTheDocument();
  });

  it("restores a saved view and labels it stale when live status fails", async () => {
    sessionStorage.setItem(
      "geonemo-services:production:server-a:status-summary:v1:24h",
      JSON.stringify({
        version: 1,
        cached_at: "2026-07-30T11:45:00Z",
        summary,
      }),
    );
    vi.mocked(api.getStatusSummary).mockRejectedValue(new Error("monitor offline"));

    render(<StatusPage />);

    expect(await screen.findByText("Harness API")).toBeInTheDocument();
    expect(await screen.findByRole("alert")).toHaveTextContent("Live status is unavailable");
    expect(screen.getByRole("alert")).toHaveTextContent("it is not current");
  });
});

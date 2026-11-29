// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { beforeEach, describe, expect, it, vi } from "vitest";
import type { Status, StatusHistory } from "@/lib/types";

const apiMock = vi.hoisted(() => vi.fn());

vi.mock("@/lib/api", () => ({ api: apiMock }));

import {
  adaptStatusHistory,
  adaptStatusSummary,
  statusTelemetryApi,
} from "@/lib/status-telemetry-api";

const rawStatus: Status = {
  status: "degraded",
  generated_at: "2026-08-18T12:00:00Z",
  window: "24h",
  monitor_stale: false,
  last_cycle_at: "2026-08-18T11:59:00Z",
  services: [
    {
      service_id: "telemetry-postgres",
      display_name: "Telemetry Postgres",
      state: "ready",
      required: true,
      enabled: true,
      detail: "ready",
      coverage: 1,
      availability: 1,
      proportions: { ready: 1 },
    },
    {
      service_id: "gkb-postgres",
      display_name: "GKB Postgres",
      state: "degraded",
      required: true,
      enabled: true,
      detail: "degraded",
      coverage: 0.5,
      availability: 0,
      proportions: { failed: 0.5, unknown: 0.5 },
    },
    {
      service_id: "gkb-maintenance",
      display_name: "GKB Maintenance",
      state: "disabled",
      required: false,
      enabled: false,
      detail: "disabled",
      coverage: 0,
      availability: null,
      proportions: { disabled: 1 },
    },
  ],
};

describe("status and telemetry compatibility API", () => {
  beforeEach(() => {
    apiMock.mockReset();
    localStorage.clear();
    vi.stubGlobal("fetch", vi.fn().mockImplementation(async () =>
      new Response(JSON.stringify({ environment: "production" }), {
        status: 200,
        headers: { "content-type": "application/json" },
      }),
    ));
  });

  it("preserves authoritative window statistics and declarative service groups", () => {
    const summary = adaptStatusSummary(rawStatus);

    expect(summary.coverage).toBe(0.75);
    expect(summary.availability).toBeCloseTo(2 / 3);
    expect(summary.proportions).toEqual({
      ready: 1 / 3,
      degraded: 0,
      failed: 1 / 6,
      unknown: 1 / 6,
      disabled: 1 / 3,
    });
    const postgres = summary.containers.find((container) => container.container_id === "postgres");
    expect(postgres?.services.map((service) => service.service_id)).toEqual([
      "telemetry-postgres",
      "gkb-postgres",
    ]);
    expect(postgres?.state).toBe("degraded");
  });

  it("uses the server-computed timeline instead of extending observations client-side", () => {
    const raw: StatusHistory = {
      service_id: "embedding-retrieval",
      window_start: "2026-08-18T11:00:00Z",
      window_end: "2026-08-18T12:00:00Z",
      coverage: 1 / 60,
      availability: 1,
      proportions: { ready: 1 / 60, unknown: 59 / 60 },
      timeline: [
        { start: "2026-08-18T11:00:00Z", end: "2026-08-18T11:01:00Z", state: "ready" },
        { start: "2026-08-18T11:01:00Z", end: "2026-08-18T12:00:00Z", state: "unknown" },
      ],
      items: [{ service_id: "embedding-retrieval", state: "ready", observed_at: "2026-08-18T11:00:00Z", latency_ms: 1, detail: "ready" }],
      total: 1,
      limit: 500,
      offset: 0,
    };

    const history = adaptStatusHistory(raw, "24h", []);
    expect(history.coverage).toBe(1 / 60);
    expect(history.timeline).toEqual(raw.timeline);
    expect(history.generated_at).toBe(raw.window_end);
  });

  it("falls back to the last validated server identity when discovery is unavailable", async () => {
    apiMock.mockResolvedValueOnce({ server_identity: "server-a" });
    await expect(statusTelemetryApi.getConsoleCacheNamespace()).resolves.toBe(
      "geonemo-services:production:server-a",
    );

    apiMock.mockRejectedValueOnce(new Error("services unavailable"));
    await expect(statusTelemetryApi.getConsoleCacheNamespace()).resolves.toBe(
      "geonemo-services:production:server-a",
    );
  });
});

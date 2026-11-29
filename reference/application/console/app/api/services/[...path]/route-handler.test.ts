// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { NextRequest } from "next/server";
import { GET, POST, PUT, PATCH } from "./route";

const originalEnvironment = { ...process.env };
const context = (path: string) => ({ params: Promise.resolve({ path: path.split("/") }) });

describe("trusted-network Console BFF", () => {
  beforeEach(() => {
    process.env = { ...originalEnvironment };
    process.env.GEONEMO_SERVICES_API_URL = "http://services.test:8000";
    vi.restoreAllMocks();
  });

  afterEach(() => {
    process.env = { ...originalEnvironment };
    vi.restoreAllMocks();
  });

  it.each(["v1/agent-traces", "v1/agent-traces/run-1/relations"])("forwards trace history scope and credentials for %s", async (path) => {
    const result = { items: [], total: 0 };
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValue(Response.json(result));
    const query = "?agent_id=definition-1&agent_instance_id=instance-1&limit=25&offset=25";
    const response = await GET(new NextRequest(`http://console.test/api/services/${path}${query}`, {
      headers: { cookie: "geonemo_session=offline-fixture" },
    }), context(path));
    expect(response.status).toBe(200);
    expect(await response.json()).toEqual(result);
    expect(response.headers.get("cache-control")).toBe("no-store");
    expect(String(fetchMock.mock.calls[0][0])).toBe(`http://services.test:8000/${path}${query}`);
    expect(new Headers(fetchMock.mock.calls[0][1]?.headers).get("cookie")).toBe("geonemo_session=offline-fixture");
  });

  it.each([
    ["map-page", { project_id: "coast", viewport_boxes: [[-180, -90, 180, 90]], limit: 100, cursor: "next-page" }],
    ["timeline-overview", { project_id: "coast", range_from: "2026-10-01T00:00:00Z", range_before: "2026-10-02T00:00:00Z", bucket_count: 200 }],
  ])("forwards the %s search body and caller credentials to Services", async (route, payload) => {
    const result = { access_path: "postgres_projection", warnings: [] };
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValue(
      Response.json(result),
    );
    const body = JSON.stringify(payload);
    const path = `v1/gkb/${route}`;
    const response = await POST(new NextRequest(`http://console.test/api/services/${path}`, {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-GeoNemo-Project-ID": "coast", cookie: "geonemo_session=offline-fixture" },
      body,
    }), context(path));

    expect(response.status).toBe(200);
    expect(await response.json()).toEqual(result);
    expect(response.headers.get("cache-control")).toBe("no-store");
    expect(fetchMock).toHaveBeenCalledOnce();
    const [url, upstream] = fetchMock.mock.calls[0];
    expect(String(url)).toBe(`http://services.test:8000/${path}`);
    expect(upstream?.method).toBe("POST");
    expect(new TextDecoder().decode(upstream?.body as ArrayBuffer)).toBe(body);
    expect(new Headers(upstream?.headers).get("x-geonemo-project-id")).toBe("coast");
    expect(new Headers(upstream?.headers).get("cookie")).toBe("geonemo_session=offline-fixture");
  });

  it.each(["map-page", "timeline-overview"])("preserves upstream search errors for %s", async (route) => {
    const detail = { detail: "Projection-backed browse is unavailable" };
    vi.spyOn(globalThis, "fetch").mockResolvedValue(Response.json(detail, { status: 503 }));
    const path = `v1/gkb/${route}`;
    const response = await POST(new NextRequest(`http://console.test/api/services/${path}`, {
      method: "POST", body: "{}",
    }), context(path));
    expect(response.status).toBe(503);
    expect(await response.json()).toEqual(detail);
  });

  it("forwards an unauthenticated trusted-network read with a correlation id", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(JSON.stringify({ status: "ready" }), {
        headers: { "Content-Type": "application/json" },
      }),
    );

    const response = await GET(
      new NextRequest("http://console.test/api/services/v1/status"),
      context("v1/status"),
    );

    expect(response.status).toBe(200);
    expect(response.headers.get("x-correlation-id")).toBeTruthy();
    const upstream = fetchMock.mock.calls[0]?.[1];
    expect(new Headers(upstream?.headers).get("x-correlation-id")).toBeTruthy();
  });

  it("forwards the caller-selected project without identity or role checks", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(JSON.stringify({ id: "conversation-1" }), {
        headers: { "Content-Type": "application/json" },
      }),
    );
    const request = new NextRequest("http://console.test/api/services/v1/conversations", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-GeoNemo-Project-ID": "coast",
      },
      body: JSON.stringify({ project_id: "coast", deployment_id: "deployment-1" }),
    });

    const response = await POST(request, context("v1/conversations"));

    expect(response.status).toBe(200);
    const upstream = fetchMock.mock.calls[0]?.[1];
    expect(new Headers(upstream?.headers).get("x-geonemo-project-id")).toBe("coast");
  });

  it("forwards the idempotency key required for durable conversation turns", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(JSON.stringify({ run: { id: "run-1" } }), {
        status: 202,
        headers: { "Content-Type": "application/json" },
      }),
    );
    const response = await POST(
      new NextRequest("http://console.test/api/services/v1/conversations/conversation-1/turns", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "Idempotency-Key": "turn-request-1",
        },
        body: JSON.stringify({ message: "Inspect this", references: [] }),
      }),
      context("v1/conversations/conversation-1/turns"),
    );

    expect(response.status).toBe(202);
    const upstream = fetchMock.mock.calls[0]?.[1];
    expect(new Headers(upstream?.headers).get("idempotency-key")).toBe("turn-request-1");
  });

  it("still refuses routes outside the existing thin proxy allowlist", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch");
    const response = await GET(
      new NextRequest("http://console.test/api/services/v1/database/reset"),
      context("v1/database/reset"),
    );

    expect(response.status).toBe(404);
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("forwards definition revisions with optimistic concurrency", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(JSON.stringify({ release_id: "release-2", custom: true }), {
        headers: { "Content-Type": "application/json" },
      }),
    );
    const body = JSON.stringify({ expected_definition_digest: `sha256:${"a".repeat(64)}`, description: "Updated" });
    const response = await PUT(
      new NextRequest("http://console.test/api/services/v1/agent-definitions/agent-1", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body,
      }),
      context("v1/agent-definitions/agent-1"),
    );

    expect(response.status).toBe(200);
    const upstream = fetchMock.mock.calls[0]?.[1];
    expect(upstream?.method).toBe("PUT");
    expect(new TextDecoder().decode(upstream?.body as ArrayBuffer)).toBe(body);
  });

  it("forwards SSE replay cursors for monitoring streams", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(": keepalive\n\n", { headers: { "Content-Type": "text/event-stream" } }),
    );
    await GET(
      new NextRequest("http://console.test/api/services/v1/agent-monitoring/events", {
        headers: { "Last-Event-ID": "42" },
      }),
      context("v1/agent-monitoring/events"),
    );

    const upstream = fetchMock.mock.calls[0]?.[1];
    expect(new Headers(upstream?.headers).get("last-event-id")).toBe("42");
  });
});


it("forwards bounded instance metadata patches through the explicit allowlist", async () => {
  process.env.GEONEMO_SERVICES_API_URL = "http://services.test:8000";
  const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValue(new Response("{}"));
  const response = await PATCH(new NextRequest("http://console.test/api/services/v1/agent-instances/i1", {
    method: "PATCH", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name: "North", swarm_name: "Coast" }),
  }), context("v1/agent-instances/i1"));
  expect(response.status).toBe(200);
  expect(fetchMock.mock.calls[0]?.[1]?.method).toBe("PATCH");
  const body = fetchMock.mock.calls[0]?.[1]?.body as ArrayBuffer;
  expect(JSON.parse(new TextDecoder().decode(body))).toEqual({ name: "North", swarm_name: "Coast" });
  vi.restoreAllMocks();
});

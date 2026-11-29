// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Offline Services identity fixture for the server-side console authorization proxy.
import { collectionLayersFixture } from "./collection-layers-fixture.mjs";
import { createServer } from "node:http";
import { retrievalFixture } from "./retrieval-fixture.mjs";
import { embeddingSetupsFixture } from "./embedding-setups-fixture.mjs";
import { agentExecutionFixture } from "./agent-execution-fixture.mjs";
import { gkbViewersFixture } from "./gkb-viewers-fixture.mjs";
import { gpuStatusFixture } from "./gpu-status-fixture.mjs";
import { embeddingPreviewsFixture } from "./embedding-previews-fixture.mjs";
const server = createServer(async (request, response) => {
  const url = new URL(request.url, "http://127.0.0.1:3299");
  if (request.url === "/health") {
    response.end("ready"); return;
  }
  if (url.pathname === "/v1/console/discovery") {
    // Every part's capability, so each console page under test is provided.
    const capabilities = ["gkb", "gkb_projection", "catalog", "media", "console", "embedding", "retrieval",
      "telemetry", "status", "vessel_detection", "agent_service", "inference_connections", "mcp"];
    response.writeHead(200, { "content-type": "application/json" });
    response.end(JSON.stringify({
      service: "geonemo-services", api_version: "v1", server_version: "fixture",
      server_identity: "fixture", environment: "production-backed-development",
      environment_label: "Production-backed development", trusted_network: true,
      endpoints: { api: "/v1" },
      capabilities: capabilities.map((name) => ({ name, available: true, routes: [] })),
    })); return;
  }
  if (url.pathname === "/v1/health/ready") {
    response.writeHead(200, { "content-type": "application/json" });
    response.end(JSON.stringify({ ready: true, status: "degraded", checks: [] })); return;
  }
  if (request.url === "/v1/auth/me") {
    const authenticated = (request.headers.cookie ?? "").includes("geonemo_session=offline-fixture");
    response.writeHead(authenticated ? 200 : 401, { "content-type": "application/json" });
    response.end(JSON.stringify(authenticated ? { id: "fixture-user", name: "Fixture User", scopes: ["services:read", "agents:control"] } : { detail: "sign-in required" }));
    return;
  }
  if (request.url === "/v1/auth/logout" && request.method === "POST") {
    if (request.headers.origin !== (process.env.GEONEMO_TEST_CONSOLE_URL ?? "http://127.0.0.1:3199")) {
      response.writeHead(403); response.end(); return;
    }
    response.writeHead(303, { location: "/login", "set-cookie": "geonemo_session=; Max-Age=0; Path=/; HttpOnly; SameSite=Lax" });
    response.end(); return;
  }
  if (url.pathname === "/v1/inference-connections/12345678-1234-4234-9234-123456789abc/model-catalog" && request.method === "GET") {
    const authenticated = (request.headers.cookie ?? "").includes("geonemo_session=offline-fixture");
    if (!authenticated) {
      response.writeHead(401, { "content-type": "application/json" });
      response.end(JSON.stringify({ detail: "sign-in required" })); return;
    }
    if (url.searchParams.get("refresh") !== "true") {
      response.writeHead(400); response.end("refresh query was not forwarded"); return;
    }
    response.writeHead(200, { "content-type": "application/json" });
    response.end(JSON.stringify({ items: [
      { id: "Exact/model", capabilities: { chat: true, tools: true, streaming: true, temperature: true } },
      { id: "Another/model", capabilities: {} },
      { id: "Exact/embedding", capabilities: { chat: false } },
    ] })); return;
  }
  if (collectionLayersFixture(request, response, url)) return;
  if (await gpuStatusFixture(request, response, url)) return;
  if (await embeddingPreviewsFixture(request, response, url)) return;
  if (await gkbViewersFixture(request, response, url)) return;
  if (await embeddingSetupsFixture(request, response, url)) return;
  if (await retrievalFixture(request, response, url)) return;
  if (await agentExecutionFixture(request, response, url)) return;
  response.writeHead(404); response.end();
});
server.listen(3299, process.env.GEONEMO_TEST_FIXTURE_HOST ?? "127.0.0.1");

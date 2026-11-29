// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from "vitest";
import {
  FORWARDED_RESPONSE_HEADERS,
  isAllowed,
  proxyTimeoutMs,
} from "@/lib/service-proxy-policy";

describe("console BFF allowlist", () => {
  it("admits only reads for failure monitoring and launch requirements", () => {
    for (const path of ["v1/agent-instance-monitoring", "v1/agent-instance-monitoring/instance-1", "v1/agent-instance-monitoring/instance-1/history", "v1/agent-definitions/agent-1/launch-requirements"]) {
      expect(isAllowed("GET", path)).toBe(true);
      for (const method of ["POST", "PUT", "PATCH", "DELETE"]) expect(isAllowed(method, path)).toBe(false);
    }
    expect(isAllowed("GET", "v1/agent-instance-monitoring/instance-1/raw-logs")).toBe(false);
  });
  it("admits GPU inventory, per-device policy updates and tool run details only", () => {
    const inventory = "v1/status/gpus";
    const device = inventory + "/GPU-aabbccdd-1234-5678-90ab-aabbccddeeff";
    const run = "v1/vessel-detection/runs/run-123";
    for (const method of ["GET", "POST", "PATCH", "PUT", "DELETE", "HEAD", "OPTIONS"]) {
      expect(isAllowed(method, inventory)).toBe(method === "GET");
      expect(isAllowed(method, device)).toBe(method === "PATCH");
      expect(isAllowed(method, run)).toBe(method === "GET");
    }
    for (const path of [inventory + "/reset", device + "/reset", inventory + "/GPU-", inventory + "/GPU-" + "a".repeat(125), run + "/cancel", "v1/vessel-detection/runs"]) {
      for (const method of ["GET", "POST", "PATCH", "DELETE"]) expect(isAllowed(method, path)).toBe(false);
    }
  });
  it("allows generic owner execution and wake controls without leased workload routes", () => {
    const instance = "v1/agent-instances/instance-1";
    expect(isAllowed("GET", instance + "/execution/tasks")).toBe(true);
    for (const action of ["pause", "resume", "retry"]) expect(isAllowed("POST", instance + "/execution/" + action)).toBe(true);
    expect(isAllowed("POST", instance + "/wake")).toBe(true);
    expect(isAllowed("GET", instance + "/wakes")).toBe(true);
    expect(isAllowed("PUT", instance + "/wake-policy")).toBe(true);
    for (const suffix of ["/execution/tasks/task-1/context", "/execution/tasks/task-1/commit", "/execution/reset"]) {
      expect(isAllowed("POST", instance + suffix)).toBe(false);
    }
  });
  it("admits only POST for GKB viewport and timeline searches", () => {
    for (const path of ["v1/gkb/map-page", "v1/gkb/timeline-overview"]) {
      expect(isAllowed("POST", path)).toBe(true);
      for (const method of ["GET", "HEAD", "PUT", "PATCH", "DELETE", "OPTIONS"]) {
        expect(isAllowed(method, path)).toBe(false);
      }
      for (const suffix of ["/reset", "/reconcile", "/extra"]) {
        expect(isAllowed("POST", path + suffix)).toBe(false);
      }
    }
  });
  it("rejects retired vector, Clay and collection-job routes", () => {
    for (const path of ["v1/embeddings/clay", "v1/embeddings/clay/" + "a".repeat(64), "v1/vector/collections/imagery/spaces", "v1/embedding-jobs", "v1/embedding-jobs/job/pause", "v1/catalog/embeddings"]) {
      for (const method of ["GET", "POST", "PUT", "PATCH", "DELETE"]) expect(isAllowed(method, path)).toBe(false);
    }
  });
  it("allows bounded shared retrieval maintenance without administration", () => {
    const corpus = "v1/retrieval/corpora/example";
    for (const method of ["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD"]) {
      expect(isAllowed(method, corpus + "/maintenance")).toBe(method === "GET" || method === "PUT");
      expect(isAllowed(method, corpus + "/maintenance/actions")).toBe(method === "POST");
    }
    for (const suffix of ["/maintenance/reset", "/maintenance/reconcile", "/maintenance/actions/extra", "/maintenance/admin"]) {
      expect(isAllowed("POST", corpus + suffix)).toBe(false);
    }
    expect(isAllowed("POST", "v1/retrieval/search")).toBe(true);
    expect(proxyTimeoutMs("v1/retrieval/search")).toBe(180_000);
  });
  it("allows the explicit embedding setup CRUD and default routes", () => {
    const base = "v1/embedding-setups";
    const setup = base + "/11111111-1111-4111-8111-111111111111";
    for (const method of ["GET", "POST"]) expect(isAllowed(method, base)).toBe(true);
    for (const method of ["PUT", "DELETE"]) expect(isAllowed(method, setup)).toBe(true);
    expect(isAllowed("POST", setup + "/default")).toBe(true);
    for (const method of ["GET", "PUT", "DELETE"]) expect(isAllowed(method, setup + "/default")).toBe(false);
    for (const path of [base + "/saved-default", base + "/reset", setup + "/admin"]) {
      for (const method of ["GET", "POST", "PUT", "DELETE"]) expect(isAllowed(method, path)).toBe(false);
    }
  });
  it("allows private embedding selection without exposing administration", () => {
    expect(isAllowed("GET", "v1/embedding-models")).toBe(true);
    expect(isAllowed("POST", "v1/embedding-models")).toBe(false);
    expect(isAllowed("GET", "v1/embedding-default")).toBe(true);
    expect(isAllowed("PUT", "v1/embedding-default")).toBe(true);
    expect(isAllowed("DELETE", "v1/embedding-default")).toBe(false);
  });
  it("forwards only GET model catalog routes and preserves discovery's upstream timeout", () => {
    const path = "v1/inference-connections/12345678-1234-4234-9234-123456789abc/model-catalog";
    expect(isAllowed("GET", path)).toBe(true);
    for (const method of ["POST", "PUT", "PATCH", "DELETE"]) expect(isAllowed(method, path)).toBe(false);
    expect(isAllowed("GET", path + "/access")).toBe(false);
    expect(proxyTimeoutMs(path)).toBeGreaterThan(120_000);
    expect(proxyTimeoutMs(path.replace("model-catalog", "models"))).toBeGreaterThan(120_000);
  });

  it("allows bounded service reads and writes", () => {
    expect(isAllowed("GET", "v1/status")).toBe(true);
    expect(isAllowed("GET", "v1/console/discovery")).toBe(true);
    expect(isAllowed("GET", "v1/console/mcp/catalog")).toBe(true);
    expect(isAllowed("POST", "v1/catalog/ingest-directory")).toBe(true);
    expect(isAllowed("POST", "v1/catalog/search-page")).toBe(true);
    expect(isAllowed("POST", "v1/gkb/search-page")).toBe(true);
    expect(isAllowed("GET", "v1/status/services/postgres/history-detail")).toBe(true);
    expect(isAllowed("POST", "v1/gkb/artifacts")).toBe(true);
    expect(isAllowed("POST", "v1/agent-imports")).toBe(true);
    expect(isAllowed("POST", "v1/agent-imports/upload-1/commit")).toBe(true);
    expect(isAllowed("POST", "v1/agents/agent-1/deployments")).toBe(true);
    expect(isAllowed("POST", "v1/agents/agent-1/releases/release-1/promote")).toBe(true);
    expect(isAllowed("GET", "v1/deployments/deployment-1/logs")).toBe(true);
    expect(isAllowed("GET", "v1/conversations/conversation-1/session")).toBe(true);
    expect(isAllowed("POST", "v1/conversations/conversation-1/runs")).toBe(true);
    expect(isAllowed("GET", "v1/runs/run-1/events")).toBe(true);
    expect(isAllowed("GET", "v1/agent-definitions")).toBe(true);
    expect(isAllowed("GET", "v1/agent-definitions/editor-options")).toBe(true);
    expect(isAllowed("GET", "v1/agent-definitions/agent-1/editor-options")).toBe(true);
    expect(isAllowed("POST", "v1/agent-definitions/agent-1/editor-options")).toBe(false);
    expect(isAllowed("PUT", "v1/agent-definitions/agent-1")).toBe(true);
    expect(isAllowed("POST", "v1/agent-definitions/agent-1/download")).toBe(true);
    expect(isAllowed("GET", "v1/agent-monitoring")).toBe(true);
    expect(isAllowed("GET", "v1/agent-monitoring/agent-1")).toBe(true);
    expect(isAllowed("GET", "v1/agent-monitoring/events")).toBe(true);
    expect(isAllowed("GET", "v1/agent-traces")).toBe(true);
    expect(isAllowed("GET", "v1/agent-traces/run-1/relations")).toBe(true);
    expect(isAllowed("POST", "v1/agent-traces")).toBe(false);
    expect(isAllowed("POST", "v1/agent-traces/run-1/relations")).toBe(false);
    expect(isAllowed("GET", "v1/agent-traces/run-1/repair")).toBe(false);
    expect(isAllowed("GET", "v1/runs/run-1/activity")).toBe(true);
    expect(isAllowed("POST", "v1/conversations/conversation-1/turns")).toBe(true);
    expect(isAllowed("POST", "v1/conversations/conversation-1/ag-ui")).toBe(true);
    expect(isAllowed("POST", "v1/conversations/conversation-1/close")).toBe(true);
  });
  it("rejects the removed collection-workflow routes", () => {
    const base = "v1/agent-instances/instance-1/collection-workflows";
    expect(isAllowed("GET", base)).toBe(false);
    expect(isAllowed("POST", base)).toBe(false);
    expect(isAllowed("GET", `${base}/workflow-1/items`)).toBe(false);
    expect(isAllowed("POST", `${base}/workflow-1/pause`)).toBe(false);
  });
  it("rejects administrative and raw storage operations", () => {
    expect(isAllowed("DELETE", "v1/gkb/artifacts/a")).toBe(false);
    expect(isAllowed("POST", "v1/database/migrate")).toBe(false);
    expect(isAllowed("GET", "v1/milvus/collections")).toBe(false);
    expect(isAllowed("POST", "v1/gkb/reset")).toBe(false);
    expect(isAllowed("POST", "v1/catalog/ingest")).toBe(false);
    expect(isAllowed("POST", "v1/catalog/collections/x/delete")).toBe(false);
    expect(isAllowed("GET", "v1/gkb/projects/x/reconcile")).toBe(false);
    expect(isAllowed("POST", "v1/agent-runtimes")).toBe(false);
    expect(isAllowed("DELETE", "v1/agents/agent-1")).toBe(false);
    expect(isAllowed("POST", "v1/deployments/deployment-1/delete")).toBe(false);
    expect(isAllowed("POST", "v1/agents")).toBe(false);
    expect(isAllowed("POST", "v1/agent-monitoring")).toBe(false);
    expect(isAllowed("DELETE", "v1/agent-definitions/agent-1")).toBe(false);
    expect(isAllowed("GET", "v1/agent-imports")).toBe(false);
    expect(isAllowed("GET", "v1/agent-imports/upload-1/commit")).toBe(false);
    expect(isAllowed("POST", "v1/deployments/deployment-1/logs")).toBe(false);
    expect(isAllowed("GET", "v1/runs/run-1/cancel")).toBe(false);
    expect(isAllowed("GET", "v1/agents/agent-1/releases/release-1")).toBe(false);
    expect(isAllowed("GET", "v1/conversations/conversation-1/ag-ui")).toBe(false);
  });
  it("allows bounded media work enough time without weakening other routes", () => {
    const tiles = `v1/gkb/artifacts/gkb_saved/ship-visualization/tiles/${"a".repeat(64)}/6/2/1`;
    expect(isAllowed("GET", tiles)).toBe(true);
    expect(isAllowed("POST", tiles)).toBe(false);
    expect(isAllowed("GET", tiles.replace("/6/2/1", "/6/-1/1"))).toBe(false);
    expect(isAllowed("GET", tiles.replace("a".repeat(64), "unknown"))).toBe(false);
    expect(proxyTimeoutMs(tiles)).toBe(120_000);
    expect(proxyTimeoutMs("v1/gkb/artifacts/gkb_saved/ship-visualization/artifacts/overview.png")).toBe(30 * 60_000);
    expect(proxyTimeoutMs("v1/media/records/imagery/record/inspect")).toBe(120_000);
    expect(isAllowed("GET", "v1/media/records/imagery/record/product-manifest")).toBe(true);
    expect(isAllowed("GET", "v1/media/records/imagery/record/georeferenced-window")).toBe(true);
    expect(FORWARDED_RESPONSE_HEADERS).toContain("x-geonemo-asset-sha256");
    expect(FORWARDED_RESPONSE_HEADERS).toContain("x-geonemo-run-id");
    expect(FORWARDED_RESPONSE_HEADERS).toContain("x-geonemo-safe-inventory-sha256");
    expect(FORWARDED_RESPONSE_HEADERS).toContain("x-geonemo-safe-relative-path");
    expect(FORWARDED_RESPONSE_HEADERS).toContain("etag");
    expect(proxyTimeoutMs("v1/media/records/imagery/record/tiles/1/2/3")).toBe(120_000);
    expect(proxyTimeoutMs("v1/media/records/imagery/record/download")).toBe(30 * 60_000);
    expect(proxyTimeoutMs("v1/agent-imports")).toBe(120_000);
    expect(proxyTimeoutMs("v1/agent-definitions/agent-1")).toBe(120_000);
    expect(proxyTimeoutMs("v1/agent-monitoring/events")).toBe(10 * 60_000);
    expect(proxyTimeoutMs("v1/conversations/conversation-1/ag-ui")).toBe(10 * 60_000);
    expect(proxyTimeoutMs("v1/status")).toBe(30_000);
  });
});

describe("revision tile HTTP caching", () => {
  it("forwards conditional headers and preserves private policy on 200 and 304 only", async () => {
    const { NextRequest } = await import("next/server");
    const { GET } = await import("./route");
    const { vi } = await import("vitest");
    const path = ["v1", "gkb", "artifacts", "gkb_saved", "ship-visualization", "tiles", "a".repeat(64), "6", "2", "1"];
    const fetch = vi.fn();
    vi.stubGlobal("fetch", fetch);
    vi.stubEnv("GEONEMO_SERVICES_API_URL", "http://127.0.0.1:3299");
    try {
      for (const status of [200, 304, 403]) {
        fetch.mockResolvedValueOnce(new Response(null, {status, headers: {
          "cache-control": "private, max-age=86400, immutable", etag: '"revision"', vary: "Cookie, Authorization",
        }}));
        const response = await GET(new NextRequest(`http://console/api/services/${path.join("/")}`, {headers: {
          "if-none-match": '"revision"', cookie: "geonemo_session=fixture",
        }}), {params: Promise.resolve({path})});
        expect(response.status).toBe(status);
        expect(response.headers.get("cache-control")).toBe(status === 403 ? "no-store" : "private, max-age=86400, immutable");
        expect(response.headers.get("vary")).toBe("Cookie, Authorization");
        const headers = fetch.mock.calls.at(-1)![1].headers as Headers;
        expect(headers.get("if-none-match")).toBe('"revision"');
        expect(headers.get("cookie")).toBe("geonemo_session=fixture");
      }
    } finally { vi.unstubAllGlobals(); vi.unstubAllEnvs(); }
  });
});

it("admits only bounded layer reads and semantic searches", () => {
  expect(isAllowed("GET", "v1/catalog/collections/existing/layers")).toBe(true);
  expect(isAllowed("GET", "v1/catalog/collections/existing/layers/custom/records/r1")).toBe(true);
  expect(isAllowed("POST", "v1/catalog/collections/existing/layers/custom/records")).toBe(false);
  expect(isAllowed("GET", "v1/ontology/versions/ontology_abc")).toBe(true);
  expect(isAllowed("POST", "v1/ontology/search")).toBe(true);
  expect(isAllowed("POST", "v1/ontology/versions/ontology_abc/publish")).toBe(false);
});

describe("shared retrieval proxy boundary", () => {
  it("admits the corpus lifecycle, bounded discovery and search", () => {
    for (const path of ["v1/retrieval/contracts", "v1/retrieval/directory", "v1/retrieval/corpora/example/summary", "v1/retrieval/corpora/example/sample", "v1/retrieval/corpora/example/snapshots", "v1/retrieval/corpora", "v1/retrieval/corpora/example", "v1/retrieval/corpora/example/sources", "v1/retrieval/corpora/example/jobs", "v1/retrieval/corpora/example/artifacts", "v1/retrieval/corpora/example/artifacts/artifact_1"]) expect(isAllowed("GET", path)).toBe(true);
    for (const path of ["v1/retrieval/sources/resolve", "v1/retrieval/corpora", "v1/retrieval/search", "v1/retrieval/corpora/example/jobs", "v1/retrieval/corpora/example/jobs/request_1/actions", "v1/retrieval/corpora/example/snapshots"]) expect(isAllowed("POST", path)).toBe(true);
    expect(isAllowed("PUT", "v1/retrieval/corpora/example/metadata")).toBe(true);
    expect(isAllowed("POST", "v1/retrieval/directory")).toBe(false);
    expect(isAllowed("DELETE", "v1/retrieval/corpora/example/metadata")).toBe(false);
    expect(proxyTimeoutMs("v1/retrieval/search")).toBeGreaterThan(120_000);
  });
  it("does not expose storage administration or unrestricted paths", () => {
    for (const path of ["v1/retrieval/reset", "v1/retrieval/corpora/example/reset", "v1/retrieval/corpora/example/reconcile", "v1/retrieval/corpora/../jobs", "v1/retrieval/admin", "v1/retrieval/corpora/example/artifacts/artifact_1/delete"]) for (const method of ["GET", "POST", "DELETE"]) expect(isAllowed(method, path)).toBe(false);
    expect(isAllowed("DELETE", "v1/retrieval/corpora/example")).toBe(false);
    expect(isAllowed("POST", "v1/retrieval/corpora/example/artifacts/artifact_1")).toBe(false);
  });
});

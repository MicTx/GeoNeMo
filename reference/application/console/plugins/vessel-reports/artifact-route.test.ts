// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { afterEach, describe, expect, it, vi } from "vitest";
import { getReportArtifact as GET } from "./artifact-route";

vi.mock("@/lib/runtime", () => ({ serviceBaseUrl: () => new URL("http://services.invalid:8000/") }));
afterEach(() => vi.unstubAllGlobals());

describe("hosted vessel report browser resources", () => {
  it.each(["report.html", "overview.png", "candidate-sheet-001.png"])(
    "preserves the path's project for %s and streams verified headers",
    async (artifact) => {
      const fetch = vi.fn().mockResolvedValue(new Response("artifact bytes", {
        status: 206,
        headers: {
          "content-type": artifact.endsWith("png") ? "image/png" : "text/html",
          "content-security-policy": "sandbox allow-scripts",
          "x-geonemo-artifact-sha256": "a".repeat(64),
          "content-range": "bytes 0-13/14",
          "set-cookie": "private=secret",
        },
      }));
      vi.stubGlobal("fetch", fetch);
      const request = new Request(`http://console.invalid/vessel-reports/coast/run-1/${artifact}?project=foreign`, {
        headers: { "x-geonemo-project-id": "foreign", range: "bytes=0-13" },
      });
      const response = await GET(request, { params: Promise.resolve({ projectId: "coast", runId: "run-1", artifact }) });
      const [url, options] = fetch.mock.calls[0];
      expect(url.toString()).toBe(`http://services.invalid:8000/v1/vessel-detection/runs/run-1/visual-report/artifacts/${artifact}`);
      expect(options.headers.get("x-geonemo-project-id")).toBe("coast");
      expect(options.headers.get("range")).toBe("bytes=0-13");
      expect(options.redirect).toBe("manual");
      expect(response.status).toBe(206);
      expect(response.headers.get("content-security-policy")).toContain("sandbox allow-scripts");
      expect(response.headers.get("x-content-type-options")).toBe("nosniff");
      expect(response.headers.get("x-geonemo-artifact-sha256")).toBe("a".repeat(64));
      expect(response.headers.has("set-cookie")).toBe(false);
      expect(await response.text()).toBe("artifact bytes");
    },
  );

  it.each([
    { projectId: "../foreign", runId: "run-1", artifact: "report.html" },
    { projectId: "coast", runId: "../run", artifact: "report.html" },
    { projectId: "coast", runId: "run-1", artifact: "../credentials" },
    { projectId: "coast", runId: "run-1", artifact: "worker-status.json" },
  ])("rejects out-of-contract paths before contacting Services: %j", async (params) => {
    const fetch = vi.fn();
    vi.stubGlobal("fetch", fetch);
    expect((await GET(new Request("http://console.invalid/"), { params: Promise.resolve(params) })).status).toBe(404);
    expect(fetch).not.toHaveBeenCalled();
  });

  it("preserves missing-report status and sanitizes transport failures", async () => {
    const fetch = vi.fn().mockResolvedValueOnce(new Response("not found", { status: 404 })).mockRejectedValueOnce(new Error("private upstream"));
    vi.stubGlobal("fetch", fetch);
    const context = { params: Promise.resolve({ projectId: "coast", runId: "run-1", artifact: "report.html" }) };
    expect((await GET(new Request("http://console.invalid/"), context)).status).toBe(404);
    const unavailable = await GET(new Request("http://console.invalid/"), context);
    expect(unavailable.status).toBe(503);
    expect(await unavailable.json()).toEqual({ detail: "Report artifact is unavailable" });
  });

  it("isolates renderer HTML from Console origin privileges even without upstream CSP", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response("<html></html>", { headers: { "content-type": "text/html" } })));
    const response = await GET(new Request("http://console.invalid/"), {
      params: Promise.resolve({ projectId: "coast", runId: "run-1", artifact: "report.html" }),
    });
    const policy = response.headers.get("content-security-policy");
    expect(policy).toContain("sandbox allow-scripts allow-downloads");
    expect(policy).not.toContain("allow-same-origin");
    expect(policy).toContain("base-uri 'none'");
    expect(response.headers.get("content-type")).toBe("text/html");
  });
});

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { afterEach, describe, expect, it, vi } from "vitest";
import { ALL_CAPABILITIES, TOOLKIT_CAPABILITIES, discoveryWith } from "@/lib/capability-fixtures";
import { forgetDeploymentCapabilities } from "@/lib/deployment-capabilities";
import { GET } from "./route";

vi.mock("@/lib/runtime", () => ({ serviceBaseUrl: () => new URL("http://services.invalid:8000/") }));
afterEach(() => {
  vi.unstubAllGlobals();
  forgetDeploymentCapabilities();
});

const DISCOVERY = "http://services.invalid:8000/v1/console/discovery";
const ARTIFACT = "http://services.invalid:8000/v1/vessel-detection/runs/run-1/visual-report/artifacts/report.html";
const context = () => ({ params: Promise.resolve({ projectId: "coast", runId: "run-1", artifact: "report.html" }) });
const browser = () => new Request("http://console.invalid/vessel-reports/coast/run-1/report.html", {
  headers: { cookie: "geonemo_session=browser" },
});

function services(discovery: Response | Error) {
  const fetch = vi.fn(async (input: URL | string) => {
    if (String(input) === DISCOVERY) {
      if (discovery instanceof Error) throw discovery;
      return discovery.clone();
    }
    return new Response("<html>report</html>", { headers: { "content-type": "text/html" } });
  });
  vi.stubGlobal("fetch", fetch);
  return fetch;
}

describe("the vessel-reports plugin route", () => {
  it("serves reports unchanged when the deployment has the maritime pack", async () => {
    const fetch = services(Response.json(discoveryWith(ALL_CAPABILITIES)));
    const response = await GET(browser(), context());
    expect(response.status).toBe(200);
    expect(await response.text()).toBe("<html>report</html>");
    expect(response.headers.get("content-security-policy")).toContain("sandbox allow-scripts");
    expect(fetch.mock.calls.map(([url]) => String(url))).toEqual([DISCOVERY, ARTIFACT]);
    const [, discoveryOptions] = fetch.mock.calls[0] as unknown as [URL, RequestInit];
    expect(new Headers(discoveryOptions.headers).get("cookie")).toBe("geonemo_session=browser");
    const [, artifactOptions] = fetch.mock.calls[1] as unknown as [URL, RequestInit];
    expect(new Headers(artifactOptions.headers).has("cookie")).toBe(false);
  });

  it.each([
    ["without the maritime pack", discoveryWith(TOOLKIT_CAPABILITIES)],
    ["while vessel detection is unavailable", discoveryWith(TOOLKIT_CAPABILITIES, ["vessel_detection"])],
  ])("is not available in this deployment %s", async (_, discovery) => {
    const fetch = services(Response.json(discovery));
    const response = await GET(browser(), context());
    expect(response.status).toBe(404);
    expect(await response.json()).toEqual({ detail: "Vessel reports: not available in this deployment" });
    expect(fetch.mock.calls.map(([url]) => String(url))).toEqual([DISCOVERY]);
  });

  it.each([
    ["an error status", new Response(null, { status: 503 })],
    ["a transport failure", new Error("private upstream")],
  ])("fails closed when discovery returns %s", async (_, discovery) => {
    const fetch = services(discovery);
    const response = await GET(browser(), context());
    expect(response.status).toBe(503);
    expect(await response.json()).toEqual({ detail: "Vessel reports: deployment capabilities are unavailable" });
    expect(fetch.mock.calls.map(([url]) => String(url))).toEqual([DISCOVERY]);
  });

  it("reads discovery once for a report's several artifacts", async () => {
    const fetch = services(Response.json(discoveryWith(ALL_CAPABILITIES)));
    await GET(browser(), context());
    await GET(browser(), context());
    expect(fetch.mock.calls.filter(([url]) => String(url) === DISCOVERY)).toHaveLength(1);
  });
});

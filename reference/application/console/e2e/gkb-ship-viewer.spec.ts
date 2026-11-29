// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { expect, test, type Page } from "@playwright/test";
import { tilePng } from "./ship-tile-fixture";

const candidates = Array.from({length: 338}, (_, i) => ({
  id: `candidate-${i}`, classification: "vessel_candidate", confidence: .8,
  score_type: "detector_score", calibrated: false,
  geometry: {type: "Point", coordinates: [56.5, 25.5]},
}));
const base = "/v1/gkb/artifacts/gkb_saved/ship-visualization";
const revision = "b".repeat(64);

/** Serves the saved finding offline; the Ship view is the maritime plugin's, enabled by `vessel_detection`. */
async function savedFinding(page: Page, capabilities: string[]) {
  await page.context().addCookies([{ name: "geonemo_session", value: "offline-fixture", url: process.env.GEONEMO_TEST_CONSOLE_URL ?? "http://127.0.0.1:3199" }]);
  const requests: string[] = [];
  const failures: string[] = [];
  page.on("pageerror", error => failures.push(error.message));
  await page.route("**/api/services/**", route => {
    const path = new URL(route.request().url()).pathname.replace("/api/services", "");
    requests.push(path);
    const json = (body: unknown) => route.fulfill({contentType: "application/json", body: JSON.stringify(body)});
    if (path === "/v1/console/discovery") return json({
      service: "geonemo-services", api_version: "v1", server_version: "test",
      server_identity: "fake-production", environment: "production", environment_label: "Production",
      trusted_network: true, endpoints: {api: "/v1"}, capabilities: capabilities.map(name => ({name, available: true, routes: []})),
    });
    if (path === "/v1/gkb/artifacts/gkb_saved") return json({
      artifact_id: "gkb_saved", artifact_uri: "gkb://artifact/gkb_saved",
      markdown: "## Finding\n338 unchanged detector candidates.\n", content_hash: "a".repeat(64), schema_version: "1.0",
      metadata: {title: "Saved Ship finding", project_id: "ships", kind: "observation", document_type: "finding", extensions: {"geonemo.ship-detection/v4": {total: 338, detections: candidates}}},
    });
    if (path === base) return json({
      artifact_id: "gkb_saved", content_hash: "a".repeat(64), renderer_revision: "c".repeat(64), status: "ready", visualization_complete: true,
    });
    if (path === `${base}/tile-source`) return json({
      artifact_id: "gkb_saved", content_hash: "a".repeat(64), renderer_revision: "c".repeat(64),
      width: 10980, height: 10980, tile_size: 256, max_level: 6, revision, tile_endpoint: `${base}/tiles/${revision}`, candidate_pixels: Object.fromEntries(candidates.map(row => [row.id, [7000, 5000]])),
    });
    if (path.startsWith(`${base}/tiles/`)) return route.fulfill({contentType: "image/png", body: tilePng});
    return route.fulfill({status: 404, contentType: "application/json", body: '{"detail":"missing fixture"}'});
  });
  return { requests, failures };
}

test("saved Ship imagery uses tiles through fit, native zoom and the last candidate", async ({ page }) => {
  const { requests, failures } = await savedFinding(page, ["gkb", "vessel_detection"]);
  await page.goto("/gkb/gkb_saved");
  await expect(page.getByText("Visualization complete", {exact: true})).toBeVisible();
  const image = page.getByLabel("Satellite ship findings image");
  await expect(image.locator("canvas").first()).toBeVisible();
  // Confirm that actual image pixels were drawn, beyond merely receiving a tile callback.
  await expect.poll(() => image.locator("canvas").first().evaluate(node => {
    const canvas = node as HTMLCanvasElement;
    const data = canvas.getContext("2d")?.getImageData(canvas.width / 2, canvas.height / 2, 1, 1).data;
    return data ? [...data] : [];
  })).toEqual([24, 60, 90, 255]);
  await page.getByRole("button", {name: "1:1", exact: true}).click();
  await expect(page.getByText(/100% · 1.00 screen px\/source px/)).toBeVisible();
  await page.getByLabel("Search ship findings").fill("candidate-337");
  await expect(page.getByText("1 of 338 candidates")).toBeVisible();
  await page.getByRole("button", {name: "candidate-337", exact: true}).click();
  await expect(page.getByText(/400% · 4.00 screen px\/source px/)).toBeVisible();
  await expect.poll(() => requests.some(path => path.includes(`/tiles/${revision}/6/`))).toBe(true);
  await page.getByRole("button", {name: "Fit", exact: true}).click();
  await expect(page.getByText(/Infinity|NaN/)).toHaveCount(0);
  expect(requests.some(path => path.endsWith("overview.png") || path.endsWith("report.html"))).toBe(false);
  expect(failures).toEqual([]);
});

test("a saved Ship finding renders without the Ship view when the deployment has no maritime pack", async ({ page }) => {
  const { requests, failures } = await savedFinding(page, ["gkb"]);
  await page.goto("/gkb/gkb_saved");
  await expect(page.getByText("338 unchanged detector candidates.")).toBeVisible();
  await expect(page.getByTestId("gkb-evidence")).toBeVisible();
  await expect(page.getByText("Ship findings", {exact: true})).toHaveCount(0);
  expect(requests.some(path => path.startsWith(base))).toBe(false);
  expect(failures).toEqual([]);
});

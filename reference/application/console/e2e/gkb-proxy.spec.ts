// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { expect, test } from "@playwright/test";

test("global map and timeline searches reach Services through the real Console proxy", async ({ page }) => {
  await page.context().addCookies([{ name: "geonemo_session", value: "offline-fixture", url: process.env.GEONEMO_TEST_CONSOLE_URL ?? "http://127.0.0.1:3199" }]);
  const requests: { path: string; body: Record<string, unknown> }[] = [];
  page.on("request", (request) => {
    const path = new URL(request.url()).pathname;
    if (request.method() === "POST" && path.startsWith("/api/services/v1/gkb/")) {
      requests.push({ path, body: request.postDataJSON() });
    }
  });
  // Do not intercept /api/services: the upstream fixture runs behind the real BFF.
  const mapResponse = page.waitForResponse((response) => response.url().endsWith("/gkb/map-page"));
  await page.goto("/gkb?project_id=coast&limit=500&view=map&map_window=-180,-90,180,90");
  expect((await mapResponse).status()).toBe(200);
  await expect(page.getByText("2 loaded · end of results").first()).toBeVisible();
  await expect(page.getByLabel("Selectable mapped artifacts").getByRole("button").filter({ hasText: "Proxy report 1" })).toBeVisible();
  const world = requests.find((r) => r.path.endsWith("map-page"))!.body;
  expect(world.viewport_boxes).toEqual([[-180, -90, 180, 90]]);
  expect(world.limit).toBe(100);
  await page.getByRole("button", { name: "World overview", exact: true }).click();
  await expect(page.getByText("Console route is not allowed", { exact: false })).toHaveCount(0);

  const overviewResponse = page.waitForResponse((response) => response.url().endsWith("/gkb/timeline-overview"));
  await page.getByRole("button", { name: "Timeline", exact: true }).click();
  expect((await overviewResponse).status()).toBe(200);
  await expect(page.getByText("2 records in this interval", { exact: false })).toBeVisible();
  await expect(page.getByLabel("Selectable chronological artifacts")).toContainText("Proxy report 1");
  await page.getByRole("button", { name: "Zoom in", exact: true }).click();
  await expect.poll(() => requests.filter((r) => r.path.endsWith("catalog-page") && r.body.created_before).length).toBeGreaterThan(0);
  await expect(page).toHaveURL(/timeline_before=/);
  await expect(page.getByText("Console route is not allowed", { exact: false })).toHaveCount(0);
});

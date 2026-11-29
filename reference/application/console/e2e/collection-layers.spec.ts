// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { expect, test } from "@playwright/test";

test("browses an unfamiliar layer through the actual BFF and exposes only supported operations", async ({ page }) => {
  await page.context().addCookies([{ name: "geonemo_session", value: "offline-fixture", url: "http://127.0.0.1:3199" }]);
  await page.route("**/api/services/**", route => {
    const path = new URL(route.request().url()).pathname;
    if (path.includes("/layers")) return route.continue();
    let body: unknown = {};
    if (path.endsWith("/v1/auth/me")) body = { id: "fixture-user", name: "Fixture", scopes: ["services:read"] };
    else if (path.endsWith("/v1/catalog/collections")) body = { items: [{ name: "imagery" }] };
    else if (path.endsWith("/v1/catalog/records")) body = { items: [], total: 0, next_cursor: null };
    else if (path.endsWith("/v1/console/discovery")) body = { service: "geonemo-services", api_version: "v1", server_version: "fixture", server_identity: "fixture", environment: "development", environment_label: "Fixture", trusted_network: true, endpoints: {}, capabilities: [{ name: "catalog", available: true, routes: [] }] };
    return route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(body) });
  });
  await page.goto("/catalog");
  await page.getByText("Collection layers", { exact: true }).click();
  await page.getByLabel("Collection layer").selectOption("instrument");
  await expect(page.getByText("sample-1 · source revision source-v1")).toBeVisible();
  await page.getByRole("button", { name: "Next records" }).click();
  await expect(page.getByText("sample-2 · source revision source-v1")).toBeVisible();
  await expect(page.getByRole("button", { name: "Next records" })).toHaveCount(0);
  await page.getByRole("button", { name: "Previous records" }).click();
  await expect(page.getByText("sample-1 · source revision source-v1")).toBeVisible();
  await expect(page.getByRole("button", { name: "Previous records" })).toHaveCount(0);
  await page.getByLabel("Collection layer").selectOption("opaque");
  await expect(page.getByText("This layer provides metadata only. Record browsing is unavailable.")).toBeVisible();
  const denied = await page.request.post("/api/services/v1/catalog/collections/imagery/layers/instrument/records", { data: {} });
  expect(denied.status()).toBe(404);
});

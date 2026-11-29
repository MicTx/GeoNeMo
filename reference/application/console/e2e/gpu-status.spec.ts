// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { expect, test } from "@playwright/test";

const consoleUrl = process.env.GEONEMO_TEST_CONSOLE_URL ?? "http://127.0.0.1:3199";

test("GPU status shows ownership and applies a draining policy without hiding running work", async ({ page, context }) => {
  await context.addCookies([{ name: "geonemo_session", value: "offline-fixture", url: consoleUrl }]);
  await context.addCookies([{ name: "geonemo_gpu_scenario", value: "operator", url: consoleUrl }]);
  // All GPU requests go through the real Next proxy to the offline Services fixture.
  const inventory = page.waitForResponse((r) => r.url().endsWith("/api/services/v1/status/gpus"));
  await page.goto("/status");
  expect((await inventory).status()).toBe(200);
  await expect(page.getByText("42%")).toBeVisible();
  await expect(page.getByText("External · CI runner")).toBeVisible();
  await expect(page.getByRole("switch", { name: "Allow new work on GPU 7" })).toBeDisabled();
  await page.getByText("Activity and device details").first().click();
  await expect(page.getByRole("link", { name: "Agent coastal-" })).toBeVisible();
  const detail = page.waitForResponse((r) => r.url().endsWith("/vessel-detection/runs/proxy-tool-run"));
  await page.getByRole("button", { name: "Tool run proxy-to" }).click();
  expect((await detail).status()).toBe(200);
  await expect(page.getByText("running · inference · imagery / scene-1")).toBeVisible();
  const update = page.waitForResponse((r) => r.request().method() === "PATCH");
  await page.getByRole("switch", { name: "Allow new work on GPU 1" }).click();
  const response = await update;
  expect(response.request().postDataJSON()).toEqual({ enabled: false, revision: 1 });
  expect(response.status()).toBe(200);
  await expect(page.getByText("Draining — no new work")).toBeVisible();
  await expect(page.getByText("1 admitted request")).toBeVisible();
  await expect(page.getByRole("switch", { name: "Allow new work on GPU 1" })).toHaveAttribute("aria-checked", "false");
  await expect(page.getByText("Console route is not allowed", { exact: false })).toHaveCount(0);
});

test("GPU reads remain available to nonoperators and unsupported routes stay blocked", async ({ page, context }) => {
  await context.addCookies([{ name: "geonemo_session", value: "offline-fixture", url: consoleUrl }]);
  await page.goto("/status");
  await expect(page.getByText("42%")).toBeVisible();
  await expect(page.getByRole("switch", { name: "Allow new work on GPU 1" })).toBeDisabled();
  await expect(page.getByText("GPU policy changes require an authorized operator.")).toBeVisible();
  const responses = await page.evaluate(async () => {
    const base = "/api/services/v1/status/gpus";
    return Promise.all([
      fetch(base + "/GPU-clay-fixture", { method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ enabled: false, revision: 1 }) }),
      fetch(base, { method: "POST" }),
      fetch(base + "/GPU-clay-fixture/reset", { method: "PATCH" }),
    ].map(async (promise) => { const r = await promise; return { status: r.status, body: await r.json() }; }));
  });
  expect(responses[0]).toEqual({ status: 403, body: { detail: "insufficient_scope" } });
  for (const response of responses.slice(1)) expect(response).toEqual({ status: 404, body: { detail: "Console route is not allowed" } });
});

for (const [scenario, status, message] of [
  ["forbidden", 403, "insufficient_scope"],
  ["conflict", 409, "GPU policy revision conflict"],
] as const) {
  test(`GPU toggle preserves upstream ${status} errors`, async ({ page, context }) => {
    await context.addCookies([
      { name: "geonemo_session", value: "offline-fixture", url: consoleUrl },
      { name: "geonemo_gpu_scenario", value: scenario, url: consoleUrl },
    ]);
    await page.goto("/status");
    const control = page.getByRole("switch", { name: "Allow new work on GPU 1" });
    await expect(control).toBeEnabled();
    const update = page.waitForResponse((r) => r.request().method() === "PATCH");
    await control.click();
    expect((await update).status()).toBe(status);
    await expect(page.getByText(message, { exact: false })).toBeVisible();
    await expect(control).toBeDisabled();
    await expect(control).toHaveAttribute("aria-checked", "true");
  });
}

test("GPU status preserves the upstream unconfigured response", async ({ page, context }) => {
  await context.addCookies([
    { name: "geonemo_session", value: "offline-fixture", url: consoleUrl },
    { name: "geonemo_gpu_scenario", value: "unavailable", url: consoleUrl },
  ]);
  const inventory = page.waitForResponse((r) => r.url().endsWith("/api/services/v1/status/gpus"));
  await page.goto("/status");
  expect((await inventory).status()).toBe(503);
  await expect(page.getByText("GPU admission controls are not configured", { exact: false })).toBeVisible();
  await expect(page.getByText("GPU status unavailable.", { exact: true })).toBeVisible();
});

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { expect, test } from "@playwright/test";
import { LOCALE_COOKIE } from "../lib/i18n/locale";

const baseURL = process.env.GEONEMO_TEST_CONSOLE_URL ?? "http://127.0.0.1:3199";

const login = { en: "Sign in to GeoNeMo", "zh-CN": "登录 GeoNeMo" } as const;

test("negotiates between English and Simplified Chinese on each request", async ({ request }) => {
  for (const [locale, headers] of [
    ["zh-CN", { "accept-language": "fr,zh-CN;q=0.9,en;q=0.7" }],
    ["zh-CN", { cookie: LOCALE_COOKIE + "=zh-CN", "accept-language": "en-US" }],
    ["en", { cookie: LOCALE_COOKIE + "=unsupported", "accept-language": "fr-FR" }],
    ["en", { "accept-language": "ja-JP" }],
    ["zh-CN", { "accept-language": "zh-Hans-CN" }],
  ] as const) {
    const response = await request.get("/login", { headers });
    expect(response.ok()).toBe(true);
    expect(response.headers()["cache-control"]).toContain("private");
    const html = await response.text();
    expect(html).toContain('<html lang="' + locale + '"');
    expect(html).toContain(login[locale] + "</h1>");
    expect(html).not.toContain('<option value="ja"');
  }
});

test("offers exactly the two locales in the selector", async ({ page }) => {
  await page.goto("/login");
  const selector = page.getByRole("combobox", { name: "Language" });
  await expect(selector.locator("option")).toHaveText(["English", "简体中文"]);
  await expect(selector).toHaveValue("en");
});

test("switches an in-flight ingest without restarting it or translating its values", async ({ page }, info) => {
  await page.context().addCookies([{ name: "geonemo_session", value: "offline-fixture", url: baseURL }]);
  await page.setViewportSize({ width: 1440, height: 900 });
  const submitted: unknown[] = [];
  let allowResponse: () => void = () => { throw new Error("ingest response is not waiting"); };
  const responseGate = new Promise<void>((resolve) => { allowResponse = resolve; });
  await page.route("**/api/services/v1/catalog/ingest-directory", async (route) => {
    submitted.push(route.request().postDataJSON());
    await responseGate;
    const done = { type: "done", stats: { discovered: 1, upserted: 1, skipped: 0, skipped_existing: 0, errors: 0, collection: "Retry" } };
    await route.fulfill({ contentType: "text/event-stream", body: "data: " + JSON.stringify(done) + "\n\n" });
  });
  const path = "/ingest?source=existing";
  await page.goto(path);
  await expect(page.getByRole("heading", { name: "Ingest" })).toBeVisible();
  await page.getByLabel("Directory path (on the server)").fill("data/Keep Original");
  await page.getByLabel("Batch size").fill("23");
  await page.getByRole("checkbox", { name: "Replace existing catalog records" }).check();
  await page.getByRole("button", { name: "Ingest", exact: true }).click();
  try {
    await expect.poll(() => submitted.length).toBe(1);
    const language = page.getByRole("combobox", { name: "Language" });
    await language.focus();
    await language.selectOption("zh-CN");
    await expect(page.locator("html")).toHaveAttribute("lang", "zh-CN");
    await expect(page.getByRole("combobox", { name: "语言" })).toBeFocused();
    await expect(page.getByRole("heading", { name: "导入" })).toBeVisible();
    await expect(page.getByRole("button", { name: "导入", exact: true })).toBeDisabled();
    await expect(page.getByLabel("目录路径（服务器上）")).toHaveValue("data/Keep Original");
    await expect(page.getByLabel("批次大小")).toHaveValue("23");
    await expect(page.getByRole("checkbox", { name: "替换已有目录记录" })).toBeChecked();
    await expect(page).toHaveURL(baseURL + path);
  } finally {
    allowResponse();
  }
  await expect(page.getByText("导入完成", { exact: true })).toBeVisible();
  await expect(page.getByText("Retry", { exact: true })).toBeVisible();
  expect(submitted).toEqual([{ path: "data/Keep Original", batch_size: 23, replace_existing: true }]);
  if (process.env.GEONEMO_SAVE_I18N_SCREENSHOTS === "1") await page.screenshot({ path: info.outputPath("desktop-zh-CN.png") });
  await page.reload();
  await expect(page.locator("html")).toHaveAttribute("lang", "zh-CN");
  await expect(page.getByRole("heading", { name: "导入" })).toBeVisible();
  await page.getByRole("combobox", { name: "语言" }).selectOption("en");
  await expect(page.getByRole("heading", { name: "Ingest" })).toBeVisible();
  expect((await page.context().cookies()).find((cookie) => cookie.name === LOCALE_COOKIE)?.value).toBe("en");
});

test("the mobile language selector is tabbable and usable before sign-in", async ({ page }, info) => {
  await page.setViewportSize({ width: 320, height: 740 });
  await page.goto("/login");
  await expect(page.getByRole("heading", { name: login.en })).toBeVisible();
  // The environment badge is fetched after hydration, when the control can handle changes.
  await expect(page.getByRole("banner").getByText("Production-backed development", { exact: true }).filter({ visible: true })).toBeVisible();
  const selector = page.getByRole("combobox", { name: "Language" });
  await page.keyboard.press("Tab");
  await expect(selector).toBeFocused();
  // Headless macOS Chromium does not display the native select popup.
  await selector.selectOption("zh-CN");
  const chineseSelector = page.getByRole("combobox", { name: "语言" });
  await expect(chineseSelector).toHaveValue("zh-CN");
  await expect(chineseSelector).toBeFocused();
  await expect(page.getByRole("heading", { name: login["zh-CN"] })).toBeVisible();
  expect(await page.locator("html").evaluate((node) => node.scrollWidth)).toBeLessThanOrEqual(320);
  if (process.env.GEONEMO_SAVE_I18N_SCREENSHOTS === "1") await page.screenshot({ path: info.outputPath("mobile-zh-CN.png") });
  await page.reload();
  await expect(page.locator("html")).toHaveAttribute("lang", "zh-CN");
  await expect(page.getByRole("link", { name: "登录", exact: true })).toBeVisible();
});

test("localizes captured agent configuration and chart names while retaining the recorded prompt", async ({ page }) => {
  await page.context().addCookies([{ name: "geonemo_session", value: "offline-fixture", url: baseURL }]);
  await page.goto("/agents/monitoring/lifecycle-fixture");
  await expect(page.getByRole("heading", { name: "Initial task prompt" })).toBeVisible();
  await expect(page.getByText("Audit changes", { exact: true }).first()).toBeVisible();
  await page.getByRole("combobox", { name: "Language" }).selectOption("zh-CN");
  await expect(page.getByRole("heading", { name: "初始任务提示词" })).toBeVisible();
  await expect(page.getByRole("img", { name: "CPU 分配：不可用" })).toBeVisible();
  await expect(page.getByText("Audit changes", { exact: true }).first()).toBeVisible();
  await page.getByRole("combobox", { name: "语言" }).selectOption("en");
  await expect(page.getByRole("img", { name: "CPU allocation: Unavailable" })).toBeVisible();
});

test("translates a retained vector validation error on locale change without sending a search", async ({ page }) => {
  await page.context().addCookies([
    { name: "geonemo_session", value: "offline-fixture", url: baseURL },
    { name: LOCALE_COOKIE, value: "zh-CN", url: baseURL },
  ]);
  let searches = 0;
  page.on("request", (request) => {
    if (request.method() === "POST" && request.url().endsWith("/v1/retrieval/search")) searches++;
  });
  await page.goto("/embeddings/datasets/fixture-corpus?tab=explore");
  await page.getByText("高级查询与快照选项", { exact: true }).click();
  await page.getByRole("combobox", { name: "查询类型", exact: true }).selectOption("vector");
  await page.getByRole("textbox", { name: /向量（/ }).fill("[1]");
  await page.getByRole("button", { name: "查找相似项", exact: true }).click();
  await expect(page.getByRole("alert").filter({ hasText: "请输入 2048 个有限数值分量。" })).toBeVisible();
  await page.getByRole("combobox", { name: "语言" }).selectOption("en");
  await expect(page.getByRole("alert").filter({ hasText: "Enter 2048 finite numeric components." })).toBeVisible();
  await expect(page.getByRole("textbox", { name: /Vector \(/ })).toHaveValue("[1]");
  expect(searches).toBe(0);
});

test("updates the live timeline legend without replacing the chart or changing its range", async ({ page }) => {
  await page.context().addCookies([{ name: "geonemo_session", value: "offline-fixture", url: baseURL }]);
  await page.goto("/gkb?view=timeline&project_id=coast");
  const labels = page.locator(".u-legend .u-label > span");
  await expect(labels).toHaveText(["Time", "Records"]);
  const originalLabels = await labels.elementHandles();
  const currentRange = page.url();

  await page.getByRole("combobox", { name: "Language" }).selectOption("zh-CN");
  await expect(labels).toHaveText(["时间", "记录"]);
  expect(await labels.evaluateAll((nodes, original) => nodes.every((node, i) => node === original[i]), originalLabels)).toBe(true);

  await page.getByRole("combobox", { name: "语言" }).selectOption("en");
  await expect(labels).toHaveText(["Time", "Records"]);
  expect(await labels.evaluateAll((nodes, original) => nodes.every((node, i) => node === original[i]), originalLabels)).toBe(true);
  await expect(page).toHaveURL(currentRange);
});

test("translates the GKB map accessible name and keeps its list usable without WebGL", async ({ page }) => {
  await page.context().addCookies([{ name: "geonemo_session", value: "offline-fixture", url: baseURL }]);
  await page.addInitScript(() => {
    const getContext = HTMLCanvasElement.prototype.getContext;
    Object.defineProperty(HTMLCanvasElement.prototype, "getContext", {
      value(this: HTMLCanvasElement, type: string, ...options: unknown[]) {
        return type === "webgl2" || type === "webgl" ? null : Reflect.apply(getContext, this, [type, ...options]);
      },
    });
  });
  await page.goto("/gkb?project_id=coast&view=map&map_window=-180,-90,180,90");
  await expect(page.getByRole("application", { name: "Interactive GKB artifact globe" })).toBeVisible();
  await expect(page.getByRole("alert").filter({ hasText: "Artifact details and numeric bounds remain available in the list below." })).toBeVisible();
  await page.getByRole("combobox", { name: "Language" }).selectOption("zh-CN");
  await expect(page.getByRole("application", { name: "交互式 GKB 产物地球仪" })).toBeVisible();
  const fallback = page.getByRole("alert").filter({ hasText: "仍可在下方列表查看产物详情和坐标范围。" });
  await expect(fallback).toContainText("此浏览器无法使用 WebGL。");
  await expect(page.getByRole("button", { name: /Proxy report 0/ })).toBeVisible();
});

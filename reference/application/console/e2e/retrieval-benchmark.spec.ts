// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { readFile } from "node:fs/promises";
import { expect, test, type Page } from "@playwright/test";

async function openBenchmark(page: Page) {
  await page.context().addCookies([{
    name: "geonemo_session", value: "offline-fixture",
    url: process.env.GEONEMO_TEST_CONSOLE_URL ?? "http://127.0.0.1:3199",
  }]);
  await page.goto("/embeddings/benchmark");
  await expect(page.getByRole("heading", { name: "Test and benchmark embeddings" })).toBeVisible();
  await page.getByLabel("Corpus", { exact: true }).selectOption("benchmark-fixture");
  await page.getByLabel("Retained embedding", { exact: true }).selectOption("benchmark-artifact-0");
}

test("verifies and benchmarks through the authenticated built Console proxy", async ({ page }) => {
  const searches: unknown[] = [];
  page.on("request", request => {
    if (new URL(request.url()).pathname === "/api/services/v1/retrieval/search")
      searches.push(request.postDataJSON());
  });
  await openBenchmark(page);
  await expect(page.getByText("Service: ready · degraded", { exact: true })).toBeVisible();
  await expect(page.getByRole("button", { name: "Run benchmark", exact: true })).toBeDisabled();
  expect(searches).toHaveLength(0);
  await page.getByRole("button", { name: "Verify embeddings", exact: true }).click();
  await expect(page.getByText("PASS — full coverage: 12 vectors.", { exact: true })).toBeVisible();
  expect(searches).toHaveLength(2);
  await page.getByLabel("Requests", { exact: true }).fill("6");
  await page.getByLabel("Concurrency", { exact: true }).fill("2");
  await page.getByRole("button", { name: "Run benchmark", exact: true }).click();
  await expect(page.getByText(/Run finished: 6 succeeded · 0 failed · 0 cancelled · 0 not started · 6 requested/)).toBeVisible();
  expect(searches).toHaveLength(8);
  const downloaded = page.waitForEvent("download");
  await page.getByRole("button", { name: "Download JSON", exact: true }).click();
  const download = await downloaded;
  const path = await download.path();
  expect(path).not.toBeNull();
  const raw = await readFile(path!, "utf8");
  const receipt = JSON.parse(raw);
  expect(receipt).toMatchObject({
    schema: "geonemo.retrieval-benchmark.v1", corpus_id: "benchmark-fixture",
    expected_vectors: 12, counts: { succeeded: 6, failed: 0 },
    service: { ready: true, status: "degraded" },
    checks: { original_checksum: true, full_coverage: true },
  });
  expect(receipt.latency_ms.p95).toBeGreaterThan(0);
  await expect(page.getByText(/End-to-end search latency: p50/)).toBeVisible();
  await expect(page.getByRole("table").getByText("ANN index search", { exact: true })).toBeVisible();
  expect(receipt.timing.stage_ms.api).toMatchObject({ p50: 39, p95: 39, samples: 6, unavailable: 0 });
  expect(receipt.timing.stage_ms.ann).toMatchObject({ p50: 12, p95: 12, samples: 6, unavailable: 0 });
  expect(Object.keys(receipt.timing.stage_ms)).toEqual(["api", "auth", "registry", "query_vector", "ann", "metadata"]);
  expect(receipt.timing.requests).toHaveLength(6);
  expect(receipt.timing.requests.every((sample: { elapsed_ms: number; stage_ms: { api: number }; correlation_id: string }) => sample.elapsed_ms > 0 && sample.stage_ms.api === 39 && /^[a-f0-9-]{36}$/i.test(sample.correlation_id))).toBe(true);
  expect(raw).not.toMatch(/offline-fixture|authorization|cookie|metadata_json|locator|"values"|vector_digest/i);
  await expect(page.getByRole("complementary").getByRole("link", { name: "API benchmark", exact: true }))
    .toHaveAttribute("href", "/embeddings/benchmark");
});

test("stopping a manual run leaves a clearly partial receipt", async ({ page }) => {
  await openBenchmark(page);
  await page.getByRole("button", { name: "Verify embeddings", exact: true }).click();
  await expect(page.getByRole("button", { name: "Run benchmark", exact: true })).toBeEnabled();
  await page.getByLabel("Requests", { exact: true }).fill("100");
  await page.getByLabel("Concurrency", { exact: true }).fill("1");
  await page.getByRole("button", { name: "Run benchmark", exact: true }).click();
  await page.getByRole("button", { name: "Stop sending requests", exact: true }).click();
  await expect(page.getByText(/Run finished:/)).toBeVisible();
  const downloaded = page.waitForEvent("download");
  await page.getByRole("button", { name: "Download JSON", exact: true }).click();
  const path = await (await downloaded).path();
  const receipt = JSON.parse(await readFile(path!, "utf8"));
  const counts = receipt.counts;
  expect(counts.not_started).toBeGreaterThan(0);
  expect(counts.started).toBe(counts.succeeded + counts.failed + counts.cancelled);
  expect(counts.started + counts.not_started).toBe(100);
});


test("source grouping verifies both query forms and benchmarks a grouped result", async ({ page }) => {
  const searches: Array<{ profile_id: string; queries: Record<string, { kind: string }> }> = [];
  page.on("request", request => {
    if (new URL(request.url()).pathname === "/api/services/v1/retrieval/search")
      searches.push(request.postDataJSON());
  });
  await openBenchmark(page);
  // Representation remains the default even when the source profile is listed first.
  await expect(page.getByLabel("Retrieval profile", { exact: true })).toHaveValue("profile-benchmark");
  await page.getByLabel("Retrieval profile", { exact: true }).selectOption("profile-benchmark-source");
  expect(searches).toHaveLength(0);
  await page.getByRole("button", { name: "Verify embeddings", exact: true }).click();
  await expect(page.getByText("PASS — full coverage: 12 vectors.", { exact: true })).toBeVisible();
  expect(searches.map(body => Object.values(body.queries)[0].kind)).toEqual(["artifact", "vector"]);
  await page.getByLabel("Requests", { exact: true }).fill("3");
  await page.getByLabel("Concurrency", { exact: true }).fill("2");
  await page.getByRole("button", { name: "Run benchmark", exact: true }).click();
  await expect(page.getByText(/Run finished: 3 succeeded · 0 failed · 0 cancelled · 0 not started · 3 requested/)).toBeVisible();
  await expect(page.getByText(/3 matches returned across successful searches/)).toBeVisible();
  expect(searches).toHaveLength(5);
  expect(searches.every(body => body.profile_id === "profile-benchmark-source")).toBe(true);
});

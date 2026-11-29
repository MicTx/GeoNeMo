// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { expect, test } from "@playwright/test";

for (const count of [163, 1500, 10000]) {
  test(`bounded GKB navigation reaches ${count} records and independent viewer scopes`, async ({
    page,
  }) => {
    test.setTimeout(180000);
    await page.context().addCookies([
      {
        name: "geonemo_session",
        value: "offline-fixture",
        url: process.env.GEONEMO_TEST_CONSOLE_URL ?? "http://127.0.0.1:3199",
      },
    ]);
    const base = Date.parse("2026-10-01T00:00:00Z");
    const records = Array.from({ length: count }, (_, i) => ({
      artifact_id: `gkb_view_${i.toString().padStart(5, "0")}`,
      content_hash: "a".repeat(64),
      schema_version: "1.0",
      project_id: "coast",
      document_type: "finding",
      kind: "report",
      visibility: "private",
      title: `Report ${i}`,
      summary: "Offline report",
      producer: "offline-agent",
      confidence: 0.8,
      created_at: new Date(base + i * 1000).toISOString(),
      committed_at: null,
      valid_from: null,
      valid_to: null,
      geometry_bounds: { boxes: [[0, 0, 1, 1]], crosses_antimeridian: false },
      tags: [],
      tag_count: 0,
      places: [],
      place_count: 0,
      evidence_count: 0,
      outgoing_relation_count: 0,
    }));
    const requests: { path: string; body: Record<string, unknown> }[] = [];
    const token = (offset: number, direction = "next") =>
      Buffer.from(
        JSON.stringify([1, "scope", {}, [offset], direction]),
      ).toString("base64url");
    await page.route("**/api/services/v1/gkb/**", async (route) => {
      const path = new URL(route.request().url()).pathname;
      const body =
        route.request().method() === "POST"
          ? route.request().postDataJSON()
          : {};
      requests.push({ path, body });
      const fulfill = (data: unknown) => route.fulfill({ json: data });
      if (path.endsWith("project-summaries"))
        return fulfill({
          items: [
            {
              project_id: "coast",
              artifact_count: count,
              indexed_count: count,
            },
          ],
          complete: true,
          access_path: "postgres_projection",
          next_cursor: null,
        });
      if (path.endsWith("relationships"))
        return fulfill({ items: [], complete: true });
      const matching = records.filter(
        (r) =>
          (!body.created_from || r.created_at >= body.created_from) &&
          (!body.created_before || r.created_at < body.created_before),
      );
      if (path.endsWith("timeline-overview")) {
        const start = body.range_from ? Date.parse(body.range_from) : base;
        const end = body.range_before
          ? Date.parse(body.range_before)
          : base + count * 1000;
        const step = (end - start) / 10;
        return fulfill({
          matching_count: matching.length,
          full_from: records[0].created_at,
          full_before: new Date(base + count * 1000).toISOString(),
          buckets: Array.from({ length: 10 }, (_, i) => ({
            start: new Date(start + i * step).toISOString(),
            end: new Date(start + (i + 1) * step).toISOString(),
            count: matching.filter(
              (r) =>
                Date.parse(r.created_at) >= start + i * step &&
                Date.parse(r.created_at) < start + (i + 1) * step,
            ).length,
          })),
          access_path: "postgres_projection",
          freshness: { complete: true, snapshot: "test" },
          warnings: [],
        });
      }
      if (path.endsWith("catalog-page") || path.endsWith("map-page")) {
        const decoded = body.cursor
          ? JSON.parse(Buffer.from(body.cursor, "base64url").toString())
          : null;
        const reverse = decoded?.[4] === "previous",
          offset = decoded?.[3][0] ?? 0,
          limit = Math.min(100, body.limit ?? 100);
        const start = reverse ? Math.max(0, offset - limit) : offset;
        const end = reverse ? offset : Math.min(matching.length, start + limit);
        return fulfill({
          rows: matching.slice(start, end),
          next_cursor: end < matching.length ? token(end) : null,
          previous_cursor: start ? token(start, "previous") : null,
          access_path: "postgres_projection",
          freshness: {
            committed: count,
            indexed: count,
            complete: true,
            snapshot: "test",
          },
          warnings: [],
        });
      }
      return fulfill({ detail: "Offline route unavailable" });
    });
    await page.goto("/gkb?project_id=coast&limit=500");
    const table = page.locator("table tbody");
    await expect(table.locator("tr")).toHaveCount(Math.min(500, count));
    expect(
      requests.every(
        (r) =>
          r.path.endsWith("project-summaries") ||
          r.path.endsWith("catalog-page"),
      ),
    ).toBeTruthy();
    const identities: string[] = [];
    while (true) {
      identities.push(
        ...(await table
          .locator("tr td:first-child a")
          .evaluateAll((nodes) =>
            nodes.map(
              (n) =>
                new URL((n as HTMLAnchorElement).href).pathname
                  .split("/")
                  .at(-1)!,
            ),
          )),
      );
      const next = page
        .getByRole("button", { name: "Next", exact: true })
        .first();
      if (await next.isDisabled()) break;
      const first = await table.locator("tr").first().innerText();
      await next.click();
      await expect(table.locator("tr").first()).not.toHaveText(first);
      await expect(next)
        .toBeEnabled()
        .catch(() => {});
    }
    expect(new Set(identities).size).toBe(count);
    expect(identities.length).toBe(count);
    expect(
      requests
        .filter((r) => r.path.endsWith("catalog-page"))
        .every((r) => Number(r.body.limit) <= 100),
    ).toBeTruthy();
    await page.getByRole("button", { name: "Map", exact: true }).click();
    await expect
      .poll(() => requests.filter((r) => r.path.endsWith("map-page")).length)
      .toBeGreaterThan(0);
    expect(
      requests.find((r) => r.path.endsWith("map-page"))?.body.cursor,
    ).toBeNull();
    if (count > 500)
      await expect(
        page.getByText(/Showing 500 records in this area; more are available/),
      ).toBeVisible();
    if (count === 163) {
      await page.getByLabel("Viewer page size").first().selectOption("100");
      await expect(
        page.getByText(/Showing 100 records in this area; more are available/),
      ).toBeVisible();
      await page
        .getByRole("button", { name: "Next", exact: true })
        .first()
        .click();
      await expect(
        page.getByText("63 loaded · end of results").first(),
      ).toBeVisible();
      await expect(page).toHaveURL(/map_camera=/);
      const beforeReload = requests.length;
      await page.reload();
      await expect(
        page.getByText("63 loaded · end of results").first(),
      ).toBeVisible();
      expect(
        requests.slice(beforeReload).find((r) => r.path.endsWith("map-page"))
          ?.body.cursor,
      ).not.toBeNull();
    }
    await page.getByRole("button", { name: "Timeline", exact: true }).click();
    await expect(
      page.getByText(`${count} records in this interval`, { exact: false }),
    ).toBeVisible();
    await page.getByRole("button", { name: "Zoom in", exact: true }).click();
    await expect
      .poll(
        () =>
          requests.filter(
            (r) => r.path.endsWith("catalog-page") && r.body.created_before,
          ).length,
      )
      .toBeGreaterThan(0);
    await expect(page).toHaveURL(/timeline_before=/);
    expect(requests.some((r) => /\/artifacts\//.test(r.path))).toBeFalsy();
  });
}

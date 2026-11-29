// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from "vitest";
import type {
  GkbCatalogQuery,
  GkbCatalogResponse,
  GkbArtifactSummary,
} from "@/lib/types";
import { loadViewerPage, pageSizes } from "./paging";
const token = (offset: number, direction = "next") =>
  btoa(JSON.stringify([1, "scope", {}, [offset], direction]));
function fixture(count: number, byteBound = 100) {
  return async (q: GkbCatalogQuery): Promise<GkbCatalogResponse> => {
    const decoded = q.cursor ? JSON.parse(atob(q.cursor)) : null;
    const reverse = decoded?.[4] === "previous";
    const anchor = decoded?.[3][0] ?? 0;
    const amount = Math.min(q.limit ?? 100, byteBound);
    const start = reverse ? Math.max(0, anchor - amount) : anchor;
    const end = reverse ? anchor : Math.min(count, start + amount);
    return {
      rows: Array.from(
        { length: end - start },
        (_, i) => ({ artifact_id: `${start + i}` }) as GkbArtifactSummary,
      ),
      next_cursor: end < count ? token(end) : null,
      previous_cursor: start ? token(start, "previous") : null,
      access_path: "postgres_projection",
      capabilities: { complete: true } as GkbCatalogResponse["capabilities"],
      warnings: [],
    };
  };
}
describe("bounded viewer paging", () => {
  for (const count of [163, 1500, 10000])
    for (const limit of pageSizes) {
      it(`reaches every identity in ${count} records at size ${limit}`, async () => {
        const fetch = fixture(count);
        const ids: string[] = [];
        let cursor: string | null = null;
        do {
          const page = await loadViewerPage(
            { limit, cursor },
            new AbortController().signal,
            fetch,
          );
          expect(page.rows.length).toBeLessThanOrEqual(limit);
          ids.push(...page.rows.map((row) => row.artifact_id));
          cursor = page.next_cursor;
        } while (cursor);
        expect(ids).toEqual(Array.from({ length: count }, (_, i) => `${i}`));
      });
    }
  it("reverses whole logical pages, including byte-limited wire pages", async () => {
    for (const bound of [100, 37]) {
      const fetch = fixture(1500, bound);
      const signal = new AbortController().signal;
      const first = await loadViewerPage({ limit: 500 }, signal, fetch);
      const second = await loadViewerPage(
        { limit: 500, cursor: first.next_cursor },
        signal,
        fetch,
      );
      const back = await loadViewerPage(
        { limit: 500, cursor: second.previous_cursor },
        signal,
        fetch,
      );
      expect(back.rows).toEqual(first.rows);
      expect(back.previous_cursor).toBeNull();
    }
  });
  it("honors cancellation before another wire request", async () => {
    const c = new AbortController();
    let calls = 0;
    await expect(
      loadViewerPage({ limit: 500 }, c.signal, async (q) => {
        calls++;
        c.abort();
        return fixture(10000)(q);
      }),
    ).rejects.toThrow();
    expect(calls).toBe(1);
  });
});

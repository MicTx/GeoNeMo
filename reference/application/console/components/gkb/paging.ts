// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { GkbCatalogQuery, GkbCatalogResponse } from "@/lib/types";

export const pageSizes = [50, 100, 250, 500] as const;
export type PageSize = (typeof pageSizes)[number];
export function pageSize(value: unknown): PageSize {
  const n = Number(value);
  return pageSizes.includes(n as PageSize) ? (n as PageSize) : 100;
}
function reverseCursor(cursor?: string | null) {
  if (!cursor) return false;
  try {
    return (
      JSON.parse(atob(cursor.replace(/-/g, "+").replace(/_/g, "/")))[4] ===
      "previous"
    );
  } catch {
    return false;
  }
}

/** A logical page consists of whole wire pages; byte bounds can shorten it. */
export async function loadViewerPage(
  query: GkbCatalogQuery,
  signal: AbortSignal,
  fetchPage: (
    query: GkbCatalogQuery,
    signal: AbortSignal,
  ) => Promise<GkbCatalogResponse>,
): Promise<GkbCatalogResponse> {
  const size = pageSize(query.limit);
  const limit = size === 50 || size === 250 ? 50 : 100;
  const backwards = reverseCursor(query.cursor);
  const pages: GkbCatalogResponse[] = [];
  let cursor = query.cursor;
  for (let i = 0; i < size / limit; i++) {
    signal.throwIfAborted();
    const page = await fetchPage({ ...query, limit, cursor }, signal);
    if (backwards) pages.unshift(page);
    else pages.push(page);
    cursor = backwards ? page.previous_cursor : page.next_cursor;
    if (
      !cursor ||
      !page.rows.length ||
      page.access_path !== "postgres_projection"
    )
      break;
  }
  const first = pages[0],
    last = pages[pages.length - 1];
  return {
    ...first,
    rows: pages.flatMap((page) => page.rows),
    previous_cursor: first.previous_cursor,
    next_cursor: last.next_cursor,
    capabilities: {
      ...first.capabilities,
      complete: pages.every((page) => page.capabilities.complete),
    },
    freshness: first.freshness
      ? {
          ...first.freshness,
          complete: pages.every((page) => page.freshness?.complete),
        }
      : undefined,
    warnings: [...new Set(pages.flatMap((page) => page.warnings))],
  };
}

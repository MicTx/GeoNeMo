// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import { useLocale } from "@/components/locale-provider";
import type { GkbCatalogResponse } from "@/lib/types";
import { Button } from "@/components/ui/button";
import { Select } from "@/components/ui/select";
import { pageSize, pageSizes, type PageSize } from "./paging";

export function GkbPageControls({
  result,
  loading,
  size,
  onSize,
  onCursor,
  onRefresh,
}: {
  result: GkbCatalogResponse | null;
  loading: boolean;
  size: PageSize;
  onSize(size: PageSize): void;
  onCursor(cursor: string): void;
  onRefresh(): void;
}) {
  const { t } = useLocale();
  return (
    <nav
      aria-label={t("Viewer pages")}
      className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-border p-3"
    >
      <label className="flex items-center gap-2 text-xs">
        {t("Page size")}
        <Select
          aria-label={t("Viewer page size")}
          value={size}
          onChange={(e) => onSize(pageSize(e.target.value))}
        >
          {pageSizes.map((n) => (
            <option key={n} value={n}>
              {n}
            </option>
          ))}
        </Select>
      </label>
      <span aria-live="polite" className="text-xs text-muted-foreground">
        {loading ? t("Loading…") : ""}
        {result
          ? t("{p1} loaded · {p2}", { p1: result.rows.length, p2: result.next_cursor ? t("more results available") : t("end of results") })
          : t("No page loaded")}
      </span>
      <div className="flex gap-2">
        <Button
          variant="outline"
          disabled={loading || !result?.previous_cursor}
          onClick={() => onCursor(result?.previous_cursor ?? "")}
        >
          {t("Previous")}
        </Button>
        <Button
          variant="outline"
          disabled={loading || !result?.next_cursor}
          onClick={() => onCursor(result?.next_cursor ?? "")}
        >
          {t("Next")}
        </Button>
        <Button variant="outline" onClick={onRefresh}>
          {t("Refresh results")}
        </Button>
      </div>
    </nav>
  );
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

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
  return (
    <nav
      aria-label="Viewer pages"
      className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-border p-3"
    >
      <label className="flex items-center gap-2 text-xs">
        Page size
        <Select
          aria-label="Viewer page size"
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
        {loading ? "Loading… " : ""}
        {result
          ? `${result.rows.length} loaded · ${result.next_cursor ? "more results available" : "end of results"}`
          : "No page loaded"}
      </span>
      <div className="flex gap-2">
        <Button
          variant="outline"
          disabled={loading || !result?.previous_cursor}
          onClick={() => onCursor(result?.previous_cursor ?? "")}
        >
          Previous
        </Button>
        <Button
          variant="outline"
          disabled={loading || !result?.next_cursor}
          onClick={() => onCursor(result?.next_cursor ?? "")}
        >
          Next
        </Button>
        <Button variant="outline" onClick={onRefresh}>
          Refresh results
        </Button>
      </div>
    </nav>
  );
}

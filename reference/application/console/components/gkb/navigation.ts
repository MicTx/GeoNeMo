// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { CatalogGlobeBounds } from "@/components/catalog/CatalogGlobeCanvas";
export function setViewUrl(values: Record<string, string | null>) {
  const url = new URL(window.location.href);
  for (const [key, value] of Object.entries(values)) {
    if (value) url.searchParams.set(key, value);
    else url.searchParams.delete(key);
  }
  window.history.replaceState({}, "", url.pathname + url.search);
}
export function normalizeViewport([
  west,
  south,
  east,
  north,
]: CatalogGlobeBounds): CatalogGlobeBounds[] {
  if (![west, south, east, north].every(Number.isFinite)) return [];
  south = Math.max(-90, Math.min(90, south));
  north = Math.max(south, Math.min(90, north));
  let span = east - west;
  if (span < 0) span = ((span % 360) + 360) % 360;
  if (span >= 360) return [[-180, south, 180, north]];
  west = ((((west + 180) % 360) + 360) % 360) - 180;
  east = west + span;
  return east <= 180
    ? [[west, south, east, north]]
    : [
        [west, south, 180, north],
        [-180, south, east - 360, north],
      ];
}

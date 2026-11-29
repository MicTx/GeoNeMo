// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import { useCallback, useEffect, useState } from "react";
import type { CorpusSummary } from "@/lib/retrieval-api";

export const errorMessage = (value: unknown) => value instanceof Error ? value.message : String(value);
export const number = (value: number | null | undefined) => value == null ? "Unknown" : value.toLocaleString();
export const date = (value: number | null | undefined) => value ? new Date(value * 1000).toLocaleString() : "Not recorded";
export const datasetName = (value: CorpusSummary) => value.metadata.display_name?.trim() || value.id;
export const membership = { fixed_release: "Fixed release", fixed: "Fixed selection", maintained: "Maintained" };
export const readiness = { ready: "Searchable", partial: "Partial coverage", empty: "Not embedded", importing: "Importing", building: "Building", updating: "Updating", unknown: "Unknown", unavailable: "Unavailable" };

export function Status({ value }: { value: CorpusSummary["readiness"] }) {
  return <span className={`inline-flex items-center gap-1.5 whitespace-nowrap rounded px-2 py-1 text-xs ${value === "ready" ? "bg-accent text-accent-foreground" : "bg-muted text-muted-foreground"}`}><span aria-hidden="true">{value === "ready" ? "●" : "○"}</span>{readiness[value]}</span>;
}

/** Native history participates in Next navigation and keeps shareable filters local. */
export function useWorkspaceQuery() {
  const [query, setQuery] = useState<URLSearchParams>(new URLSearchParams());
  const [ready, setReady] = useState(false);
  useEffect(() => {
    const update = () => { setQuery(new URLSearchParams(window.location.search)); setReady(true); };
    update(); window.addEventListener("popstate", update);
    return () => window.removeEventListener("popstate", update);
  }, []);
  const update = useCallback((changes: Record<string, string | null>, replace = false) => {
    const url = new URL(window.location.href);
    for (const [key, value] of Object.entries(changes)) { if (value) url.searchParams.set(key, value); else url.searchParams.delete(key); }
    window.history[replace ? "replaceState" : "pushState"]({}, "", url);
    window.dispatchEvent(new PopStateEvent("popstate"));
  }, []);
  return { query, update, ready };
}

export function useVisibleRefresh(enabled: boolean, refresh: () => void) {
  useEffect(() => {
    if (!enabled) return;
    const timer = window.setInterval(() => { if (document.visibilityState === "visible") refresh(); }, 15000);
    return () => window.clearInterval(timer);
  }, [enabled, refresh]);
}

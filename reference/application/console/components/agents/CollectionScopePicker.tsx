// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import { useEffect, useId, useState } from "react";
import { X } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Select } from "@/components/ui/select";
import { api } from "@/lib/api";
import type { Collection } from "@/lib/types";

type CollectionPage = { items: Collection[]; next_after?: string | null };

// The listing pages by name, 64 at a time. Follow next_after until none remains,
// so a launch can choose any collection. Each continuation sorts after the last; one that
// does not would never end, so it is an error rather than a partial list.
async function listCollections(signal: AbortSignal): Promise<Collection[]> {
  const items: Collection[] = [];
  let after: string | undefined;
  for (;;) {
    const query = after ? `?limit=64&after=${encodeURIComponent(after)}` : "?limit=64";
    const result = await api<CollectionPage>(`/v1/catalog/collections${query}`, { signal });
    items.push(...result.items);
    const next = result.next_after;
    if (!next) return items;
    if (after !== undefined && next <= after) throw new Error("collection listing did not advance");
    after = next;
  }
}

export function useCollectionScope({ required = true }: { required?: boolean } = {}) {
  const [selected, setSelected] = useState<string[]>([]);
  const [available, setAvailable] = useState<string[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [revision, setRevision] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    setLoading(true);
    setError(null);
    listCollections(controller.signal)
      .then((items) => {
        if (!controller.signal.aborted) {
          setAvailable(items.filter((item) => item.status === "ready").map((item) => item.name));
        }
      })
      .catch(() => {
        if (!controller.signal.aborted) setError("Could not load collections.");
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });
    return () => controller.abort();
  }, [revision]);

  return {
    selected,
    setSelected,
    available,
    loading,
    error,
    refresh: () => { setLoading(true); setRevision((current) => current + 1); },
    valid: (!required && selected.length === 0) || (!loading && !error && selected.length > 0 && selected.every((name) => available.includes(name))),
  };
}

export function CollectionScopePicker({ scope, label = "Collections" }: {
  scope: ReturnType<typeof useCollectionScope>;
  label?: string;
}) {
  const id = useId();
  const remaining = scope.available.filter((name) => !scope.selected.includes(name));
  return <div className="space-y-2">
    <label htmlFor={id} className="block text-sm">{label}</label>
    <Select
      id={id}
      value=""
      aria-describedby={`${id}-help`}
      disabled={scope.loading || !!scope.error || !remaining.length}
      onChange={(event) => {
        const name = event.target.value;
        if (remaining.includes(name)) scope.setSelected([...scope.selected, name]);
      }}
    >
      <option value="">{scope.loading ? "Loading collections…" : scope.error ? "Collections unavailable" : !scope.available.length ? "No collections available" : !remaining.length ? "All collections selected" : "Choose a collection…"}</option>
      {remaining.map((name) => <option key={name} value={name}>{name}</option>)}
    </Select>
    <div className="flex flex-wrap gap-2">
      {scope.selected.map((name) => <span key={name} className="inline-flex items-center gap-1 rounded-md border px-2 py-1 text-xs">
        {name}{!scope.loading && !scope.error && !scope.available.includes(name) && " (unavailable)"}
        <Button type="button" variant="ghost" size="icon" className="h-5 w-5" aria-label={`Remove ${name}`} onClick={() => scope.setSelected(scope.selected.filter((value) => value !== name))}><X className="h-3 w-3" /></Button>
      </span>)}
    </div>
    <p id={`${id}-help`} className="text-xs text-muted-foreground">Selected collections fix this agent’s collection authority at launch.</p>
    {scope.error && <p role="alert" className="text-xs text-destructive">{scope.error}</p>}
    {!scope.loading && !scope.error && !scope.available.length && <p role="status" className="text-xs text-muted-foreground">No collections are available on the service.</p>}
    <Button type="button" variant="outline" size="sm" disabled={scope.loading} onClick={scope.refresh}>{scope.error ? "Retry collections" : "Refresh collections"}</Button>
  </div>;
}

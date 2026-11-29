// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import { useEffect, useState, type FormEvent } from "react";
import { retrievalApi, type Contracts } from "@/lib/retrieval-api";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Select } from "@/components/ui/select";
import { Textarea } from "@/components/ui/textarea";
import { errorMessage } from "./common";

export function CreateDataset({ contracts, onCreated, onCancel }: { contracts: Contracts; onCreated: (id: string) => void; onCancel: () => void }) {
  const [id, setId] = useState("");
  const [authority, setAuthority] = useState<"catalog" | "gkb" | "dataset">("catalog");
  const [collection, setCollection] = useState("");
  const [ids, setIds] = useState("");
  const [maintained, setMaintained] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  useEffect(() => { const q = new URLSearchParams(window.location.search); const a = q.get("authority"); if (a === "catalog" || a === "gkb" || a === "dataset") setAuthority(a); setCollection(q.get("collection") ?? ""); setIds(q.get("source") ?? ""); }, []);
  async function create(event: FormEvent) {
    event.preventDefault(); setBusy(true); setError("");
    try {
      const unique = [...new Set(ids.split("\n").map(v => v.trim()).filter(Boolean))];
      if (!maintained && (!unique.length || unique.length > 32)) throw new Error("Enter between 1 and 32 source IDs, one per line.");
      const sources = await Promise.all((maintained ? [] : unique).map(source_id => retrievalApi.resolve({ authority, source_id, ...(authority === "gkb" ? {} : { collection }) })));
      const value = await retrievalApi.create({ id: id.trim(), maintained, sources: sources.map(v => v.source) });
      onCreated(value.id);
    } catch (value) { setError(errorMessage(value)); } finally { setBusy(false); }
  }
  return <section className="rounded-lg border bg-card p-5" aria-label="Create a dataset"><h2 className="mb-4 font-medium">Create a dataset</h2>{error && <p role="alert" className="mb-3 text-sm text-destructive">{error}</p>}<form onSubmit={create}><fieldset disabled={busy} className="space-y-3">
    <div className="grid gap-3 sm:grid-cols-2"><label className="text-sm">Corpus ID<Input aria-label="New corpus ID" required pattern="[A-Za-z0-9][A-Za-z0-9_.-]*" maxLength={128} value={id} onChange={e => setId(e.target.value)} /></label><label className="text-sm">Membership<Select aria-label="Corpus membership" value={maintained ? "maintained" : "fixed"} onChange={e => setMaintained(e.target.value === "maintained")}><option value="fixed">Capture exact sources</option><option value="maintained">Maintain a source selection</option></Select></label></div>
    {!maintained ? <><div className="grid gap-3 sm:grid-cols-2"><label className="text-sm">Source family<Select aria-label="Source family" value={authority} onChange={e => setAuthority(e.target.value as typeof authority)}><option value="catalog">Catalog imagery</option><option value="gkb">Canonical GKB</option><option value="dataset" disabled={!contracts.datasets?.length}>Registered vector dataset</option></Select></label>{authority !== "gkb" && <label className="text-sm">{authority === "dataset" ? "Dataset ID" : "Collection"}<Input aria-label="Source collection" required value={collection} onChange={e => setCollection(e.target.value)} /></label>}</div><label className="block text-sm">Source IDs<Textarea aria-label="Source IDs" required value={ids} onChange={e => setIds(e.target.value)} /></label><p className="text-xs text-muted-foreground">Up to 32 exact IDs, one per line. Capturing sources and generating embeddings are separate actions.</p></> : <p className="text-sm text-muted-foreground">Create the dataset, then configure its source selection and execution setups.</p>}
    <div className="flex gap-2"><Button type="submit">{busy ? "Creating…" : "Create corpus"}</Button><Button type="button" variant="outline" onClick={onCancel}>Cancel</Button></div>
  </fieldset></form></section>;
}

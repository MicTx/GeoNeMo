// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import { useLocale } from "@/components/locale-provider";
import { useEffect, useState, type FormEvent } from "react";
import { retrievalApi, type Contracts } from "@/lib/retrieval-api";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Select } from "@/components/ui/select";
import { Textarea } from "@/components/ui/textarea";
import { issue, LocalError, message, type LocalMessage } from "@/lib/i18n/messages";

export function CreateDataset({ contracts, onCreated, onCancel }: { contracts: Contracts; onCreated: (id: string) => void; onCancel: () => void }) {
  const { t, text } = useLocale();
  const [id, setId] = useState("");
  const [authority, setAuthority] = useState<"catalog" | "gkb" | "dataset">("catalog");
  const [collection, setCollection] = useState("");
  const [ids, setIds] = useState("");
  const [maintained, setMaintained] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | LocalMessage>("");
  useEffect(() => { const q = new URLSearchParams(window.location.search); const a = q.get("authority"); if (a === "catalog" || a === "gkb" || a === "dataset") setAuthority(a); setCollection(q.get("collection") ?? ""); setIds(q.get("source") ?? ""); }, []);
  async function create(event: FormEvent) {
    event.preventDefault(); setBusy(true); setError("");
    try {
      const unique = [...new Set(ids.split("\n").map(v => v.trim()).filter(Boolean))];
      if (!maintained && (!unique.length || unique.length > 32)) throw new LocalError(message("Enter between 1 and 32 source IDs, one per line."));
      const sources = await Promise.all((maintained ? [] : unique).map(source_id => retrievalApi.resolve({ authority, source_id, ...(authority === "gkb" ? {} : { collection }) })));
      const value = await retrievalApi.create({ id: id.trim(), maintained, sources: sources.map(v => v.source) });
      onCreated(value.id);
    } catch (value) { setError(issue(value)); } finally { setBusy(false); }
  }
  return <section className="rounded-lg border bg-card p-5" aria-label={t("Create a dataset")}><h2 className="mb-4 font-medium">{t("Create a dataset")}</h2>{error && <p role="alert" className="mb-3 text-sm text-destructive">{text(error)}</p>}<form onSubmit={create}><fieldset disabled={busy} className="space-y-3">
    <div className="grid gap-3 sm:grid-cols-2"><label className="text-sm">{t("Corpus ID")}<Input aria-label={t("New corpus ID")} required pattern="[A-Za-z0-9][A-Za-z0-9_.-]*" maxLength={128} value={id} onChange={e => setId(e.target.value)} /></label><label className="text-sm">{t("Membership")}<Select aria-label={t("Corpus membership")} value={maintained ? "maintained" : "fixed"} onChange={e => setMaintained(e.target.value === "maintained")}><option value="fixed">{t("Capture exact sources")}</option><option value="maintained">{t("Maintain a source selection")}</option></Select></label></div>
    {!maintained ? <><div className="grid gap-3 sm:grid-cols-2"><label className="text-sm">{t("Source family")}<Select aria-label={t("Source family")} value={authority} onChange={e => setAuthority(e.target.value as typeof authority)}><option value="catalog">{t("Catalog imagery")}</option><option value="gkb">{t("Canonical GKB")}</option><option value="dataset" disabled={!contracts.datasets?.length}>{t("Registered vector dataset")}</option></Select></label>{authority !== "gkb" && <label className="text-sm">{authority === "dataset" ? t("Dataset ID") : t("Collection")}<Input aria-label={t("Source collection")} required value={collection} onChange={e => setCollection(e.target.value)} /></label>}</div><label className="block text-sm">{t("Source IDs")}<Textarea aria-label={t("Source IDs")} required value={ids} onChange={e => setIds(e.target.value)} /></label><p className="text-xs text-muted-foreground">{t("Up to 32 exact IDs, one per line. Capturing sources and generating embeddings are separate actions.")}</p></> : <p className="text-sm text-muted-foreground">{t("Create the dataset, then configure its source selection and execution setups.")}</p>}
    <div className="flex gap-2"><Button type="submit">{busy ? t("Creating…") : t("Create corpus")}</Button><Button type="button" variant="outline" onClick={onCancel}>{t("Cancel")}</Button></div>
  </fieldset></form></section>;
}

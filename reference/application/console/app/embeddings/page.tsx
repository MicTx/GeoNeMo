// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import { useLocale } from "@/components/locale-provider";
import { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { ArrowRight, Database, Plus, RefreshCw, Search } from "lucide-react";
import { retrievalApi, type Contracts, type CorpusDirectory } from "@/lib/retrieval-api";
import { PageShell } from "@/components/PageShell";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Select } from "@/components/ui/select";
import { CreateDataset } from "@/components/embeddings/CreateDataset";
import { datasetName, useDatasetFormat, errorMessage, membership, Status, useVisibleRefresh, useWorkspaceQuery } from "@/components/embeddings/common";

export default function EmbeddingsPage() {
  const { t } = useLocale();
  const { date, number } = useDatasetFormat();
  const router = useRouter();
  const { query, update, ready } = useWorkspaceQuery();
  const [directory, setDirectory] = useState<CorpusDirectory | null>(null);
  const [contracts, setContracts] = useState<Contracts | null>(null);
  const [search, setSearch] = useState("");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const [refresh, setRefresh] = useState(0);
  const refreshNow = useCallback(() => setRefresh(v => v + 1), []);
  const serialized = query.toString();
  const directoryQuery = new URLSearchParams(Object.fromEntries(["search", "membership", "family", "model", "readiness", "sort", "descending", "after"].filter(k => query.has(k)).map(k => [k, query.get(k)!]))).toString();
  useEffect(() => { setSearch(query.get("search") ?? ""); }, [serialized]);
  useEffect(() => { const timer = setTimeout(() => { if (ready && search !== (query.get("search") ?? "")) update({ search, after: null }, true); }, 300); return () => clearTimeout(timer); }, [search, ready, serialized, update]);
  useEffect(() => { let active = true; void retrievalApi.contracts().then(v => { if (active) setContracts(v); }).catch(e => { if (active) setError(errorMessage(e)); }); return () => { active = false; }; }, []);
  useEffect(() => {
    if (!ready) return;
    const controller = new AbortController(); let active = true;
    const params = Object.fromEntries(new URLSearchParams(directoryQuery));
    setLoading(true); setError("");
    void retrievalApi.directory(params, controller.signal).then(value => { if (active) setDirectory(value); }).catch(value => { if (active) setError(errorMessage(value)); }).finally(() => { if (active) setLoading(false); });
    return () => { active = false; controller.abort(); };
  }, [ready, directoryQuery, refresh]);
  useVisibleRefresh(Boolean(directory?.active_jobs), refreshNow);
  const showCreate = query.get("create") === "true" || query.has("source");
  return <PageShell title={t("Embedding datasets")} description={t("Discover, explore, and maintain your shared embeddings.")} actions={<><Button variant="outline" disabled={loading} onClick={refreshNow}><RefreshCw size={14} />{" " + t("Refresh")}</Button><Button disabled={!directory?.can_create || !contracts} onClick={() => update({ create: "true" })}><Plus size={14} />{" " + t("Create dataset")}</Button></>}>
    <div className="mx-auto max-w-7xl space-y-5">
      {error && <div role="alert" className="rounded-lg border p-4 text-sm text-destructive">{error}<Button variant="outline" className="ml-3" onClick={() => { update({ after: null }); refreshNow(); }}>{t("Retry from first page")}</Button></div>}
      {showCreate && contracts && directory?.can_create && <CreateDataset contracts={contracts} onCancel={() => update({ create: null, source: null })} onCreated={id => router.push(`/embeddings/datasets/${encodeURIComponent(id)}?tab=configuration`)} />}
      {showCreate && directory && !directory.can_create && <p className="text-sm text-muted-foreground">{t("Dataset creation requires execute access. Existing datasets remain available for browsing.")}</p>}
      <section className="grid grid-cols-2 divide-x divide-y rounded-lg border bg-card sm:grid-cols-4 sm:divide-y-0" aria-label={t("Dataset inventory totals")}>
        {([
          ['Datasets', directory?.total_datasets, t('Authorized inventory')],
          ['Searchable vectors', directory?.searchable_vectors, t('{p1} unknown counts · across memberships', { p1: number(directory?.unknown_vector_counts ?? 0) })],
          ['Need attention', directory?.needs_attention, t('Coverage or failed work')],
          ['My active jobs', directory?.active_jobs, t('Current account only')],
        ] as const).map(([label, value, note]) => <div className="p-4" key={label}><p className="text-xs text-muted-foreground">{t(label)}</p><p className="my-1 text-2xl font-medium tabular-nums">{directory ? number(value as number | null) : '—'}</p><p className="text-xs text-muted-foreground">{note}</p></div>)}
      </section>
      <div className="flex flex-wrap gap-2">
        <label className="relative min-w-48 flex-1"><Search size={15} className="absolute left-3 top-3 text-muted-foreground" /><Input aria-label={t("Search datasets")} placeholder={t("Search datasets, models, or IDs…")} className="pl-9" value={search} onChange={e => setSearch(e.target.value)} /></label>
        <Select aria-label={t("Membership filter")} className="w-auto" value={query.get("membership") ?? ""} onChange={e => update({ membership: e.target.value, after: null })}><option value="">{t("All memberships")}</option><option value="fixed_release">{t("Fixed release")}</option><option value="fixed">{t("Fixed selection")}</option><option value="maintained">{t("Maintained")}</option></Select>
        <Select aria-label={t("Source family filter")} className="w-auto" value={query.get("family") ?? ""} onChange={e => update({ family: e.target.value, after: null })}><option value="">{t("All source families")}</option><option value="dataset">{t("Vector datasets")}</option><option value="catalog">{t("Catalog imagery")}</option><option value="gkb">{t("GKB documents")}</option></Select>
        <Select aria-label={t("Readiness filter")} className="w-auto" value={query.get("readiness") ?? ""} onChange={e => update({ readiness: e.target.value, after: null })}><option value="">{t("All readiness")}</option><option value="ready">{t("Searchable")}</option><option value="partial">{t("Partial coverage")}</option><option value="empty">{t("Not embedded")}</option><option value="importing">{t("Importing")}</option><option value="building">{t("Building")}</option><option value="unavailable">{t("Unavailable")}</option><option value="unknown">{t("Unknown")}</option><option value="updating">{t("Updating")}</option></Select>
        <Select aria-label={t("Model filter")} className="w-auto max-w-48" value={query.get("model") ?? ""} onChange={e => update({ model: e.target.value, after: null })}><option value="">{t("All models")}</option>{[...new Set(contracts?.spaces.map(s => s.model))].map(model => <option key={model}>{model}</option>)}</Select>
        <Select aria-label={t("Sort datasets")} className="w-auto" value={query.get("sort") ?? "name"} onChange={e => update({ sort: e.target.value, descending: e.target.value === "name" ? null : "true", after: null })}><option value="name">{t("Name")}</option><option value="vectors">{t("Most vectors")}</option><option value="freshness">{t("Latest update")}</option></Select>
      </div>
      {loading && <p role="status" className="text-sm text-muted-foreground">{directory ? t("Refreshing inventory; previously loaded rows remain visible…") : t("Loading dataset inventory…")}</p>}
      {directory && <><div className="overflow-x-auto rounded-lg border bg-card"><table className="w-full text-left text-sm"><thead className="bg-muted/50 text-xs text-muted-foreground"><tr>{(['Dataset', 'Searchable vectors', 'Embedding spaces', 'Readiness & freshness', ''] as const).map((h) => <th key={h} className="px-4 py-3 font-normal">{h && t(h)}</th>)}</tr></thead><tbody>
        {directory.items.map(item => <tr key={item.id} className="border-t align-top"><td className="min-w-48 p-4"><Link href={`/embeddings/datasets/${encodeURIComponent(item.id)}`} className="font-medium hover:underline">{datasetName(item)}</Link><p className="mt-1 max-w-xs break-all text-xs text-muted-foreground">{item.id}</p><p className="mt-1 text-xs text-muted-foreground">{t(membership[item.membership])}</p>{(item.metadata.tags?.length ?? 0) > 0 && <p className="mt-1 text-xs text-muted-foreground">{item.metadata.tags?.join(' · ')}</p>}</td><td className="whitespace-nowrap p-4 tabular-nums">{number(item.searchable_vectors)}<p className="mt-1 text-xs text-muted-foreground">{number(item.source_count)} {item.source_unit}</p>{item.expected_vectors != null && <p className="mt-1 text-xs text-muted-foreground">{t("{p1} declared", { p1: number(item.expected_vectors) })}</p>}</td><td className="min-w-40 p-4">{item.spaces.length ? item.spaces.map(space => <div key={space.id} className="mb-2"><p>{space.model}</p><p className="text-xs text-muted-foreground">{t("{p1}D · {p2} · {p3} searchable", { p1: number(space.dimension), p2: space.dtype, p3: number(space.searchable_vectors) })}</p></div>) : <span className="text-muted-foreground">{t("No known space")}</span>}</td><td className="min-w-40 p-4"><Status value={item.readiness} /><p className="mt-2 text-xs text-muted-foreground">{item.maintenance_paused ? t("Maintenance paused") : t(membership[item.membership])}</p><p className="mt-1 text-xs text-muted-foreground">{date(item.last_scan_at ?? item.updated_at)}</p>{item.failed_jobs > 0 && <Link className="mt-1 block text-xs underline" href={`/embeddings/datasets/${encodeURIComponent(item.id)}?tab=activity`}>{t("{p1} failed jobs", { p1: item.failed_jobs })}</Link>}</td><td className="p-4"><Link href={`/embeddings/datasets/${encodeURIComponent(item.id)}?tab=${item.spaces.length ? 'explore' : 'configuration'}`} className="inline-flex items-center gap-1 rounded-md border px-3 py-2 text-xs hover:bg-muted">{item.spaces.length ? t("Explore") : t("Set up")}<ArrowRight size={13} /></Link></td></tr>)}
        {!directory.items.length && <tr><td colSpan={5} className="p-10 text-center text-muted-foreground"><Database className="mx-auto mb-2" size={24} />{t("No datasets match this view.")}</td></tr>}
      </tbody></table></div><div className="flex flex-wrap items-center justify-between gap-3 text-xs text-muted-foreground"><span>{t("{p1} matching datasets · observed {p2} · totals count corpus/space memberships", { p1: directory.matched_datasets, p2: date(directory.observed_at) })}</span><div className="flex gap-2">{query.has('after') && <Button variant="outline" onClick={() => update({ after: null })}>{t("First page")}</Button>}{directory.next_after && <Button variant="outline" onClick={() => update({ after: directory.next_after! })}>{t("Next page")}</Button>}</div></div></>}
    </div>
  </PageShell>;
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import { message, type LocalMessage } from "@/lib/i18n/messages";
import { useLocale } from "@/components/locale-provider";
import { useCallback, useEffect, useState, type FormEvent } from "react";
import Link from "next/link";
import { ArrowLeft, RefreshCw } from "lucide-react";
import { retrievalApi, type Contracts, type Corpus, type CorpusSummary } from "@/lib/retrieval-api";
import { PageShell } from "@/components/PageShell";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Select } from "@/components/ui/select";
import { Textarea } from "@/components/ui/textarea";
import { RetrievalWorkbench } from "@/components/RetrievalWorkbench";
import { MaintenancePanel } from "@/components/MaintenancePanel";
import { DatasetExplorer } from "./DatasetExplorer";
import { datasetName, useDatasetFormat, errorMessage, membership, Status, useVisibleRefresh, useWorkspaceQuery } from "./common";

const tabs = ['overview', 'explore', 'activity', 'configuration'] as const;

export function DatasetDetail({ corpusId }: { corpusId: string }) {
  const { t } = useLocale();
  const { date, number } = useDatasetFormat();
  const { query, update, ready } = useWorkspaceQuery();
  const [summary, setSummary] = useState<CorpusSummary | null>(null);
  const [contracts, setContracts] = useState<Contracts | null>(null);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(true);
  const [refresh, setRefresh] = useState(0);
  const refreshNow = useCallback(() => setRefresh(v => v + 1), []);
  useEffect(() => {
    let active = true; const controller = new AbortController(); setLoading(true); setError('');
    void Promise.all([retrievalApi.summary(corpusId, controller.signal), retrievalApi.contracts()]).then(([s, c]) => { if (active) { setSummary(s); setContracts(c); } }).catch(e => { if (active) setError(errorMessage(e)); }).finally(() => { if (active) setLoading(false); });
    return () => { active = false; controller.abort(); };
  }, [corpusId, refresh]);
  const current = summary?.id === corpusId ? summary : null;
  useVisibleRefresh(Boolean(current && (current.active_jobs > 0 || ['importing','building','updating'].includes(current.readiness))), refreshNow);
  const tab = tabs.includes(query.get('tab') as typeof tabs[number]) ? query.get('tab')! : 'overview';
  const spaceId = current?.spaces.some(s => s.id === query.get('space')) ? query.get('space')! : current?.spaces[0]?.id;
  const space = current?.spaces.find(s => s.id === spaceId);
  const corpus: Corpus | null = current ? { id: current.id, maintained: current.membership === 'maintained', automatic: false, revision: current.revision, manifest_id: current.manifest_id, source_watermark: current.source_watermark, counts: { sources: current.source_count } } : null;
  const scopedContracts = contracts && current ? { ...contracts, spaces: contracts.spaces.filter(s => current.spaces.some(p => p.id === s.id)), profiles: contracts.profiles.filter(p => p.spaces.every(s => current.spaces.some(c => c.id === s))) } : null;
  return <PageShell title={current ? datasetName(current) : t("Embedding dataset")} description={current?.metadata.description || corpusId} actions={<><Link className="inline-flex items-center gap-2 rounded-md border px-3 py-2 text-xs" href="/embeddings"><ArrowLeft size={14} />{t("All datasets")}</Link><Button variant="outline" disabled={loading} onClick={refreshNow}><RefreshCw size={14} />{t("Refresh")}</Button></>}>
    <div className="mx-auto max-w-7xl space-y-5">
      {error && <p role="alert" className="text-sm text-destructive">{error}{current && t("Previously loaded data may be stale.")}</p>}
      {loading && !current && <p role="status">{t("Loading dataset…")}</p>}
      {current && ready && <>
        <div className="flex flex-wrap items-center gap-3"><Status value={current.readiness} /><code className="break-all text-xs text-muted-foreground">{current.id}</code>{current.maintenance_paused && <span className="text-xs text-muted-foreground">{t("Maintenance paused")}</span>}</div>
        <section className="flex flex-wrap gap-x-8 gap-y-4" aria-label={t("Dataset counts")}>{[["vectors", number(current.searchable_vectors), t('searchable vectors')], ["sources", number(current.source_count), current.source_unit], ["retained", number(current.retained_vectors), t('retained / imported vectors')], ["revision", t(membership[current.membership]), t('Revision {p1}', { p1: current.revision })]].map(([key, value, label]) => <div key={key}><p className="text-xl font-medium tabular-nums">{value}</p><p className="mt-1 text-xs text-muted-foreground">{label}</p></div>)}</section>
        {current.spaces.length > 0 && <label className="block max-w-xl text-xs text-muted-foreground">{t("Embedding space")}<Select aria-label={t("Embedding space")} value={spaceId} onChange={e => update({ space: e.target.value, selected: null, query: null, sample: null })}>{current.spaces.map(s => <option key={s.id} value={s.id}>{t("{p1} · {p2}D · {p3} searchable · {p4}", { p1: s.model, p2: s.dimension, p3: number(s.searchable_vectors), p4: s.id.slice(-8) })}</option>)}</Select></label>}
        <div className="flex flex-wrap gap-6 border-b" role="tablist" aria-label={t("Dataset details")}>{tabs.map(id => <button key={id} id={`dataset-tab-${id}`} role="tab" aria-selected={id === tab} aria-controls="dataset-panel" className={`border-b-2 px-0 py-3 text-sm capitalize ${id === tab ? 'border-primary font-medium' : 'border-transparent text-muted-foreground'}`} onClick={() => update({ tab: id })} onKeyDown={e => { if (!['ArrowLeft','ArrowRight','Home','End'].includes(e.key)) return; e.preventDefault(); const i = tabs.indexOf(id); const next = e.key === 'Home' ? tabs[0] : e.key === 'End' ? tabs[3] : tabs[(i + (e.key === 'ArrowRight' ? 1 : 3)) % 4]; update({ tab: next }); document.getElementById(`dataset-tab-${next}`)?.focus(); }}>{t(id)}</button>)}</div>
        <section id="dataset-panel" role="tabpanel" aria-labelledby={`dataset-tab-${tab}`}>
          {tab === 'overview' && <div className="grid gap-4 lg:grid-cols-2"><section className="rounded-lg border bg-card p-5"><h2 className="font-medium">{t("Dataset overview")}</h2><dl className="mt-4 grid grid-cols-2 gap-4 text-sm">{([['Source family', current.source_families.join(', ') || t("Unknown")],['Membership', t(membership[current.membership])],['Declared vectors', number(current.expected_vectors)],['Last complete scan', date(current.last_scan_at)],['Publication / metadata update', date(current.updated_at)],['Observed', date(current.observed_at)]] as const).map(([label, value]) => <div key={label}><dt className="mb-1 text-xs text-muted-foreground">{t(label)}</dt><dd>{value}</dd></div>)}</dl><p className="mt-4 text-xs text-muted-foreground">{current.reason}</p><Button className="mt-4" onClick={() => update({ tab: 'explore' })}>{t("Explore embeddings")}</Button></section><section className="min-w-0 rounded-lg border bg-card p-5"><h2 className="font-medium">{t("Embedding contract & tools")}</h2>{space ? <><dl className="mt-4 grid grid-cols-2 gap-4 text-sm">{([['Model', space.model],['Dimensions', String(space.dimension)],['Metric', space.metric],['Precision', space.dtype],['Stored vectors', number(space.retained_vectors)],['Complete sources', number(space.complete_sources)]] as const).map(([label, value]) => <div key={label}><dt className="mb-1 text-xs text-muted-foreground">{t(label)}</dt><dd>{value}</dd></div>)}</dl><p className="mt-4 text-xs text-muted-foreground">{t("Query modes:") + " "}{space.query_types.join(', ') || t("Unavailable")}{t(". Up to {p1} results.", { p1: space.max_results }) + " "}{space.filters_supported ? t("Metadata filters supported by the retrieval API.") : t("Metadata search filters and query encoding are unavailable for this fixed release.")}</p><details className="mt-4 text-xs"><summary>{t("Model revision, preparation, and serving identity")}</summary><pre className="mt-2 whitespace-pre-wrap break-all rounded bg-muted p-3">{JSON.stringify({ weights_digest: space.weights_digest, output: space.output, preparation_id: space.preparation_id, preparation: contracts?.recipes?.find(recipe => recipe.id === space.preparation_id), manifest_id: current.manifest_id, source_watermark: current.source_watermark }, null, 2)}</pre></details></> : <p className="mt-3 text-sm text-muted-foreground">{t("No populated or configured space is recorded. Configure generation to add one. Legacy inventory may require an operator inventory update.")}</p>}</section></div>}
          {tab === 'explore' && <DatasetExplorer key={`${corpusId}:${spaceId ?? ''}`} summary={current} space={space} contracts={contracts} />}
          {tab === 'activity' && corpus && scopedContracts && <div className="space-y-4"><section className="rounded-lg border bg-card p-4 text-sm"><h2 className="font-medium">{t("Serving & maintenance")}</h2><p className="mt-2">{current.reason}</p><p className="mt-2 text-muted-foreground">{t("Last complete scan: {p1} · My active jobs: {p2} · My failed jobs: {p3}", { p1: date(current.last_scan_at), p2: current.active_jobs, p3: current.failed_jobs })}</p>{current.membership === 'fixed_release' && <p className="mt-2 text-muted-foreground">{t("{p1} of {p2} vectors imported. Fixed-release import and build operations are managed by the service operator.", { p1: number(current.retained_vectors), p2: number(current.expected_vectors) })}</p>}</section><RetrievalWorkbench corpus={corpus} contracts={scopedContracts} mode="activity" canExecute={current.can_edit} /></div>}
          {tab === 'configuration' && corpus && contracts && <div className="space-y-5"><DatasetMetadata key={corpusId} summary={current} onUpdated={setSummary} />{current.can_maintain && <MaintenancePanel corpusId={corpusId} contracts={contracts} />}{current.can_edit && current.membership !== 'fixed_release' && <RetrievalWorkbench corpus={corpus} contracts={{ ...contracts, spaces: contracts.spaces.filter(s => s.encoding_enabled || current.spaces.some(p => p.id === s.id)) }} mode="configuration" canExecute={current.can_edit} />}{current.membership === 'fixed_release' && <p className="text-sm text-muted-foreground">{t("Membership and embedding compatibility are pinned to this release.")}</p>}</div>}
        </section>
      </>}
    </div>
  </PageShell>;
}

function DatasetMetadata({ summary, onUpdated }: { summary: CorpusSummary; onUpdated: (v: CorpusSummary) => void }) {
  const { t, text: localText } = useLocale();
  const { date, number } = useDatasetFormat();
  const [name, setName] = useState(summary.metadata.display_name ?? ''); const [description, setDescription] = useState(summary.metadata.description ?? ''); const [tags, setTags] = useState(summary.metadata.tags?.join(', ') ?? '');
  const [busy, setBusy] = useState(false); const [error, setError] = useState(''); const [notice, setNotice] = useState<string | LocalMessage>('');
  async function save(e: FormEvent) { e.preventDefault(); setBusy(true); setError(''); setNotice(''); try { onUpdated(await retrievalApi.updateMetadata(summary.id, { display_name: name, description, tags: [...new Set(tags.split(',').map(v => v.trim()).filter(Boolean))] })); setNotice(message("Dataset metadata saved.")); } catch (v) { setError(errorMessage(v)); } finally { setBusy(false); } }
  return <section className="rounded-lg border bg-card p-5"><h2 className="mb-4 font-medium">{t("Dataset metadata")}</h2>{error && <p role="alert" className="mb-3 text-sm text-destructive">{error}</p>}{notice && <p role="status" className="mb-3 text-sm">{localText(notice)}</p>}<form onSubmit={save}><fieldset className="space-y-3" disabled={!summary.can_edit || busy}><label className="block text-sm">{t("Display name")}<Input value={name} maxLength={160} onChange={e => setName(e.target.value)} /></label><label className="block text-sm">{t("Description")}<Textarea value={description} maxLength={2000} onChange={e => setDescription(e.target.value)} /></label><label className="block text-sm">{t("Tags, separated by commas")}<Input value={tags} onChange={e => setTags(e.target.value)} /></label><Button type="submit">{busy ? t("Saving…") : t("Save metadata")}</Button></fieldset></form>{!summary.can_edit && <p className="mt-3 text-xs text-muted-foreground">{t("You have read-only access to this dataset.")}</p>}</section>;
}

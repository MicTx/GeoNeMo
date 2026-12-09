// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import { issue, LocalError, message, type LocalMessage, type Translator } from "@/lib/i18n/messages";
import { useLocale } from "@/components/locale-provider";
import { useEffect, useRef, useState, type FormEvent } from "react";
import { Grid2X2, List, Search, Shuffle } from "lucide-react";
import { embeddingApi, type EmbeddingSetup } from "@/lib/embedding-api";
import { retrievalApi, sourceLabel, type Artifact, type ArtifactPage, type Contracts, type CorpusSpace, type CorpusSummary, type Original, type Result, type Sample, type Search as SearchRequest, type SnapshotPage } from "@/lib/retrieval-api";
import { PageLink } from "@/components/capability-gate";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Select } from "@/components/ui/select";
import { Textarea } from "@/components/ui/textarea";
import { errorMessage, useDatasetFormat, useWorkspaceQuery } from "./common";
import { EmbeddingSourcePreview } from "./EmbeddingSourcePreview";

type Match = Result["items"][number]["matches"][number];
type Embedding = Pick<Artifact, "artifact_id" | "source" | "space_id" | "locator">;

export function DatasetExplorer({ summary, space, contracts }: { summary: CorpusSummary; space?: CorpusSpace; contracts: Contracts | null }) {
  const { t, text: localText } = useLocale();
  const { number } = useDatasetFormat();
  const { query, update, ready } = useWorkspaceQuery();
  const [page, setPage] = useState<ArtifactPage>({ items: [] });
  const [result, setResult] = useState<Result | null>(null);
  const [resultContext, setResultContext] = useState<LocalMessage | null>(null);
  const [sampleReceipt, setSampleReceipt] = useState<Sample | null>(null);
  const [error, setError] = useState<string | LocalMessage>('');
  const [loading, setLoading] = useState(false);
  const [searching, setSearching] = useState(false);
  const [original, setOriginal] = useState<Original | null>(null);
  const [originalError, setOriginalError] = useState<string | LocalMessage>('');
  const [loadingOriginal, setLoadingOriginal] = useState(false);
  const [snapshots, setSnapshots] = useState<SnapshotPage>({ items: [] });
  const [snapshotError, setSnapshotError] = useState('');
  const [setups, setSetups] = useState<EmbeddingSetup[]>([]);
  const [setup, setSetup] = useState('');
  const [setupError, setSetupError] = useState('');
  const [kind, setKind] = useState<'artifact' | 'vector' | 'text' | 'content'>('artifact');
  const [raw, setRaw] = useState('');
  const [text, setText] = useState('');
  const [mediaType, setMediaType] = useState('');
  const [file, setFile] = useState<File | null>(null);
  const [requestEpoch, setRequestEpoch] = useState(0);
  const generation = useRef(0);
  const originalGeneration = useRef(0);
  const browseGeneration = useRef(0);
  const selectedId = query.get('selected') ?? '';
  const queryId = query.get('query') ?? '';
  const seed = query.get('sample');
  const layout = query.get('view') === 'list' ? 'list' : 'grid';
  const requestedLimit = Number(query.get('limit') ?? 20);
  const limit = requestedLimit;
  const contract = contracts?.spaces.find(s => s.id === space?.id);
  const compatible = setups.filter(s => s.available && s.embedding.profile_id === contract?.execution_profile_id);
  const matches = result?.items.flatMap(item => item.matches.map(match => ({ ...match, fusionScore: item.score }))) ?? [];
  const displayed: Embedding[] = result ? matches : page.items;
  const selected = displayed.find(item => item.artifact_id === selectedId) ?? page.items.find(item => item.artifact_id === selectedId) ?? (original?.artifact_id === selectedId ? original : undefined);

  useEffect(() => {
    const context = () => {
      const params = new URLSearchParams(window.location.search);
      return JSON.stringify(['query', 'sample', 'space', 'limit', 'snapshot', 'current', 'filterField', 'filterOp', 'filterValue', 'filterType'].map(key => params.get(key)));
    };
    let previous = context();
    const invalidate = () => {
      generation.current += 1;
      setResult(null); setResultContext(null); setSearching(false); setError('');
    };
    invalidate();
    const navigate = () => { const next = context(); if (next !== previous) { previous = next; invalidate(); } };
    window.addEventListener('popstate', navigate);
    return () => { window.removeEventListener('popstate', navigate); generation.current += 1; };
  }, [summary.id, summary.manifest_id, summary.revision, space?.id]);

  useEffect(() => {
    if (!ready || !space) return;
    let active = true; const controller = new AbortController(); browseGeneration.current += 1;
    setPage({ items: [] }); setSampleReceipt(null); setError(''); setLoading(true);
    const pending = seed ? retrievalApi.sample(summary.id, space.id, seed, controller.signal).then(v => { if (active) setSampleReceipt(v); return { items: v.items }; }) : retrievalApi.artifacts(summary.id, undefined, undefined, space.id, controller.signal);
    void pending.then(v => { if (active) setPage(v); }).catch(v => { if (active) setError(issue(v)); }).finally(() => { if (active) setLoading(false); });
    return () => { active = false; controller.abort(); browseGeneration.current += 1; };
  }, [ready, summary.id, summary.manifest_id, summary.revision, space?.id, seed, requestEpoch]);
  useEffect(() => { let active = true; void retrievalApi.snapshots(summary.id).then(v => { if (active) setSnapshots(v); }).catch(v => { if (active) setSnapshotError(errorMessage(v)); }); return () => { active = false; }; }, [summary.id, summary.manifest_id]);
  useEffect(() => {
    if (!space?.query_types.some(k => k === 'text' || k === 'content')) return;
    let active = true; void embeddingApi.setups().then(v => { if (active) setSetups(v.items); }).catch(v => { if (active) setSetupError(errorMessage(v)); });
    return () => { active = false; };
  }, [space?.id]);
  useEffect(() => { originalGeneration.current += 1; setOriginal(null); setOriginalError(''); setLoadingOriginal(false); }, [selectedId]);
  useEffect(() => () => { generation.current += 1; originalGeneration.current += 1; }, []);

  async function more() {
    if (!space || !page.next_after) return; setLoading(true); setError('');
    const epoch = browseGeneration.current;
    try { const next = await retrievalApi.artifacts(summary.id, undefined, page.next_after, space.id); if (epoch === browseGeneration.current) setPage(previous => ({ ...next, items: [...previous.items, ...next.items] })); } catch (v) { if (epoch === browseGeneration.current) setError(issue(v)); } finally { if (epoch === browseGeneration.current) setLoading(false); }
  }
  async function run(retained?: string) {
    if (!space?.profile_id) return;
    let epoch = ++generation.current;
    setSearching(true); setError('');
    try {
      if (!Number.isInteger(limit) || limit < 1 || limit > space.max_results) throw new LocalError(message("Choose between 1 and {p1} results.", { p1: space.max_results }));
      let value: SearchRequest['queries'][string];
      const mode = retained ? 'artifact' : kind;
      if (!space.query_types.includes(mode)) throw new LocalError(message('This query type is unavailable for the selected space.'));
      if (mode === 'artifact') { const id = retained || queryId || page.items[0]?.artifact_id; if (!id) throw new LocalError(message('Select an embedding or enter an artifact ID first.')); value = { kind: 'artifact', artifact_id: id }; update({ query: id, space: space.id }); epoch = ++generation.current; setSearching(true); }
      else if (mode === 'vector') { const values: unknown = JSON.parse(raw); if (!Array.isArray(values) || values.length !== space.dimension || !values.every(v => typeof v === 'number' && Number.isFinite(v))) throw new LocalError(message("Enter {p1} finite numeric components.", { p1: space.dimension })); value = { kind: 'vector', values }; }
      else if (mode === 'text') value = { kind: 'text', text };
      else {
        if (!file || !mediaType || file.size > 8 * 1024 * 1024) throw new LocalError(message('Choose a compatible image/tensor file up to 8 MiB and its media type.'));
        const encoded = await new Promise<string>((resolve, reject) => { const reader = new FileReader(); reader.onerror = () => reject(new LocalError(message('Unable to read query file.'))); reader.onload = () => resolve(String(reader.result).split(',')[1]); reader.readAsDataURL(file); });
        value = { kind: 'content', media_type: mediaType, content_base64: encoded };
      }
      const encodes = mode === 'text' || mode === 'content';
      if (encodes && !compatible.some(v => v.id === setup)) throw new LocalError(message('Choose an available execution setup to encode this query.'));
      const field = query.get('filterField');
      const filters: NonNullable<SearchRequest['filters']> = [];
      if (field) {
        if (!space.filters_supported || !space.filter_fields?.includes(field)) throw new LocalError(message('The selected metadata filter is unavailable for this dataset.'));
        const op = query.get('filterOp') ?? 'eq'; const rawValue = query.get('filterValue') ?? ''; const type = query.get('filterType') ?? 'text';
        const allowed = ['eq','ne','gt','gte','lt','lte','exists'] as const;
        if (!allowed.includes(op as typeof allowed[number])) throw new LocalError(message('Unsupported filter operator.'));
        let filterValue: string | number | boolean = rawValue;
        if (op === 'exists' || type === 'boolean') { if (rawValue !== 'true' && rawValue !== 'false') throw new LocalError(message('Enter true or false for a boolean filter.')); filterValue = rawValue === 'true'; }
        else if (type === 'number') { if (!rawValue.trim() || !Number.isFinite(Number(rawValue))) throw new LocalError(message('Enter a finite number for the filter.')); filterValue = Number(rawValue); }
        filters.push({ field, op: op as typeof allowed[number], value: filterValue });
      }
      if (epoch !== generation.current) return;
      const response = await retrievalApi.search({ corpus_id: summary.id, profile_id: space.profile_id, queries: { [space.id]: value }, limit, require_current: query.get('current') === 'true', ...(filters.length ? { filters } : {}), ...(query.get('snapshot') ? { snapshot_id: query.get('snapshot')! } : {}), ...(encodes ? { execution_setup_id: setup } : {}) });
      if (epoch === generation.current) { setResult(response); setResultContext(value.kind === 'artifact' ? message("Embedding {p1}", { p1: value.artifact_id }) : message(value.kind === "vector" ? "Vector query" : value.kind === "text" ? "Text query" : "Content query")); if (retained) setKind('artifact'); }
    } catch (v) { if (epoch === generation.current) setError(issue(v)); }
    finally { if (epoch === generation.current) setSearching(false); }
  }
  async function inspect() {
    if (!selectedId || !space) return; const epoch = originalGeneration.current; setLoadingOriginal(true); setOriginalError('');
    try { const value = await retrievalApi.original(summary.id, selectedId); if (value.space_id !== space.id) throw new LocalError(message('Select this embedding’s recorded space before inspecting its original vector.')); if (epoch === originalGeneration.current) setOriginal(value); } catch (v) { if (epoch === originalGeneration.current) setOriginalError(issue(v)); } finally { if (epoch === originalGeneration.current) setLoadingOriginal(false); }
  }
  async function snapshot() {
    if (!space?.profile_id) return; setSearching(true); setSnapshotError('');
    try { const value = await retrievalApi.snapshot(summary.id, space.profile_id); update({ snapshot: value.snapshot_id }); setSnapshots(await retrievalApi.snapshots(summary.id)); } catch (v) { setSnapshotError(errorMessage(v)); } finally { setSearching(false); }
  }
  if (!space) return <div className="rounded-lg border bg-card p-6"><h2 className="font-medium">{t("No known embedding space")}</h2><p className="mt-2 text-sm text-muted-foreground">{t("Configure a space and generate embeddings to start exploring. Legacy corpus inventory may need an operator update before its spaces can be discovered.")}</p></div>;
  const title = (item: Embedding) => String(item.locator.product_name ?? sourceLabel(item.source));
  return <div className="space-y-4">
    {error && <p role="alert" className="text-sm text-destructive">{localText(error)} <Button variant="outline" onClick={() => setRequestEpoch(v => v + 1)}>{t("Retry browse")}</Button></p>}
    <form className="space-y-3 rounded-lg border bg-card p-4" onSubmit={(e: FormEvent) => { e.preventDefault(); void run(); }}><div className="flex flex-wrap items-end gap-3">
      <label className="min-w-48 flex-1 text-xs text-muted-foreground">{t("Query embedding")}<Input aria-label={t("Query embedding")} list="dataset-query-artifacts" value={queryId || page.items[0]?.artifact_id || ''} onChange={e => update({ query: e.target.value }, true)} placeholder={t("Choose an embedding below or enter its ID")} disabled={kind !== 'artifact'} /><datalist id="dataset-query-artifacts">{page.items.map(item => <option value={item.artifact_id} key={item.artifact_id}>{title(item)}</option>)}</datalist></label>
      <label className="text-xs text-muted-foreground">{t("Results")}<Input aria-label={t("Result count")} required className="w-24" type="number" min={1} max={space.max_results} value={query.get('limit') ?? '20'} onChange={e => update({ limit: e.target.value }, true)} /></label><Button type="submit" disabled={searching || !space.query_types.length}><Search size={14} />{searching ? t("Searching…") : t("Find similar")}</Button>
    </div><details><summary className="cursor-pointer text-xs text-muted-foreground">{t("Advanced query & snapshot options")}</summary><div className="mt-3 space-y-3">
      <label className="block text-sm">{t("Query type")}<Select value={kind} onChange={e => setKind(e.target.value as typeof kind)}>{space.query_types.map(k => <option value={k} key={k}>{t(({artifact:'Retained embedding', vector:'Supplied vector', text:'Text', content:'Image or tensor'} as const)[k])}</option>)}</Select></label>
      {kind === 'vector' && <label className="block text-sm">{t("Vector ({p1} components)", { p1: space.dimension })}<Textarea required value={raw} onChange={e => setRaw(e.target.value)} /></label>}
      {kind === 'text' && <label className="block text-sm">{t("Query text")}<Textarea required value={text} onChange={e => setText(e.target.value)} /></label>}
      {kind === 'content' && <><label className="block text-sm">{t("Compatible query file")}<Input type="file" required onChange={e => { const f = e.target.files?.[0] ?? null; setFile(f); setMediaType(f?.type ?? ''); }} /></label><label className="block text-sm">{t("Media type")}<Input required value={mediaType} onChange={e => setMediaType(e.target.value)} /></label><p className="text-xs text-muted-foreground">{t("The file must match this space’s preparation contract.")}</p></>}
      {(kind === 'text' || kind === 'content') && <><label className="block text-sm">{t("Execution setup")}<Select value={setup} onChange={e => setSetup(e.target.value)}><option value="">{t("Choose an execution setup")}</option>{compatible.map(s => <option key={s.id} value={s.id}>{s.name}</option>)}</Select></label>{setupError && <p role="alert">{setupError}</p>}<PageLink href="/settings/connections#embedding-setups" className="text-xs underline">{t("Configure execution setups")}</PageLink></>}
      <label className="block text-sm">{t("Snapshot")}<Select value={query.get('snapshot') ?? ''} onChange={e => update({ snapshot: e.target.value })}><option value="">{t("Current available data")}</option>{snapshots.items.filter(s => s.profile_id === space.profile_id).map(s => <option key={s.snapshot_id} value={s.snapshot_id} disabled={!s.current}>{s.snapshot_id}{s.current ? '' : t("(no longer current)")}</option>)}{query.get('snapshot') && !snapshots.items.some(s => s.snapshot_id === query.get('snapshot')) && <option value={query.get('snapshot')!}>{query.get('snapshot')}{" " + t("(from link)")}</option>}</Select></label>
      {snapshots.next_after && <Button type="button" variant="outline" onClick={() => { void retrievalApi.snapshots(summary.id, snapshots.next_after).then(v => setSnapshots(p => ({ ...v, items: [...p.items, ...v.items] }))).catch(e => setSnapshotError(errorMessage(e))); }}>{t("Load more snapshots")}</Button>}
      {summary.can_snapshot && <Button type="button" variant="outline" disabled={searching} onClick={() => void snapshot()}>{t("Create complete snapshot")}</Button>}
      {snapshotError && <p role="alert" className="text-sm text-destructive">{t("Snapshot discovery:") + " "}{snapshotError}</p>}
      <label className="flex gap-2 text-sm"><input type="checkbox" checked={query.get('current') === 'true'} onChange={e => update({ current: e.target.checked ? 'true' : null })} />{t("Require current source revisions")}</label>
      {space.filters_supported && <div className="space-y-2"><label className="block text-sm">{t("Search metadata filter")}<Select value={query.get('filterField') ?? ''} onChange={e => update({ filterField: e.target.value })}><option value="">{t("No metadata filter")}</option>{space.filter_fields?.map(field => <option key={field}>{field}</option>)}</Select></label>{query.get('filterField') && <div className="grid gap-2 sm:grid-cols-3"><label className="text-xs">{t("Operator")}<Select value={query.get('filterOp') ?? 'eq'} onChange={e => update({ filterOp: e.target.value })}>{['eq','ne','gt','gte','lt','lte','exists'].map(op => <option key={op}>{op}</option>)}</Select></label><label className="text-xs">{t("Value type")}<Select value={query.get('filterType') ?? 'text'} onChange={e => update({ filterType: e.target.value })}><option value="text">{t("Text")}</option><option value="number">{t("Number")}</option><option value="boolean">{t("Boolean")}</option></Select></label><label className="text-xs">{t("Filter value")}<Input value={query.get('filterValue') ?? ''} onChange={e => update({ filterValue: e.target.value }, true)} /></label></div>}<p className="text-xs text-muted-foreground">{t("Filters apply to the search. Inventory totals describe the dataset, not the filter matches.")}</p></div>}
    </div></details><p className="text-xs text-muted-foreground">{t("Search scope: the selected dataset and embedding space.") + " "}{space.filters_supported ? '' : t("This fixed release supports retained/supplied vectors; query encoding and metadata filters are unavailable.")}</p></form>
    <div className="grid items-start gap-4 lg:grid-cols-[minmax(0,1fr)_260px]">
      <section className="min-w-0" aria-label={t("Embedding browser")}><div className="mb-3 flex flex-wrap items-center justify-between gap-3"><div><h2 className="font-medium">{result ? t("Nearest neighbors") : t("Browse embeddings")}</h2><p className="mt-1 text-xs text-muted-foreground">{result ? t("{p1} results · {p2}", { p1: result.items.length, p2: space.metric === 'squared_l2' ? 'Squared L2 distance · lower is closer' : space.metric+' similarity · higher is closer' }) : seed ? t("Deterministic ID-window sample · seed {p1} · {p2} items · biased, not representative", { p1: seed, p2: page.items.length }) : t("Cursor-paginated originals · not a representative sample")}</p></div><div className="flex gap-1"><Button variant="outline" aria-pressed={layout === 'grid'} aria-label={t("Grid view")} onClick={() => update({ view: 'grid' })}><Grid2X2 size={14} /></Button><Button variant="outline" aria-pressed={layout === 'list'} aria-label={t("List view")} onClick={() => update({ view: 'list' })}><List size={14} /></Button></div></div>
        {loading && <p role="status" className="mb-3 text-sm">{t("Loading embeddings…")}</p>}
        {result && (result.manifest_id !== summary.manifest_id || result.membership_revision !== summary.revision) && <p className="mb-3 text-sm" role="status">{t("The dataset publication has changed since this search. Run the query again for current results.")}</p>}
        {result?.partial && <p className="mb-3 text-sm" role="status">{t("Coverage is incomplete. Results cover available indexed data.")}</p>}{result?.truncated && <p className="mb-3 text-sm">{t("Search budget reached; additional matches may exist.")}</p>}{result?.historical && <p className="mb-3 break-all text-xs">{t("Snapshot certificate: {p1}. Availability is revalidated by the service.", { p1: result.snapshot_id })}</p>}
        {result && <p className="mb-3 break-all text-xs text-muted-foreground">{t("Results for") + " "}{localText(resultContext)}{" " + t("· {p1} searchable vectors · {p2} missing source/space branches", { p1: number(result.coverage.searchable_vectors), p2: number(result.coverage.missing_source_spaces) })}</p>}
        <div className={layout === 'grid' ? 'grid grid-cols-1 gap-3 sm:grid-cols-2 2xl:grid-cols-3' : 'space-y-2'}>{displayed.map((item, i) => <button key={`${item.artifact_id}:${i}`} onClick={() => update({ selected: item.artifact_id, space: space.id })} aria-pressed={selectedId === item.artifact_id} className={`min-w-0 rounded-lg border bg-card text-left ${selectedId === item.artifact_id ? 'ring-2 ring-primary' : ''} ${layout === 'list' ? 'flex items-center gap-3 p-3' : 'overflow-hidden'}`}>
          <EmbeddingSourcePreview item={item} layout={layout} /><div className={layout === 'grid' ? 'p-3' : 'min-w-0 flex-1'}><p className="break-all text-xs font-medium">{title(item)}</p><p className="mt-1 text-xs text-muted-foreground">{String(item.locator.sensing_time ?? item.locator.modality ?? item.source.authority)}</p>{result && <p className="mt-2 text-xs tabular-nums">{metricValue(matches[i], space, t)}<span className="ml-2 text-muted-foreground">{t("Rank {p1}", { p1: matches[i].rank })}</span></p>}</div>
        </button>)}</div>
        {!displayed.length && !loading && <p className="rounded-lg border p-6 text-sm text-muted-foreground">{result ? t("No searchable matches were returned.") : t("No retained embeddings are visible on this page in this space.")}</p>}
        <div className="mt-4 flex flex-wrap gap-2">{!result && page.next_after && <Button variant="outline" disabled={loading} onClick={() => void more()}>{t("Load more embeddings")}</Button>}<Button variant="outline" disabled={loading || searching} onClick={() => { setResult(null); update({ sample: crypto.randomUUID(), space: space.id }); }}><Shuffle size={14} />{t("New sample")}</Button>{(result || seed) && <Button variant="outline" disabled={searching} onClick={() => { setResult(null); update({ sample: null }); }}>{t("Back to browsing")}</Button>}</div>
        <p className="mt-3 break-all text-xs text-muted-foreground">{t("Membership revision") + " "}{sampleReceipt?.membership_revision ?? summary.revision}{" " + t("· serving manifest") + " "}{sampleReceipt?.manifest_id ?? summary.manifest_id ?? t("Not published")}</p>
      </section>
      <aside className="min-w-0 rounded-lg border bg-card p-4" aria-label={t("Embedding inspector")}><h2 className="font-medium">{t("Embedding inspector")}</h2>{selectedId ? <><p className="mt-3 break-all text-xs">{selected ? title(selected) : selectedId}</p><dl className="mt-4 grid grid-cols-2 gap-3 text-xs">{Object.entries({ Dimensions: space.dimension, Precision: space.dtype, Latitude: selected?.locator.center_lat, Longitude: selected?.locator.center_lon, 'Sensing time': selected?.locator.sensing_time, 'Chip size': selected?.locator.chip_size, Row: selected?.locator.row }).filter(([, v]) => v != null).map(([k, v]) => <div key={k}><dt className="mb-1 text-muted-foreground">{k}</dt><dd className="break-all">{String(v)}</dd></div>)}</dl><Button className="mt-4 w-full" disabled={searching || !space.query_types.includes('artifact')} onClick={() => void run(selectedId)}>{t("Find similar to this embedding")}</Button>{selected?.source.authority === 'gkb' && <PageLink className="mt-3 block text-xs underline" href={`/gkb/${encodeURIComponent(selected.source.source_id)}`}>{t("Inspect source document")}</PageLink>}<details className="mt-4 text-xs"><summary>{t("Provenance")}</summary><pre className="mt-2 whitespace-pre-wrap break-all rounded bg-muted p-3">{JSON.stringify(selected ?? { artifact_id: selectedId }, null, 2)}</pre></details><Button variant="outline" className="mt-4 w-full" disabled={loadingOriginal} onClick={() => void inspect()}>{loadingOriginal ? t("Loading original…") : t("Load original vector")}</Button>{originalError && <p role="alert" className="mt-2 text-xs text-destructive">{localText(originalError)}</p>}{original && <details open className="mt-3 text-xs"><summary>{t("Original vector & checksums")}</summary><p className="my-2">{t("{p1} components · norm {p2}", { p1: original.values.length, p2: Math.sqrt(original.values.reduce((sum, v) => sum + v*v, 0)).toFixed(6) })}</p><pre className="max-h-72 overflow-auto whitespace-pre-wrap break-all rounded bg-muted p-3">{JSON.stringify(original, null, 2)}</pre></details>}</> : <p className="mt-3 text-sm text-muted-foreground">{t("Select an embedding to inspect its source, location, and provenance.")}</p>}</aside>
    </div>
  </div>;
}

function metricValue(match: Match, space: CorpusSpace, t: Translator) {
  return space.score_kind === 'negative_distance' ? t("Distance {p1}", { p1: (-match.score).toFixed(5) }) : t("Similarity {p1}", { p1: match.score.toFixed(5) });
}

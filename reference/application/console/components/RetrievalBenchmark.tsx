// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import { message, type LocalMessage, type MessageKey } from "@/lib/i18n/messages";
import { useLocale } from "@/components/locale-provider";
import { useEffect, useRef, useState } from "react";
import { ServiceApiError } from "@/lib/api";
import {
  retrievalApi, sourceLabel, type ArtifactPage, type Contracts,
  type Corpus, type CorpusPage,
} from "@/lib/retrieval-api";
import {
  BenchmarkError, DEFAULT_OPTIONS, TIMING_STAGES, benchmarkExport, benchmarkPorts,
  runBenchmark, validateOptions, verifyTarget, type BenchmarkOptions,
  type FailureCode, type Health, type Progress, type Summary, type TimingStage, type Verification,
} from "@/lib/retrieval-benchmark";
import { Button } from "./ui/button";
import { Input } from "./ui/input";
import { Select } from "./ui/select";
import { Card, CardContent, CardHeader, CardTitle } from "./ui/card";

const failures: Record<FailureCode, MessageKey> = {
  unauthorized: "Sign in again to access embeddings.",
  forbidden: "Your account does not have permission to use these embeddings.",
  unavailable: "The embedding API is unavailable. Try again later.",
  timeout: "The request timed out. Try again or choose a longer request timeout.",
  transport: "The API could not be reached. Check your connection and try again.",
  invalid_response: "The response did not match the selected embedding contract. Verify again.",
  incomplete_coverage: "Coverage is incomplete or changed. Wait for the corpus to be ready, then verify again.",
  checksum_mismatch: "The stored fingerprint did not match its checksum. Verification failed.",
  self_match_missing: "The search did not find this fingerprint or an identical copy. Verification failed.",
  selection_changed: "The selection changed. Verify the new selection before running.",
};
function failure(value: unknown) {
  if (value instanceof BenchmarkError) return message(failures[value.code]);
  if (value instanceof ServiceApiError) {
    if (value.status === 401) return message(failures.unauthorized);
    if (value.status === 403) return message(failures.forbidden);
    if (value.status >= 500) return message(failures.unavailable);
  }
  return message(failures.transport);
}
const milliseconds = (value: number | null) => value === null ? "—" : `${value.toFixed(2)} ms`;

const stageLabels: Record<TimingStage, MessageKey> = {
  api: "API total", auth: "Authentication", registry: "Registry database",
  query_vector: "Query vector lookup", ann: "ANN index search", metadata: "Result metadata",
};

/** A manual, bounded API exercise using the current Console session. */
export function RetrievalBenchmark() {
  const { t, intlLocale, text: localText } = useLocale();
  const [contracts, setContracts] = useState<Contracts | null>(null);
  const [corpora, setCorpora] = useState<CorpusPage>({ items: [] });
  const [corpusId, setCorpusId] = useState("");
  const [corpus, setCorpus] = useState<Corpus | null>(null);
  const [artifacts, setArtifacts] = useState<ArtifactPage>({ items: [] });
  const [artifactId, setArtifactId] = useState("");
  const [profileId, setProfileId] = useState("");
  const [health, setHealth] = useState<Health | null>(null);
  const [options, setOptions] = useState<BenchmarkOptions>({ ...DEFAULT_OPTIONS });
  const [verified, setVerified] = useState<Verification | null>(null);
  const [progress, setProgress] = useState<Progress | null>(null);
  const [finished, setFinished] = useState<{ verification: Verification; options: BenchmarkOptions; summary: Summary } | null>(null);
  const [activity, setActivity] = useState<"verify" | "run" | null>(null);
  const [stopping, setStopping] = useState(false);
  const [loading, setLoading] = useState(true);
  const [loadingCorpus, setLoadingCorpus] = useState(false);
  const [paging, setPaging] = useState(false);
  const [error, setError] = useState<string | null | LocalMessage>(null);
  const [refresh, setRefresh] = useState(0);
  const operation = useRef(0);
  const controller = useRef<AbortController | null>(null);
  const mounted = useRef(true);
  const corpusGeneration = useRef(0);
  const discoveryGeneration = useRef(0);

  function invalidate() {
    ++operation.current;
    controller.current?.abort();
    controller.current = null;
    setVerified(null);
    setFinished(null);
    setProgress(null);
    setActivity(null);
    setStopping(false);
    setError(null);
  }
  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
      ++operation.current;
      ++corpusGeneration.current;
      ++discoveryGeneration.current;
      controller.current?.abort();
    };
  }, []);
  useEffect(() => {
    const generation = ++discoveryGeneration.current;
    const probe = new AbortController();
    setLoading(true);
    void Promise.all([retrievalApi.contracts(), retrievalApi.corpora()])
      .then(([schema, page]) => {
        if (!mounted.current || generation !== discoveryGeneration.current) return;
        setContracts(schema);
        setCorpora(page);
        setCorpusId(page.items[0]?.id ?? "");
      })
      .catch(value => {
        if (mounted.current && generation === discoveryGeneration.current) setError(failure(value));
      })
      .finally(() => {
        if (mounted.current && generation === discoveryGeneration.current) setLoading(false);
      });
    void benchmarkPorts.health(probe.signal).then(value => {
      if (mounted.current && generation === discoveryGeneration.current) setHealth(value);
    }).catch(() => {
      if (mounted.current && generation === discoveryGeneration.current) setHealth(null);
    });
    return () => { ++discoveryGeneration.current; probe.abort(); };
  }, [refresh]);
  useEffect(() => {
    const generation = ++corpusGeneration.current;
    setCorpus(null);
    setArtifacts({ items: [] });
    setArtifactId("");
    setProfileId("");
    if (!corpusId) { setLoadingCorpus(false); return; }
    setLoadingCorpus(true);
    void Promise.all([retrievalApi.corpus(corpusId), retrievalApi.artifacts(corpusId)])
      .then(([value, page]) => {
        if (!mounted.current || generation !== corpusGeneration.current) return;
        setCorpus(value);
        setArtifacts(page);
      })
      .catch(value => {
        if (mounted.current && generation === corpusGeneration.current) setError(failure(value));
      })
      .finally(() => {
        if (mounted.current && generation === corpusGeneration.current) setLoadingCorpus(false);
      });
    return () => { ++corpusGeneration.current; };
  }, [corpusId, refresh]);

  // Prefer chip-level results for imported L2A data, while ordinary model spaces
  // can use their configured source grouping. Fused multi-space profiles do not
  // describe a single stored fingerprint and remain unavailable here.
  function matchingProfiles(spaceId?: string) {
    return (contracts?.profiles ?? []).filter(item =>
      (item.group_by === "representation" || item.group_by === "source") &&
      item.spaces.length === 1 && item.spaces[0] === spaceId)
      .sort((left, right) => Number(right.group_by === "representation") - Number(left.group_by === "representation"));
  }
  const compatibleArtifacts = artifacts.items.filter(item =>
    matchingProfiles(item.space_id).length > 0 && contracts?.spaces.some(space => space.id === item.space_id));
  const artifact = compatibleArtifacts.find(item => item.artifact_id === artifactId);
  const space = contracts?.spaces.find(item => item.id === artifact?.space_id);
  const profiles = matchingProfiles(space?.id);
  const profile = profiles.find(item => item.id === profileId);
  const expected = corpus?.counts.expected_vectors ?? corpus?.counts.searchable_vectors;
  const hasExpected = typeof expected === "number" && Number.isSafeInteger(expected) && expected > 0;
  const target = corpus && artifact && space && profile ? { corpus, artifact, space, profile } : null;

  async function more(kind: "corpora" | "artifacts") {
    const discovery = discoveryGeneration.current;
    const generation = corpusGeneration.current;
    setPaging(true);
    setError(null);
    try {
      if (kind === "corpora" && corpora.next_after) {
        const page = await retrievalApi.corpora(corpora.next_after);
        if (mounted.current && discovery === discoveryGeneration.current)
          setCorpora(previous => ({ ...page, items: [...new Map([...previous.items, ...page.items].map(item => [item.id, item])).values()] }));
      } else if (kind === "artifacts" && artifacts.next_after) {
        const page = await retrievalApi.artifacts(corpusId, undefined, artifacts.next_after);
        if (mounted.current && generation === corpusGeneration.current)
          setArtifacts(previous => ({ ...page, items: [...new Map([...previous.items, ...page.items].map(item => [item.artifact_id, item])).values()] }));
      }
    } catch (value) {
      if (mounted.current && generation === corpusGeneration.current) setError(failure(value));
    } finally { if (mounted.current) setPaging(false); }
  }
  async function verify() {
    if (!target) return;
    invalidate();
    const generation = operation.current;
    const active = new AbortController();
    controller.current = active;
    setActivity("verify");
    let timedOut = false;
    const timeout = setTimeout(() => { timedOut = true; active.abort(); }, 30000);
    try {
      const result = await verifyTarget(target, benchmarkPorts, active.signal);
      if (!mounted.current || generation !== operation.current) return;
      if (active.signal.aborted) { setError(message(failures.timeout)); return; }
      setVerified(result);
      setHealth(result.health);
    } catch (value) {
      if (mounted.current && generation === operation.current)
        setError(timedOut ? message(failures.timeout) : failure(value));
    } finally {
      clearTimeout(timeout);
      if (mounted.current && generation === operation.current) { setActivity(null); controller.current = null; }
    }
  }
  async function run() {
    if (!verified || activity) return;
    try { validateOptions(options); if (!Number.isInteger(options.timeoutMs / 1000)) throw new Error("Whole seconds required"); }
    catch { setError(message("Use 1–100 requests, concurrency 1–8, and a request timeout of 1–180 seconds, all whole numbers.")); return; }
    const generation = ++operation.current;
    const active = new AbortController();
    controller.current = active;
    const runOptions = { ...options };
    setActivity("run"); setStopping(false); setError(null); setFinished(null); setProgress(null);
    try {
      const summary = await runBenchmark(verified, runOptions, benchmarkPorts, active.signal, value => {
        if (mounted.current && generation === operation.current) setProgress(value);
      });
      if (mounted.current && generation === operation.current)
        setFinished({ verification: verified, options: runOptions, summary });
    } catch (value) {
      if (mounted.current && generation === operation.current) setError(failure(value));
    } finally {
      if (mounted.current && generation === operation.current) { setActivity(null); setStopping(false); controller.current = null; }
    }
  }
  function download() {
    if (!finished) return;
    const content = benchmarkExport(finished.verification, finished.options, finished.summary);
    const url = URL.createObjectURL(new Blob([JSON.stringify(content, null, 2)], { type: "application/json" }));
    const link = document.createElement("a");
    link.href = url; link.download = "geonemo-embedding-benchmark.json";
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 0);
  }
  const counts = finished?.summary.counts ?? progress;
  return (
    <div className="max-w-5xl space-y-4">
      <p className="text-sm text-muted-foreground">{t("An embedding is a number fingerprint. Choose one, verify that it is intact and searchable, then click Run. Nothing runs in the background.")}</p>
      {error && <p role="alert" className="notice error">{localText(error)}</p>}
      <Card>
        <CardHeader><CardTitle>{t("1. Choose a fingerprint")}</CardTitle></CardHeader>
        <CardContent className="space-y-3">
          <p role="status">{t("Service:") + " "}{health ? `${health.ready ? "ready" : "not ready"} · ${health.status}` : t("readiness unavailable")}</p>
          {health?.status === "degraded" && <p className="text-amber-700">{t("The service reports degraded health. A ready service can still pass embedding checks; this does not clear other service warnings.")}</p>}
          {loading && <p role="status">{t("Loading embedding contracts and corpora…")}</p>}
          <label className="block text-sm">{t("Corpus")}
            <Select aria-label={t("Corpus")} value={corpusId} disabled={loading || paging} onChange={event => { invalidate(); setCorpusId(event.target.value); }}>
              <option value="">{t("Choose a corpus")}</option>
              {corpora.items.map(item => <option key={item.id} value={item.id}>{item.id}</option>)}
            </Select>
          </label>
          {!loading && !corpora.items.length && <p>{t("No corpora are available to this account.")}</p>}
          {corpora.next_after && <Button variant="outline" disabled={paging || Boolean(activity)} onClick={() => void more("corpora")}>{t("Load more corpora")}</Button>}
          {loadingCorpus && <p role="status">{t("Loading retained fingerprints…")}</p>}
          <label className="block text-sm">{t("Stored fingerprint")}
            <Select aria-label={t("Retained embedding")} value={artifactId} disabled={loadingCorpus || paging} onChange={event => {
              invalidate(); setArtifactId(event.target.value);
              const next = artifacts.items.find(item => item.artifact_id === event.target.value);
              const matching = matchingProfiles(next?.space_id)[0];
              setProfileId(matching?.id ?? "");
            }}>
              <option value="">{t("Choose a fingerprint")}</option>
              {compatibleArtifacts.map(item => <option key={item.artifact_id} value={item.artifact_id}>{sourceLabel(item.source)} · {item.artifact_id}</option>)}
            </Select>
          </label>
          {!loadingCorpus && corpus && !compatibleArtifacts.length && <p>{t("No compatible retained fingerprints on this page. A single-space source or representation profile is required.")}</p>}
          {artifacts.next_after && <Button variant="outline" disabled={paging || Boolean(activity)} onClick={() => void more("artifacts")}>{t("Load more fingerprints")}</Button>}
          <label className="block text-sm">{t("Retrieval profile")}
            <Select aria-label={t("Retrieval profile")} value={profileId} disabled={!artifact} onChange={event => { invalidate(); setProfileId(event.target.value); }}>
              <option value="">{t("Choose a matching profile")}</option>
              {profiles.map(item => <option key={item.id} value={item.id}>{item.id}</option>)}
            </Select>
          </label>
          {artifact && space && <div className="rounded border p-3 text-sm space-y-1">
            <p>{t("Selected source:") + " "}{sourceLabel(artifact.source)}</p>
            <p className="break-all">{t("Fingerprint: {p1}", { p1: artifact.artifact_id })}</p>
            <p className="break-all">{t("Space: {p1} · {p2} · {p3} dimensions · {p4}", { p1: space.id, p2: space.model, p3: space.dimension, p4: artifact.dtype })}</p>
          </div>}
          {corpus && <p>{t("Expected coverage:") + " "}{hasExpected ? t("{p1} vectors", { p1: expected.toLocaleString(intlLocale) }) : t("unknown; a published positive vector total is required")}{typeof corpus.counts.expected_sources === "number" ? t("· {p1} sources", { p1: corpus.counts.expected_sources.toLocaleString(intlLocale) }) : ""}</p>}
          <div className="flex flex-wrap gap-2">
            <Button disabled={!target || !hasExpected || Boolean(activity) || loadingCorpus} onClick={() => void verify()}>{activity === "verify" ? t("Verifying…") : t("Verify embeddings")}</Button>
            <Button variant="outline" disabled={Boolean(activity) || loading || paging} onClick={() => { invalidate(); setRefresh(value => value + 1); }}>{t("Refresh discovery")}</Button>
          </div>
          {verified && <div role="status" className="rounded border border-green-600 p-3 text-sm">
            <p>{t("PASS — full coverage: {p1} vectors.", { p1: verified.expectedVectors.toLocaleString(intlLocale) })}</p>
            <p>{t("Original checksum verified. Stored-fingerprint and supplied-vector searches found the fingerprint or an identical copy.")}</p>
            <p>{t("Verification queries: stored") + " "}{milliseconds(verified.artifactQueryMs)}{" " + t("· supplied") + " "}{milliseconds(verified.vectorQueryMs)}.</p>
          </div>}
        </CardContent>
      </Card>
      <Card>
        <CardHeader><CardTitle>{t("2. Run a small benchmark")}</CardTitle></CardHeader>
        <CardContent className="space-y-3">
          <p className="text-sm text-muted-foreground">{t("End-to-end search latency includes browser request dispatch, Console, API, network, response download and JSON parsing. Verification happens before this run; no requests in the run are excluded as warmup. Repeated searches test API behavior, not scientific relevance or a performance guarantee.")}</p>
          <fieldset disabled={Boolean(activity)} className="grid gap-3 sm:grid-cols-3">
            <label className="block text-sm">{t("Requests (1–100)")}<Input aria-label={t("Requests")} type="number" min={1} max={100} step={1} value={Number.isNaN(options.requests) ? "" : options.requests} onChange={event => setOptions(value => ({ ...value, requests: event.target.valueAsNumber }))} /></label>
            <label className="block text-sm">{t("Concurrency (1–8)")}<Input aria-label={t("Concurrency")} type="number" min={1} max={8} step={1} value={Number.isNaN(options.concurrency) ? "" : options.concurrency} onChange={event => setOptions(value => ({ ...value, concurrency: event.target.valueAsNumber }))} /></label>
            <label className="block text-sm">{t("Timeout in seconds (1–180)")}<Input aria-label={t("Request timeout seconds")} type="number" min={1} max={180} step={1} value={Number.isNaN(options.timeoutMs) ? "" : options.timeoutMs / 1000} onChange={event => setOptions(value => ({ ...value, timeoutMs: event.target.valueAsNumber * 1000 }))} /></label>
          </fieldset>
          <div className="flex flex-wrap gap-2">
            <Button disabled={!verified || Boolean(activity)} onClick={() => void run()}>{activity === "run" ? t("Running…") : t("Run benchmark")}</Button>
            {activity === "run" && <Button variant="outline" disabled={stopping} onClick={() => { setStopping(true); controller.current?.abort(); }}>{stopping ? t("Stopping…") : t("Stop sending requests")}</Button>}
          </div>
          <p className="text-xs text-muted-foreground">{t("Stop prevents new requests and aborts browser waits. Work already received by the server may continue. There are no automatic retries.")}</p>
          {counts && <div role="status" className="rounded border p-3 text-sm space-y-1">
            <p>{finished ? t("Run finished") : t("Progress")}{t(": {p1} succeeded · {p2} failed · {p3} cancelled · {p4} not started · {p5} requested.", { p1: counts.succeeded, p2: counts.failed, p3: counts.cancelled, p4: counts.notStarted, p5: counts.requested })}</p>
            {finished && <>
              <p>{t("End-to-end search latency: p50") + " "}{milliseconds(finished.summary.latencyMs.p50)} · p95 {milliseconds(finished.summary.latencyMs.p95)}</p>
              <p>{t("Min") + " "}{milliseconds(finished.summary.latencyMs.min)}{" " + t("· max") + " "}{milliseconds(finished.summary.latencyMs.max)}{" " + t("· {p1} successful requests/second · {p2} seconds elapsed.", { p1: finished.summary.successfulRequestsPerSecond.toFixed(2), p2: (finished.summary.elapsedMs / 1000).toFixed(2) })}</p>
              <p>{t("{p1} matches returned across successful searches · 10 neighbors requested per search.", { p1: finished.summary.returnedMatches })}</p>
              <p>{t("Started {p1} · finished {p2}.", { p1: finished.summary.startedAt, p2: finished.summary.finishedAt })}</p>
              <p>{t("Percentiles use nearest rank and successful requests only ({p1} samples).", { p1: counts.succeeded })}</p>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <caption className="text-left py-2">{t("Server timing breakdown")}</caption>
                  <thead><tr><th className="pr-3">{t("Stage")}</th><th className="pr-3">p50</th><th className="pr-3">p95</th><th className="pr-3">{t("Min / max")}</th><th>{t("Measured / successful")}</th></tr></thead>
                  <tbody>{TIMING_STAGES.map(stage => {
                    const timing = finished.summary.stagesMs[stage];
                    return <tr key={stage}><th className="pr-3 font-normal">{t(stageLabels[stage])}</th><td className="pr-3">{milliseconds(timing.p50)}</td><td className="pr-3">{milliseconds(timing.p95)}</td><td className="pr-3">{milliseconds(timing.min)} / {milliseconds(timing.max)}</td><td>{timing.samples} / {counts.succeeded}{timing.unavailable > 0 ? t("({p1} unavailable)", { p1: timing.unavailable }) : ""}</td></tr>;
                  })}</tbody>
                </table>
              </div>
              <p className="text-xs text-muted-foreground">{t("API total ends when the API starts its response and includes serialization, but excludes response download. Stages are inclusive and may overlap: query vector lookup and result metadata can include registry database work. Do not add stages. Missing timings are unavailable, not zero. The difference from end-to-end time also includes browser, Console, transport and unmeasured work; it is not a network measurement.")}</p>
              {Object.entries(finished.summary.failures).map(([code, count]) => <p key={code}>{count}{" " + t("failed: {p1}", { p1: failures[code as FailureCode] })}</p>)}
            </>}
          </div>}
          {finished && <Button variant="outline" onClick={download}>{t("Download JSON")}</Button>}
        </CardContent>
      </Card>
    </div>
  );
}

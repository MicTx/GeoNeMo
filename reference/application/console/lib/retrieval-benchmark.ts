// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { api, ServiceApiError } from "./api";
import type { Artifact, Corpus, Original, Profile, Result, Search, Space } from "./retrieval-api";

export type Health = { ready: boolean; status: string };
export type Target = { corpus: Corpus; space: Space; profile: Profile; artifact: Artifact };
export type BenchmarkOptions = { requests: number; concurrency: number; timeoutMs: number };
export type FailureCode = "unauthorized" | "forbidden" | "unavailable" | "timeout" | "transport" | "invalid_response" | "incomplete_coverage" | "checksum_mismatch" | "self_match_missing" | "selection_changed";
export type Counts = { requested: number; started: number; succeeded: number; failed: number; cancelled: number; notStarted: number };
export type Progress = Counts;
export const TIMING_STAGES = ["api", "auth", "registry", "query_vector", "ann", "metadata"] as const;
export type TimingStage = typeof TIMING_STAGES[number];
export type StageTimings = Partial<Record<TimingStage, number>>;
export type ResponseTiming = { stagesMs: StageTimings; correlationId?: string };
export type LatencyDistribution = { p50: number | null; p95: number | null; min: number | null; max: number | null };
export type RequestSample = ResponseTiming & { outcome: "succeeded" | "failed" | "cancelled"; elapsedMs: number };
export type StageDistribution = LatencyDistribution & { samples: number; unavailable: number };
export type Summary = {
  startedAt: string;
  finishedAt: string;
  returnedMatches: number;
  counts: Counts;
  elapsedMs: number;
  successfulRequestsPerSecond: number;
  latencyMs: LatencyDistribution;
  stagesMs: Record<TimingStage, StageDistribution>;
  samples: RequestSample[];
  failures: Partial<Record<FailureCode, number>>;
};
export type Verification = {
  target: Target;
  health: Health;
  expectedVectors: number;
  expectedSources: number | null;
  manifestId: string;
  membershipRevision: number;
  vectorDigest: string;
  originalChecksumVerified: true;
  selfOrDuplicateVerified: true;
  artifactQueryMs: number;
  vectorQueryMs: number;
};
export type Ports = {
  health(signal: AbortSignal): Promise<Health>;
  original(corpus: string, artifact: string, signal: AbortSignal): Promise<Original>;
  search(body: Search, signal: AbortSignal, onTiming?: (timing: ResponseTiming) => void): Promise<Result>;
};

// Accept only our bounded numeric contract. Descriptions and unknown metrics never reach exports.
export function parseServerTiming(header: string | null): StageTimings {
  const result: StageTimings = {};
  if (!header || header.length > 8192) return result;
  const seen = new Set<string>();
  for (const metric of header.split(",").slice(0, 32)) {
    const name = metric.trim().split(";", 1)[0];
    if (!TIMING_STAGES.includes(name as TimingStage)) continue;
    const stage = name as TimingStage;
    if (seen.has(stage)) { delete result[stage]; continue; }
    seen.add(stage);
    const match = /^\s*[a-z_]+\s*;\s*dur=([0-9]+(?:\.[0-9]+)?)\s*$/.exec(metric);
    if (!match) continue;
    const value = Number(match[1]);
    if (Number.isFinite(value) && value >= 0 && value <= 3_600_000) result[stage] = value;
  }
  return result;
}
function safeTiming(timing: ResponseTiming): ResponseTiming {
  const stagesMs: StageTimings = {};
  for (const stage of TIMING_STAGES) {
    const value = timing.stagesMs[stage];
    if (typeof value === "number" && Number.isFinite(value) && value >= 0 && value <= 3_600_000) stagesMs[stage] = value;
  }
  const correlationId = typeof timing.correlationId === "string" && /^(?:[a-f0-9]{32}|[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12})$/i.test(timing.correlationId) ? timing.correlationId : undefined;
  return { stagesMs, ...(correlationId ? { correlationId } : {}) };
}
function distribution(values: number[]): LatencyDistribution {
  const sorted = [...values].sort((a, b) => a - b);
  const percentile = (fraction: number) => sorted.length ? sorted[Math.ceil(fraction * sorted.length) - 1] : null;
  return { p50: percentile(0.5), p95: percentile(0.95), min: sorted[0] ?? null, max: sorted.at(-1) ?? null };
}

export const DEFAULT_OPTIONS: BenchmarkOptions = { requests: 10, concurrency: 1, timeoutMs: 30_000 };
const messages: Record<FailureCode, string> = {
  unauthorized: "Sign in again to access embeddings.",
  forbidden: "Your account cannot access this corpus.",
  unavailable: "The Services API is unavailable or not ready.",
  timeout: "The request exceeded its time limit.",
  transport: "The API connection failed.",
  invalid_response: "The selection, benchmark settings, or API response is invalid.",
  incomplete_coverage: "Search did not cover the complete current corpus.",
  checksum_mismatch: "The retained vector checksum did not match.",
  self_match_missing: "Search did not find the query or an identical vector.",
  selection_changed: "The selected corpus changed. Verify it again.",
};
export class BenchmarkError extends Error {
  constructor(readonly code: FailureCode) {
    super(messages[code]);
    this.name = "BenchmarkError";
  }
}
function failure(error: unknown): FailureCode {
  if (error instanceof BenchmarkError) return error.code;
  if (error instanceof ServiceApiError) {
    if (error.status === 401) return "unauthorized";
    if (error.status === 403) return "forbidden";
    if (error.status >= 500) return "unavailable";
    return "invalid_response";
  }
  return error instanceof DOMException && error.name === "TimeoutError" ? "timeout" : "transport";
}
function assert(value: unknown, code: FailureCode = "invalid_response"): asserts value {
  if (!value) throw new BenchmarkError(code);
}
const positive = (value: unknown): value is number => Number.isSafeInteger(value) && Number(value) > 0;
const identifier = (value: unknown): value is string => typeof value === "string" && /^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$/.test(value);
const digest = (value: unknown): value is string => typeof value === "string" && /^[a-f0-9]{64}$/.test(value);

export function validateOptions(options: BenchmarkOptions): void {
  assert(positive(options.requests) && options.requests <= 100);
  assert(positive(options.concurrency) && options.concurrency <= 8);
  assert(Number.isSafeInteger(options.timeoutMs) && options.timeoutMs >= 1_000 && options.timeoutMs <= 180_000);
}

// Race even a transport that does not cooperate with AbortSignal, and always remove listeners.
async function bounded<T>(operation: (signal: AbortSignal) => Promise<T>, parent: AbortSignal, timeoutMs: number): Promise<T> {
  parent.throwIfAborted();
  const controller = new AbortController();
  const abort = () => controller.abort(parent.reason);
  parent.addEventListener("abort", abort, { once: true });
  const timeout = setTimeout(() => controller.abort(new DOMException("Request timed out", "TimeoutError")), timeoutMs);
  let rejectAbort: (() => void) | undefined;
  try {
    return await Promise.race([
      new Promise<T>((_, reject) => {
        rejectAbort = () => reject(controller.signal.reason);
        controller.signal.addEventListener("abort", rejectAbort, { once: true });
      }),
      operation(controller.signal),
    ]);
  } finally {
    clearTimeout(timeout);
    parent.removeEventListener("abort", abort);
    if (rejectAbort) controller.signal.removeEventListener("abort", rejectAbort);
  }
}

function selection(target: Target): { vectors: number; sources: number | null; manifest: string } {
  const { corpus, artifact, space, profile } = target;
  assert(identifier(corpus.id) && identifier(space.id) && identifier(profile.id) && identifier(artifact.artifact_id));
  assert(positive(space.dimension));
  assert(artifact.space_id === space.id && profile.spaces.length === 1 && profile.spaces[0] === space.id);
  assert(profile.group_by === "representation" || profile.group_by === "source");
  assert(digest(artifact.vector_digest) && (artifact.dtype === "float32" || artifact.dtype === "float64"));
  assert(artifact.dimension == null || artifact.dimension === space.dimension);
  const vectors = corpus.counts.expected_vectors ?? corpus.counts.searchable_vectors;
  assert(positive(vectors), "incomplete_coverage");
  if (corpus.counts.searchable_vectors !== undefined)
    assert(corpus.counts.searchable_vectors === vectors, "incomplete_coverage");
  assert(identifier(corpus.manifest_id) && Number.isSafeInteger(corpus.revision) && corpus.revision >= 0, "incomplete_coverage");
  const sources = corpus.counts.sources ?? null;
  assert(sources === null || positive(sources));
  return { vectors, sources, manifest: corpus.manifest_id };
}

async function originalDigest(original: Original, target: Target): Promise<string> {
  const { artifact, space } = target;
  assert(original.space_id === space.id && original.dimension === space.dimension);
  assert(original.dtype === artifact.dtype && digest(original.vector_digest));
  assert(Array.isArray(original.values) && original.values.length === space.dimension);
  const width = original.dtype === "float32" ? 4 : 8;
  const bytes = new ArrayBuffer(width * original.values.length);
  const view = new DataView(bytes);
  original.values.forEach((value, index) => {
    assert(typeof value === "number" && Number.isFinite(value));
    if (width === 4) {
      view.setFloat32(index * width, value, true);
      assert(Number.isFinite(view.getFloat32(index * width, true)));
    } else view.setFloat64(index * width, value, true);
  });
  const hash = await crypto.subtle.digest("SHA-256", bytes);
  const checksum = Array.from(new Uint8Array(hash), (value) => value.toString(16).padStart(2, "0")).join("");
  assert(checksum === original.vector_digest, "checksum_mismatch");
  return checksum;
}

function query(target: Target, values?: number[]): Search {
  return {
    corpus_id: target.corpus.id,
    profile_id: target.profile.id,
    queries: { [target.space.id]: values ? { kind: "vector", values } : { kind: "artifact", artifact_id: target.artifact.artifact_id } },
    limit: 10,
    require_current: true,
  };
}
function validateResult(result: Result, verified: Pick<Verification, "target" | "expectedVectors" | "expectedSources" | "manifestId" | "membershipRevision">) {
  const { target } = verified;
  assert(result && typeof result === "object");
  assert(result.profile_id === target.profile.id && result.manifest_id === verified.manifestId && result.membership_revision === verified.membershipRevision && result.source_watermark === target.corpus.source_watermark, "selection_changed");
  assert(result.partial === false && result.truncated === false && result.historical === false && result.snapshot_id === null, "incomplete_coverage");
  assert(result.coverage && typeof result.coverage === "object", "incomplete_coverage");
  assert(result.coverage.searchable_vectors === verified.expectedVectors && result.coverage.missing_source_spaces === 0, "incomplete_coverage");
  assert(positive(result.coverage.eligible_sources), "incomplete_coverage");
  if (verified.expectedSources !== null) assert(result.coverage.eligible_sources === verified.expectedSources, "incomplete_coverage");
  assert(Array.isArray(result.items));
  const matches = result.items.flatMap((item) => {
    assert(item && typeof item.score === "number" && Number.isFinite(item.score) && Array.isArray(item.matches));
    return item.matches;
  });
  assert(matches.length > 0 && matches.length <= 10);
  if (target.profile.group_by === "representation") assert(matches.length === Math.min(10, verified.expectedVectors));
  for (const match of matches)
    assert(match && identifier(match.artifact_id) && match.space_id === target.space.id && positive(match.rank) && typeof match.score === "number" && Number.isFinite(match.score));
  assert(new Set(matches.map((match) => match.artifact_id)).size === matches.length);
  return matches;
}

export async function verifyTarget(target: Target, ports: Ports, signal: AbortSignal): Promise<Verification> {
  try {
    const selected = selection(target);
    const health = await bounded((child) => ports.health(child), signal, DEFAULT_OPTIONS.timeoutMs);
    assert(health.ready === true && typeof health.status === "string", "unavailable");
    const original = await bounded((child) => ports.original(target.corpus.id, target.artifact.artifact_id, child), signal, DEFAULT_OPTIONS.timeoutMs);
    assert(original.artifact_id === target.artifact.artifact_id && original.vector_digest === target.artifact.vector_digest);
    const vectorDigest = await originalDigest(original, target);
    signal.throwIfAborted();
    const verified: Verification = {
      target: structuredClone(target), health: { ready: health.ready, status: health.status },
      expectedVectors: selected.vectors, expectedSources: selected.sources,
      manifestId: selected.manifest, membershipRevision: target.corpus.revision,
      vectorDigest, originalChecksumVerified: true, selfOrDuplicateVerified: true,
      artifactQueryMs: 0, vectorQueryMs: 0,
    };
    for (const kind of ["artifact", "vector"] as const) {
      const started = performance.now();
      const result = await bounded((child) => ports.search(query(target, kind === "vector" ? original.values : undefined), child), signal, DEFAULT_OPTIONS.timeoutMs);
      verified[kind === "artifact" ? "artifactQueryMs" : "vectorQueryMs"] = performance.now() - started;
      const matches = validateResult(result, verified);
      if (!matches.some((match) => match.artifact_id === target.artifact.artifact_id)) {
        const duplicate = await bounded((child) => ports.original(target.corpus.id, matches[0].artifact_id, child), signal, DEFAULT_OPTIONS.timeoutMs);
        assert(duplicate.artifact_id === matches[0].artifact_id && await originalDigest(duplicate, target) === vectorDigest, "self_match_missing");
      }
    }
    signal.throwIfAborted();
    return verified;
  } catch (error) {
    if (signal.aborted) throw signal.reason;
    throw new BenchmarkError(failure(error));
  }
}

export async function runBenchmark(verified: Verification, options: BenchmarkOptions, ports: Ports, signal: AbortSignal, onProgress?: (progress: Progress) => void): Promise<Summary> {
  validateOptions(options);
  selection(verified.target);
  const counts: Counts = { requested: options.requests, started: 0, succeeded: 0, failed: 0, cancelled: 0, notStarted: options.requests };
  const failures: Summary["failures"] = {};
  const samples: RequestSample[] = [];
  const startedAt = new Date().toISOString();
  let returnedMatches = 0;
  const started = performance.now();
  const progress = () => onProgress?.({ ...counts });
  progress();
  async function worker() {
    while (!signal.aborted && counts.started < options.requests) {
      counts.started++;
      counts.notStarted--;
      progress();
      const requestStarted = performance.now();
      let timing: ResponseTiming = { stagesMs: {} };
      try {
        const result = await bounded((child) => ports.search(query(verified.target), child, (value) => { timing = safeTiming(value); }), signal, options.timeoutMs);
        const elapsed = performance.now() - requestStarted;
        const matches = validateResult(result, verified);
        assert(Number.isFinite(elapsed) && elapsed >= 0);
        samples.push({ ...timing, outcome: "succeeded", elapsedMs: elapsed });
        returnedMatches += matches.length;
        counts.succeeded++;
      } catch (error) {
        samples.push({ ...timing, outcome: signal.aborted ? "cancelled" : "failed", elapsedMs: Math.max(0, performance.now() - requestStarted) });
        if (signal.aborted) counts.cancelled++;
        else {
          counts.failed++;
          const code = failure(error);
          failures[code] = (failures[code] ?? 0) + 1;
        }
      }
      progress();
    }
  }
  await Promise.all(Array.from({ length: Math.min(options.concurrency, options.requests) }, worker));
  const elapsedMs = Math.max(0, performance.now() - started);
  const successful = samples.filter(sample => sample.outcome === "succeeded");
  const stagesMs = Object.fromEntries(TIMING_STAGES.map(stage => {
    const values = successful.flatMap(sample => sample.stagesMs[stage] === undefined ? [] : [sample.stagesMs[stage]!]);
    return [stage, { ...distribution(values), samples: values.length, unavailable: successful.length - values.length }];
  })) as Record<TimingStage, StageDistribution>;
  return {
    startedAt, finishedAt: new Date().toISOString(), returnedMatches,
    counts: { ...counts }, elapsedMs,
    successfulRequestsPerSecond: elapsedMs > 0 ? counts.succeeded / (elapsedMs / 1000) : 0,
    latencyMs: distribution(successful.map(sample => sample.elapsedMs)),
    stagesMs, samples,
    failures,
  };
}

export function benchmarkExport(verified: Verification, options: BenchmarkOptions, summary: Summary): object {
  const { target } = verified;
  return {
    schema: "geonemo.retrieval-benchmark.v1", scope: "browser-console-api-round-trip",
    started_at: summary.startedAt, finished_at: summary.finishedAt, returned_matches: summary.returnedMatches,
    query: { kind: "artifact", limit: 10 },
    corpus_id: target.corpus.id, space_id: target.space.id, profile_id: target.profile.id,
    dimension: target.space.dimension, dtype: target.artifact.dtype,
    expected_vectors: verified.expectedVectors, expected_sources: verified.expectedSources,
    manifest_id: verified.manifestId, membership_revision: verified.membershipRevision,
    checks: { original_checksum: true, artifact_known_neighbor: true, vector_known_neighbor: true, full_coverage: true },
    options: { requests: options.requests, concurrency: options.concurrency, timeout_ms: options.timeoutMs },
    counts: { requested: summary.counts.requested, started: summary.counts.started, succeeded: summary.counts.succeeded, failed: summary.counts.failed, cancelled: summary.counts.cancelled, not_started: summary.counts.notStarted },
    elapsed_ms: summary.elapsedMs, successful_requests_per_second: summary.successfulRequestsPerSecond,
    latency_ms: { p50: summary.latencyMs.p50, p95: summary.latencyMs.p95, min: summary.latencyMs.min, max: summary.latencyMs.max },
    timing: {
      end_to_end_boundary: "browser request dispatch through complete response JSON parsing",
      server_boundary: "API request entry through response start, including serialization; excludes response body transfer",
      stage_semantics: "stages are inclusive and can overlap: api includes all API work; query_vector and metadata can include registry; do not add stages or subtract aggregate percentiles",
      distribution_scope: "successful requests only; missing stages are unavailable, never zero",
      stage_ms: Object.fromEntries(TIMING_STAGES.map(stage => {
        const item = summary.stagesMs[stage];
        return [stage, { p50: item.p50, p95: item.p95, min: item.min, max: item.max, samples: item.samples, unavailable: item.unavailable }];
      })),
      requests: summary.samples.map(sample => ({
        outcome: sample.outcome, elapsed_ms: sample.elapsedMs,
        stage_ms: safeTiming(sample).stagesMs,
        ...(safeTiming(sample).correlationId ? { correlation_id: safeTiming(sample).correlationId } : {}),
      })),
    },
    failures: Object.fromEntries(Object.keys(messages).flatMap((code) => summary.failures[code as FailureCode] ? [[code, summary.failures[code as FailureCode]]] : [])),
    service: { ready: verified.health.ready, status: ["ready", "degraded", "failed", "unknown", "disabled"].includes(verified.health.status) ? verified.health.status : "unknown" },
  };
}

export const benchmarkPorts: Ports = {
  health: (signal) => api<Health>("/v1/health/ready", { signal }),
  original: (corpus, artifact, signal) => api<Original>(`/v1/retrieval/corpora/${encodeURIComponent(corpus)}/artifacts/${encodeURIComponent(artifact)}?require_current=true`, { signal }),
  search: (body, signal, onTiming) => api<Result>("/v1/retrieval/search", { method: "POST", body: JSON.stringify(body), signal }, "default", response => onTiming?.({
    stagesMs: parseServerTiming(response.headers.get("server-timing")),
    correlationId: response.headers.get("x-correlation-id") ?? undefined,
  })),
};

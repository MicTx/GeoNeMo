// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { createHash, webcrypto } from "node:crypto";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ServiceApiError } from "./api";
import type { Original, Result } from "./retrieval-api";
import { BenchmarkError, benchmarkExport, benchmarkPorts, DEFAULT_OPTIONS, parseServerTiming, runBenchmark, validateOptions, verifyTarget, type Ports, type Target, type Verification } from "./retrieval-benchmark";

function checksum(values: number[], dtype: "float32" | "float64" = "float32") {
  const bytes = Buffer.alloc(values.length * (dtype === "float32" ? 4 : 8));
  values.forEach((value, index) => dtype === "float32" ? bytes.writeFloatLE(value, index * 4) : bytes.writeDoubleLE(value, index * 8));
  return createHash("sha256").update(bytes).digest("hex");
}
function fixture(dtype: "float32" | "float64" = "float32") {
  const original: Original = {
    artifact_id: "artifact-0", representation_id: "representation-0", space_id: "space-1", recipe_id: "recipe-1",
    dimension: 2, dtype, values: [0.25, -0.5], vector_digest: checksum([0.25, -0.5], dtype),
    source: { authority: "dataset", source_id: "source-private", revision: "revision-1", media_type: "application/parquet", metadata_json: '{"path":"/private/secret"}' },
    locator: { path: "/private/locator" }, origin: "external",
  };
  const { values: _values, ...artifact } = original;
  const target: Target = {
    corpus: { id: "corpus-1", maintained: false, automatic: false, revision: 1, source_watermark: "release-1", manifest_id: "manifest-1", counts: { sources: 2, expected_vectors: 10, searchable_vectors: 10 } },
    space: { id: "space-1", model: "fixture", dimension: 2, output: "raw", encoding_enabled: false, execution_profile_id: null },
    profile: { id: "profile-1", spaces: ["space-1"], group_by: "representation" }, artifact,
  };
  const result: Result = {
    items: Array.from({ length: 10 }, (_, index) => ({ id: `item-${index}`, score: 1 / (index + 1), matches: [{ artifact_id: `artifact-${index}`, representation_id: `representation-${index}`, space_id: "space-1", source: original.source, locator: original.locator, origin: "external", rank: index + 1, score: 1 - index / 10 }] })),
    profile_id: "profile-1", manifest_id: "manifest-1", membership_revision: 1, source_watermark: "release-1", coverage: { searchable_vectors: 10, eligible_sources: 2, missing_source_spaces: 0 },
    historical: false, snapshot_id: null, partial: false, truncated: false, fusion: "reciprocal_rank_fusion",
  };
  const ports: Ports = {
    health: vi.fn(async () => ({ ready: true, status: "degraded" })),
    original: vi.fn(async () => structuredClone(original)),
    search: vi.fn(async () => structuredClone(result)),
  };
  const verified: Verification = { target, health: { ready: true, status: "degraded" }, expectedVectors: 10, expectedSources: 2, manifestId: "manifest-1", membershipRevision: 1, vectorDigest: original.vector_digest, originalChecksumVerified: true, selfOrDuplicateVerified: true, artifactQueryMs: 0, vectorQueryMs: 0 };
  return { original, target, result, ports, verified };
}
beforeEach(() => vi.stubGlobal("crypto", webcrypto));
afterEach(() => { vi.useRealTimers(); vi.restoreAllMocks(); vi.unstubAllGlobals(); });

describe("retained-vector verification", () => {
  it.each(["float32", "float64"] as const)("checks actual little-endian %s bytes and both queries without hiding degraded readiness", async (dtype) => {
    const { target, ports } = fixture(dtype);
    const verified = await verifyTarget(target, ports, new AbortController().signal);
    expect(verified.originalChecksumVerified).toBe(true);
    expect(verified.health).toEqual({ ready: true, status: "degraded" });
    expect(ports.search).toHaveBeenCalledTimes(2);
    expect(vi.mocked(ports.search).mock.calls.map(([body]) => body.queries["space-1"].kind)).toEqual(["artifact", "vector"]);
    expect(JSON.stringify(verified)).not.toContain('"values"');
  });
  it("verifies and benchmarks source grouping without requiring ten distinct sources", async () => {
    const { target, ports, result } = fixture();
    target.corpus.maintained = true;
    target.corpus.counts = { sources: 1, searchable_vectors: 10 };
    target.profile.group_by = "source";
    target.space.encoding_enabled = true;
    target.space.execution_profile_id = "configured-model";
    result.coverage.eligible_sources = 1;
    result.items = result.items.slice(0, 1);
    ports.search = vi.fn(async () => result);
    const verified = await verifyTarget(target, ports, new AbortController().signal);
    expect(verified.originalChecksumVerified).toBe(true);
    expect(vi.mocked(ports.search).mock.calls.map(([body]) => body.queries["space-1"].kind)).toEqual(["artifact", "vector"]);
    const summary = await runBenchmark(verified, { requests: 3, concurrency: 2, timeoutMs: 1000 }, ports, new AbortController().signal);
    expect(summary.counts).toEqual({ requested: 3, started: 3, succeeded: 3, failed: 0, cancelled: 0, notStarted: 0 });
    expect(summary.returnedMatches).toBe(3);
    expect(ports.search).toHaveBeenCalledTimes(5);
    expect(ports.original).toHaveBeenCalledTimes(1);
  });
  it("rejects a checksum mismatch", async () => {
    const { target, ports, original } = fixture();
    ports.original = vi.fn(async () => ({ ...original, values: [1, 1] }));
    await expect(verifyTarget(target, ports, new AbortController().signal)).rejects.toMatchObject({ code: "checksum_mismatch" });
    expect(ports.search).not.toHaveBeenCalled();
  });
  it.each([NaN, Infinity, 1e100])("rejects nonfinite or overflowing float32 component %s", async (value) => {
    const { target, ports, original } = fixture();
    ports.original = vi.fn(async () => ({ ...original, values: [value, 0] }));
    await expect(verifyTarget(target, ports, new AbortController().signal)).rejects.toBeInstanceOf(BenchmarkError);
    expect(ports.search).not.toHaveBeenCalled();
  });
  it("rejects mismatched dimensions, dtype, and profile before a search", async () => {
    for (const mismatch of ["dimension", "dtype", "profile"] as const) {
      const { target, ports, original } = fixture();
      if (mismatch === "dimension") ports.original = vi.fn(async () => ({ ...original, dimension: 3 }));
      if (mismatch === "dtype") ports.original = vi.fn(async () => ({ ...original, dtype: "float64" as const }));
      if (mismatch === "profile") target.profile.spaces = ["other-space"];
      await expect(verifyTarget(target, ports, new AbortController().signal)).rejects.toMatchObject({ code: "invalid_response" });
      expect(ports.search).not.toHaveBeenCalled();
    }
  });
  it("requires a published positive expected count", async () => {
    const { target, ports } = fixture();
    target.corpus.counts = { sources: 2 };
    await expect(verifyTarget(target, ports, new AbortController().signal)).rejects.toMatchObject({ code: "incomplete_coverage" });
    expect(ports.health).not.toHaveBeenCalled();
  });
  it.each(["partial", "vectors", "sources", "missing", "historical", "truncated"])("rejects %s coverage", async (kind) => {
    const { target, ports, result } = fixture();
    if (kind === "partial") result.partial = true;
    if (kind === "vectors") result.coverage.searchable_vectors--;
    if (kind === "sources") result.coverage.eligible_sources--;
    if (kind === "missing") result.coverage.missing_source_spaces = 1;
    if (kind === "historical") result.historical = true;
    if (kind === "truncated") result.truncated = true;
    ports.search = vi.fn(async () => result);
    await expect(verifyTarget(target, ports, new AbortController().signal)).rejects.toMatchObject({ code: "incomplete_coverage" });
  });
  it.each(["manifest", "revision", "watermark"])("rejects current %s drift", async (kind) => {
    const { target, ports, result } = fixture();
    if (kind === "manifest") result.manifest_id = "manifest-2";
    if (kind === "revision") result.membership_revision++;
    if (kind === "watermark") result.source_watermark = "other";
    ports.search = vi.fn(async () => result);
    await expect(verifyTarget(target, ports, new AbortController().signal)).rejects.toMatchObject({ code: "selection_changed" });
  });
  it("accepts identical-vector ties after verifying a bounded duplicate fetch", async () => {
    const { target, ports, original, result } = fixture();
    result.items[0].matches[0].artifact_id = "duplicate-0";
    ports.search = vi.fn(async () => result);
    ports.original = vi.fn(async (_corpus, artifact) => ({ ...original, artifact_id: artifact }));
    await expect(verifyTarget(target, ports, new AbortController().signal)).resolves.toMatchObject({ selfOrDuplicateVerified: true });
    expect(ports.original).toHaveBeenCalledTimes(3);
  });
  it("rejects a valid unrelated nearest vector", async () => {
    const { target, ports, original, result } = fixture();
    result.items[0].matches[0].artifact_id = "different-0";
    ports.search = vi.fn(async () => result);
    ports.original = vi.fn(async (_corpus, artifact) => artifact === "artifact-0" ? original : { ...original, artifact_id: artifact, values: [1, 0], vector_digest: checksum([1, 0]) });
    await expect(verifyTarget(target, ports, new AbortController().signal)).rejects.toMatchObject({ code: "self_match_missing" });
  });
  it("sanitizes auth failures and does not search an unready service", async () => {
    const { target, ports } = fixture();
    ports.health = vi.fn(async () => { throw new ServiceApiError("SECRET /private/path", 403); });
    await expect(verifyTarget(target, ports, new AbortController().signal)).rejects.toMatchObject({ code: "forbidden", message: "Your account cannot access this corpus." });
    ports.health = vi.fn(async () => ({ ready: false, status: "failed" }));
    await expect(verifyTarget(target, ports, new AbortController().signal)).rejects.toMatchObject({ code: "unavailable" });
    expect(ports.search).not.toHaveBeenCalled();
  });
});

describe("bounded benchmark", () => {
  it.each([{ requests: 0 }, { requests: 101 }, { requests: 1.5 }, { concurrency: 0 }, { concurrency: 9 }, { timeoutMs: 0 }, { timeoutMs: 180001 }])("rejects settings %j before dispatch", async (override) => {
    const { verified, ports } = fixture();
    const options = { ...DEFAULT_OPTIONS, ...override };
    expect(() => validateOptions(options)).toThrow(BenchmarkError);
    await expect(runBenchmark(verified, options, ports, new AbortController().signal)).rejects.toBeInstanceOf(BenchmarkError);
    expect(ports.search).not.toHaveBeenCalled();
  });
  it("never exceeds requested count or concurrency and emits monotonic copied progress", async () => {
    const { verified, ports, result } = fixture();
    let active = 0, peak = 0;
    ports.search = vi.fn(async () => {
      active++;
      peak = Math.max(peak, active);
      await new Promise((resolve) => setTimeout(resolve, 1));
      active--;
      return result;
    });
    const progress: number[] = [];
    const summary = await runBenchmark(verified, { requests: 7, concurrency: 3, timeoutMs: 1000 }, ports, new AbortController().signal, (value) => { progress.push(value.started); value.started = 999; });
    expect(peak).toBe(3);
    expect(ports.search).toHaveBeenCalledTimes(7);
    expect(summary.counts).toEqual({ requested: 7, started: 7, succeeded: 7, failed: 0, cancelled: 0, notStarted: 0 });
    expect(summary.returnedMatches).toBe(70);
    expect(Number.isFinite(Date.parse(summary.startedAt)) && Date.parse(summary.finishedAt) >= Date.parse(summary.startedAt)).toBe(true);
    expect(progress).toEqual([...progress].sort((a, b) => a - b));
    expect(ports.original).not.toHaveBeenCalled();
  });
  it("does not send work after pre-cancellation", async () => {
    const { verified, ports } = fixture();
    const controller = new AbortController(); controller.abort();
    const summary = await runBenchmark(verified, DEFAULT_OPTIONS, ports, controller.signal);
    expect(ports.search).not.toHaveBeenCalled();
    expect(summary.counts).toMatchObject({ started: 0, notStarted: 10, cancelled: 0 });
    expect(summary.latencyMs.p50).toBeNull();
  });
  it("cancels in-flight uncooperative transports without dispatching queued requests", async () => {
    const { verified, ports } = fixture();
    const signals: AbortSignal[] = [];
    ports.search = vi.fn((_body, signal) => { signals.push(signal); return new Promise<Result>(() => {}); });
    const controller = new AbortController();
    const pending = runBenchmark(verified, { ...DEFAULT_OPTIONS, concurrency: 2 }, ports, controller.signal);
    expect(ports.search).toHaveBeenCalledTimes(2);
    controller.abort();
    const summary = await pending;
    expect(signals.every((signal) => signal.aborted)).toBe(true);
    expect(summary.counts).toEqual({ requested: 10, started: 2, succeeded: 0, failed: 0, cancelled: 2, notStarted: 8 });
  });
  it("counts timeout separately from cancellation and never retries", async () => {
    vi.useFakeTimers();
    const { verified, ports } = fixture();
    ports.search = vi.fn(() => new Promise<Result>(() => {}));
    const pending = runBenchmark(verified, { requests: 2, concurrency: 2, timeoutMs: 1000 }, ports, new AbortController().signal);
    await vi.advanceTimersByTimeAsync(1001);
    const summary = await pending;
    expect(summary.counts).toMatchObject({ started: 2, failed: 2, cancelled: 0 });
    expect(summary.failures).toEqual({ timeout: 2 });
    expect(ports.search).toHaveBeenCalledTimes(2);
  });
  it("computes successful-only nearest-rank percentiles and successful throughput", async () => {
    vi.useFakeTimers();
    const { verified, ports, result } = fixture();
    let index = 0;
    ports.search = vi.fn(async () => {
      const current = index++;
      await new Promise((resolve) => setTimeout(resolve, (current + 1) * 10));
      if (current === 1) throw new ServiceApiError("PRIVATE", 503);
      return result;
    });
    const pending = runBenchmark(verified, { requests: 4, concurrency: 1, timeoutMs: 1000 }, ports, new AbortController().signal);
    await vi.advanceTimersByTimeAsync(200);
    const summary = await pending;
    expect(summary.counts).toMatchObject({ succeeded: 3, failed: 1 });
    expect(summary.latencyMs).toEqual({ p50: 30, p95: 40, min: 10, max: 40 });
    expect(summary.elapsedMs).toBe(100);
    expect(summary.successfulRequestsPerSecond).toBe(30);
    expect(summary.failures).toEqual({ unavailable: 1 });
  });
  it("validates coverage on every response rather than reporting fast failures as successes", async () => {
    const { verified, ports, result } = fixture();
    ports.search = vi.fn(async () => ({ ...result, partial: true }));
    const summary = await runBenchmark(verified, { ...DEFAULT_OPTIONS, requests: 2 }, ports, new AbortController().signal);
    expect(summary.counts).toMatchObject({ succeeded: 0, failed: 2 });
    expect(summary.failures).toEqual({ incomplete_coverage: 2 });
  });
  it.each(["nan", "wrong_space", "duplicate", "missing_match"])("rejects invalid match shape %s", async (kind) => {
    const { verified, ports, result } = fixture();
    if (kind === "nan") result.items[0].matches[0].score = NaN;
    if (kind === "wrong_space") result.items[0].matches[0].space_id = "other";
    if (kind === "duplicate") result.items[1].matches[0].artifact_id = result.items[0].matches[0].artifact_id;
    if (kind === "missing_match") result.items.pop();
    ports.search = vi.fn(async () => result);
    const summary = await runBenchmark(verified, { ...DEFAULT_OPTIONS, requests: 1 }, ports, new AbortController().signal);
    expect(summary.counts).toMatchObject({ succeeded: 0, failed: 1 });
    expect(summary.failures).toEqual({ invalid_response: 1 });
  });
  it("exports only allowed aggregate fields even when API data and errors contain private material", async () => {
    const { verified, ports } = fixture();
    ports.search = vi.fn(async () => { throw new ServiceApiError("secret-token /private/error", 503); });
    verified.health.status = "secret-health";
    const summary = await runBenchmark(verified, { ...DEFAULT_OPTIONS, requests: 1 }, ports, new AbortController().signal);
    Object.assign(summary.failures, { "secret-error": 1 });
    const exported = benchmarkExport(verified, DEFAULT_OPTIONS, summary);
    const serialized = JSON.stringify(exported);
    for (const forbidden of ["secret", "/private", "source-private", "vector_digest", "values", "locator", "metadata_json", "Authorization"])
      expect(serialized).not.toContain(forbidden);
    expect(exported).toMatchObject({ schema: "geonemo.retrieval-benchmark.v1", query: { kind: "artifact", limit: 10 }, returned_matches: 0, started_at: summary.startedAt, finished_at: summary.finishedAt, service: { ready: true, status: "unknown" }, failures: { unavailable: 1 } });
  });
  it("uses only the existing relative BFF routes and forwards cancellation", async () => {
    const controller = new AbortController();
    const fetchMock = vi.fn<typeof fetch>(async () => new Response("{}"));
    vi.stubGlobal("fetch", fetchMock);
    await benchmarkPorts.health(controller.signal);
    await benchmarkPorts.original("corpus-1", "artifact-1", controller.signal);
    expect(fetchMock.mock.calls[0]).toMatchObject(["/api/services/v1/health/ready", { signal: controller.signal, cache: "no-store" }]);
    expect(fetchMock.mock.calls[1][0]).toBe("/api/services/v1/retrieval/corpora/corpus-1/artifacts/artifact-1?require_current=true");
  });
});


describe("retrieval timing contract", () => {
  it("accepts only bounded known numeric stages and rejects ambiguity", () => {
    expect(parseServerTiming("api;dur=41.25, auth;dur=0, registry;dur=4.5, query_vector;dur=8, ann;dur=12, metadata;dur=3")).toEqual({ api: 41.25, auth: 0, registry: 4.5, query_vector: 8, ann: 12, metadata: 3 });
    expect(parseServerTiming('api;dur=-1, ann;dur=NaN, metadata;dur=Infinity, registry;dur=999999999, query_vector;dur=1;desc="private", private;dur=3')).toEqual({});
    expect(parseServerTiming("ann;dur=2, ann;dur=3, ann;dur=4")).toEqual({});
    expect(parseServerTiming(null)).toEqual({});
    expect(parseServerTiming(" ".repeat(8193))).toEqual({});
  });
  it("retains matched individual request timings and computes only available successful stage samples", async () => {
    vi.useFakeTimers();
    const { verified, ports, result } = fixture();
    let index = 0;
    ports.search = vi.fn(async (_body, _signal, onTiming) => {
      const current = index++;
      await new Promise(resolve => setTimeout(resolve, (current + 1) * 10));
      if (current === 1) {
        onTiming?.({ stagesMs: { api: 7, ann: 2 }, correlationId: "secret /private" });
        throw new ServiceApiError("private", 503);
      }
      if (current === 0) onTiming?.({ stagesMs: { api: 8, ann: 2 }, correlationId: "12345678-1234-1234-1234-123456789abc" });
      if (current === 2) onTiming?.({ stagesMs: { api: 20, ann: NaN, metadata: -1 }, correlationId: "12345678123412341234123456789abc" });
      return result;
    });
    const pending = runBenchmark(verified, { requests: 4, concurrency: 1, timeoutMs: 1000 }, ports, new AbortController().signal);
    await vi.advanceTimersByTimeAsync(200);
    const summary = await pending;
    expect(summary.latencyMs).toEqual({ p50: 30, p95: 40, min: 10, max: 40 });
    expect(summary.stagesMs.api).toEqual({ p50: 8, p95: 20, min: 8, max: 20, samples: 2, unavailable: 1 });
    expect(summary.stagesMs.ann).toEqual({ p50: 2, p95: 2, min: 2, max: 2, samples: 1, unavailable: 2 });
    expect(summary.stagesMs.metadata).toEqual({ p50: null, p95: null, min: null, max: null, samples: 0, unavailable: 3 });
    expect(summary.samples.map(sample => [sample.outcome, sample.elapsedMs])).toEqual([["succeeded", 10], ["failed", 20], ["succeeded", 30], ["succeeded", 40]]);
    const exported = benchmarkExport(verified, DEFAULT_OPTIONS, summary);
    expect(exported).toMatchObject({ timing: { requests: [
      { outcome: "succeeded", elapsed_ms: 10, stage_ms: { api: 8, ann: 2 }, correlation_id: "12345678-1234-1234-1234-123456789abc" },
      { outcome: "failed", elapsed_ms: 20 }, { outcome: "succeeded", elapsed_ms: 30, correlation_id: "12345678123412341234123456789abc" }, { outcome: "succeeded", elapsed_ms: 40 },
    ] } });
    expect(JSON.stringify(exported)).not.toMatch(/secret|private|NaN/);
  });
  it("times through response JSON parsing while retaining available header timings", async () => {
    vi.useFakeTimers();
    const { verified, result } = fixture();
    vi.stubGlobal("fetch", vi.fn(async () => {
      await new Promise(resolve => setTimeout(resolve, 5));
      const response = new Response("ignored", { headers: { "Server-Timing": "api;dur=4, ann;dur=2", "X-Correlation-ID": "12345678-1234-1234-1234-123456789abc" } });
      response.json = async () => { await new Promise(resolve => setTimeout(resolve, 25)); return result; };
      return response;
    }));
    const pending = runBenchmark(verified, { requests: 1, concurrency: 1, timeoutMs: 1000 }, benchmarkPorts, new AbortController().signal);
    await vi.advanceTimersByTimeAsync(40);
    const summary = await pending;
    expect(summary.latencyMs.p50).toBe(30);
    expect(summary.samples[0]).toMatchObject({ elapsedMs: 30, stagesMs: { api: 4, ann: 2 } });
  });
  it("counts cancelled request time without inventing successful stage measurements", async () => {
    vi.useFakeTimers();
    const { verified, ports } = fixture();
    ports.search = vi.fn(() => new Promise<Result>(() => {}));
    const controller = new AbortController();
    const pending = runBenchmark(verified, DEFAULT_OPTIONS, ports, controller.signal);
    await vi.advanceTimersByTimeAsync(10);
    controller.abort();
    const summary = await pending;
    expect(summary.samples).toEqual([{ outcome: "cancelled", elapsedMs: 10, stagesMs: {} }]);
    expect(summary.stagesMs.api).toEqual({ p50: null, p95: null, min: null, max: null, samples: 0, unavailable: 0 });
  });
});


describe("failed response timings", () => {
  it.each([401, 422, 503])("retains available server headers on HTTP %s without treating failure as a latency success", async status => {
    vi.useFakeTimers();
    const { verified } = fixture();
    vi.stubGlobal("fetch", vi.fn(async () => {
      await new Promise(resolve => setTimeout(resolve, 5));
      const response = new Response("ignored", { status, headers: { "Server-Timing": "api;dur=4, auth;dur=1" } });
      response.json = async () => { await new Promise(resolve => setTimeout(resolve, 25)); return { detail: "private" }; };
      return response;
    }));
    const pending = runBenchmark(verified, { requests: 1, concurrency: 1, timeoutMs: 1000 }, benchmarkPorts, new AbortController().signal);
    await vi.advanceTimersByTimeAsync(40);
    const summary = await pending;
    expect(summary.counts).toMatchObject({ failed: 1, succeeded: 0 });
    expect(summary.samples).toEqual([{ outcome: "failed", elapsedMs: 30, stagesMs: { api: 4, auth: 1 } }]);
    expect(summary.stagesMs.api.samples).toBe(0);
    expect(summary.latencyMs.p50).toBeNull();
  });
  it("preserves header timings when the response body times out", async () => {
    vi.useFakeTimers();
    const { verified } = fixture();
    vi.stubGlobal("fetch", vi.fn(async () => {
      const response = new Response("ignored", { headers: { "Server-Timing": "api;dur=4, ann;dur=2" } });
      response.json = () => new Promise(() => {});
      return response;
    }));
    const pending = runBenchmark(verified, { requests: 1, concurrency: 1, timeoutMs: 1000 }, benchmarkPorts, new AbortController().signal);
    await vi.advanceTimersByTimeAsync(1001);
    const summary = await pending;
    expect(summary.failures).toEqual({ timeout: 1 });
    expect(summary.samples).toEqual([{ outcome: "failed", elapsedMs: 1000, stagesMs: { api: 4, ann: 2 } }]);
    expect(summary.stagesMs.api.samples).toBe(0);
  });
});

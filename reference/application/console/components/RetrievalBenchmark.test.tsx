// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { createHash, webcrypto } from "node:crypto";
import { ServiceApiError } from "@/lib/api";
import { retrievalApi, type Artifact, type Contracts, type Corpus, type Result } from "@/lib/retrieval-api";
import {
  BenchmarkError, TIMING_STAGES, benchmarkExport, benchmarkPorts, runBenchmark,
  verifyTarget, type Summary, type Verification,
} from "@/lib/retrieval-benchmark";
import { RetrievalBenchmark } from "./RetrievalBenchmark";

vi.mock("@/lib/retrieval-api", () => ({
  retrievalApi: { contracts: vi.fn(), corpora: vi.fn(), corpus: vi.fn(), artifacts: vi.fn() },
  sourceLabel: () => "Sentinel scene / chip one",
}));
vi.mock("@/lib/retrieval-benchmark", async importOriginal => ({
  ...await importOriginal<typeof import("@/lib/retrieval-benchmark")>(),
  benchmarkPorts: { health: vi.fn(), original: vi.fn(), search: vi.fn() },
  verifyTarget: vi.fn(), runBenchmark: vi.fn(), benchmarkExport: vi.fn(),
}));
const corpus: Corpus = {
  id: "l2a", maintained: false, automatic: false, revision: 1,
  counts: { sources: 1, expected_sources: 1, expected_vectors: 12 },
  source_watermark: null, manifest_id: "manifest",
};
const contracts: Contracts = {
  spaces: [{ id: "space", model: "Clay", dimension: 2, output: "raw-cls", encoding_enabled: false, execution_profile_id: null }],
  profiles: [{ id: "profile", spaces: ["space"], group_by: "representation" }],
};
const artifact: Artifact = {
  artifact_id: "artifact", representation_id: "chip", space_id: "space", recipe_id: "recipe",
  source: { authority: "dataset", source_id: "source", revision: "1", media_type: "application/x-parquet", metadata_json: "{}" },
  locator: {}, vector_digest: "a".repeat(64), dtype: "float32", dimension: 2, origin: "external",
};
const verification: Verification = {
  target: { corpus, space: contracts.spaces[0], profile: contracts.profiles[0], artifact },
  health: { ready: true, status: "degraded" }, expectedVectors: 12, expectedSources: 1,
  manifestId: "manifest", membershipRevision: 1, vectorDigest: artifact.vector_digest,
  originalChecksumVerified: true, selfOrDuplicateVerified: true, artifactQueryMs: 12, vectorQueryMs: 15,
};
const summary: Summary = {
  startedAt: "2026-10-30T08:00:00.000Z", finishedAt: "2026-10-30T08:00:00.200Z", returnedMatches: 90,
  counts: { requested: 10, started: 10, succeeded: 9, failed: 1, cancelled: 0, notStarted: 0 },
  elapsedMs: 200, successfulRequestsPerSecond: 45,
  latencyMs: { p50: 12, p95: 20, min: 10, max: 20 }, failures: { unavailable: 1 },
  stagesMs: Object.fromEntries(TIMING_STAGES.map(stage => [stage, { p50: null, p95: null, min: null, max: null, samples: 0, unavailable: 9 }])) as Summary["stagesMs"],
  samples: [],
};
async function selectFingerprint() {
  await screen.findByRole("option", { name: /Sentinel scene/ });
  fireEvent.change(screen.getByLabelText("Retained embedding"), { target: { value: "artifact" } });
  await waitFor(() => expect(screen.getByRole("button", { name: "Verify embeddings" })).toBeEnabled());
}
async function verify() {
  await selectFingerprint();
  fireEvent.click(screen.getByRole("button", { name: "Verify embeddings" }));
  await screen.findByText("PASS — full coverage: 12 vectors.");
}
function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>(done => { resolve = done; });
  return { promise, resolve };
}

afterEach(() => vi.unstubAllGlobals());

describe("Embedding API benchmark dashboard", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(retrievalApi.contracts).mockResolvedValue(contracts);
    vi.mocked(retrievalApi.corpora).mockResolvedValue({ items: [corpus] });
    vi.mocked(retrievalApi.corpus).mockResolvedValue(corpus);
    vi.mocked(retrievalApi.artifacts).mockResolvedValue({ items: [artifact] });
    vi.mocked(benchmarkPorts.health).mockResolvedValue({ ready: true, status: "degraded" });
    vi.mocked(verifyTarget).mockResolvedValue(verification);
    vi.mocked(runBenchmark).mockResolvedValue(summary);
    vi.mocked(benchmarkExport).mockReturnValue({ schema: "geonemo.retrieval-benchmark.v1" });
    Object.defineProperty(URL, "createObjectURL", { configurable: true, value: vi.fn(() => "blob:benchmark") });
    Object.defineProperty(URL, "revokeObjectURL", { configurable: true, value: vi.fn() });
  });
  it("requires an explicit verification and run, while preserving a degraded readiness warning", async () => {
    render(<RetrievalBenchmark />);
    await selectFingerprint();
    expect(screen.getByText("Service: ready · degraded")).toBeVisible();
    expect(screen.getByText(/A ready service can still pass/)).toBeVisible();
    expect(screen.getByText("Selected source: Sentinel scene / chip one")).toBeVisible();
    expect(screen.getByRole("button", { name: "Run benchmark" })).toBeDisabled();
    expect(verifyTarget).not.toHaveBeenCalled();
    expect(runBenchmark).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Verify embeddings" }));
    await screen.findByText("PASS — full coverage: 12 vectors.");
    expect(verifyTarget).toHaveBeenCalledWith(verification.target, benchmarkPorts, expect.any(AbortSignal));
    expect(runBenchmark).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Run benchmark" }));
    expect(await screen.findByText(/9 succeeded · 1 failed/)).toBeVisible();
    expect(screen.getByText(/p50 12.00 ms · p95 20.00 ms/)).toBeVisible();
    expect(screen.getByText(/90 matches returned/)).toBeVisible();
    expect(screen.getByText(/1 failed: The embedding API is unavailable/)).toBeVisible();
    expect(runBenchmark).toHaveBeenCalledWith(verification, { requests: 10, concurrency: 1, timeoutMs: 30000 }, benchmarkPorts, expect.any(AbortSignal), expect.any(Function));
  });
  it.each([
    [401, "Sign in again to access embeddings."],
    [403, "Your account does not have permission to use these embeddings."],
    [503, "The embedding API is unavailable. Try again later."],
  ])("shows safe discovery errors for HTTP %s", async (status, expected) => {
    vi.mocked(retrievalApi.contracts).mockRejectedValue(new ServiceApiError("private backend /secrets", status));
    render(<RetrievalBenchmark />);
    expect(await screen.findByRole("alert")).toHaveTextContent(expected);
    expect(screen.queryByText(/private backend/)).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Verify embeddings" })).toBeDisabled();
  });
  it("explains empty corpus discovery without sending searches", async () => {
    vi.mocked(retrievalApi.corpora).mockResolvedValue({ items: [] });
    render(<RetrievalBenchmark />);
    expect(await screen.findByText("No corpora are available to this account.")).toBeVisible();
    expect(retrievalApi.artifacts).not.toHaveBeenCalled();
    expect(runBenchmark).not.toHaveBeenCalled();
  });
  it("requires a published positive coverage total and an exactly compatible profile", async () => {
    vi.mocked(retrievalApi.corpus).mockResolvedValue({ ...corpus, counts: { sources: 1 } });
    render(<RetrievalBenchmark />);
    await screen.findByRole("option", { name: /Sentinel scene/ });
    fireEvent.change(screen.getByLabelText("Retained embedding"), { target: { value: "artifact" } });
    expect(screen.getByText(/Expected coverage: unknown/)).toBeVisible();
    expect(screen.getByRole("button", { name: "Verify embeddings" })).toBeDisabled();
  });
  it("excludes multi-space and unknown grouping profiles", async () => {
    vi.mocked(retrievalApi.contracts).mockResolvedValue({ ...contracts, profiles: [
      { id: "wrong", spaces: ["space", "another"], group_by: "representation" },
      { id: "unknown-profile", spaces: ["space"], group_by: "unknown" },
    ] });
    render(<RetrievalBenchmark />);
    expect(await screen.findByText(/No compatible retained fingerprints/)).toBeVisible();
    expect(screen.queryByRole("option", { name: /Sentinel scene/ })).not.toBeInTheDocument();
  });
  it("prefers representation grouping when source and representation profiles both match", async () => {
    vi.mocked(retrievalApi.contracts).mockResolvedValue({ ...contracts, profiles: [
      { id: "source-profile", spaces: ["space"], group_by: "source" },
      ...contracts.profiles,
    ] });
    render(<RetrievalBenchmark />);
    await selectFingerprint();
    expect(screen.getByLabelText("Retrieval profile")).toHaveValue("profile");
    expect(screen.getByRole("option", { name: "source-profile" })).toBeInTheDocument();
  });
  it("verifies a configured single-space source profile and benchmarks through the real engine", async () => {
    const engine = await vi.importActual<typeof import("@/lib/retrieval-benchmark")>("@/lib/retrieval-benchmark");
    vi.stubGlobal("crypto", webcrypto);
    const bytes = Buffer.alloc(8);
    bytes.writeFloatLE(1, 0);
    const stored = { ...artifact, vector_digest: createHash("sha256").update(bytes).digest("hex") };
    const maintained = { ...corpus, maintained: true, counts: { sources: 1, searchable_vectors: 12 } };
    const sourceProfile = { id: "source-profile", spaces: ["space"], group_by: "source" };
    vi.mocked(retrievalApi.contracts).mockResolvedValue({ ...contracts,
      spaces: [{ ...contracts.spaces[0], encoding_enabled: true, execution_profile_id: "clay" }],
      profiles: [sourceProfile] });
    vi.mocked(retrievalApi.corpus).mockResolvedValue(maintained);
    vi.mocked(retrievalApi.artifacts).mockResolvedValue({ items: [stored] });
    vi.mocked(benchmarkPorts.original).mockResolvedValue({ ...stored, values: [1, 0] });
    const result: Result = {
      profile_id: sourceProfile.id, manifest_id: "manifest", membership_revision: 1, source_watermark: null,
      historical: false, snapshot_id: null, partial: false, truncated: false, fusion: "reciprocal_rank_fusion",
      coverage: { searchable_vectors: 12, eligible_sources: 1, missing_source_spaces: 0 },
      // Twelve vectors belong to one source, so source grouping returns one item.
      items: [{ id: "one-source", score: 1, matches: [{ ...stored, rank: 1, score: 1 }] }],
    };
    vi.mocked(benchmarkPorts.search).mockResolvedValue(result);
    vi.mocked(verifyTarget).mockImplementation(engine.verifyTarget);
    vi.mocked(runBenchmark).mockImplementation(engine.runBenchmark);
    render(<RetrievalBenchmark />);
    await selectFingerprint();
    expect(screen.getByLabelText("Retrieval profile")).toHaveValue("source-profile");
    expect(benchmarkPorts.original).not.toHaveBeenCalled();
    expect(benchmarkPorts.search).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Verify embeddings" }));
    await screen.findByText("PASS — full coverage: 12 vectors.");
    expect(screen.getByText(/Original checksum verified/)).toBeVisible();
    expect(benchmarkPorts.original).toHaveBeenCalledTimes(1);
    expect(vi.mocked(benchmarkPorts.search).mock.calls.map(([body]) => body.queries.space.kind)).toEqual(["artifact", "vector"]);
    fireEvent.change(screen.getByLabelText("Requests"), { target: { value: "3" } });
    fireEvent.change(screen.getByLabelText("Concurrency"), { target: { value: "2" } });
    fireEvent.click(screen.getByRole("button", { name: "Run benchmark" }));
    await screen.findByText(/Run finished: 3 succeeded · 0 failed · 0 cancelled · 0 not started · 3 requested/);
    expect(screen.getByText(/3 matches returned/)).toBeVisible();
    expect(benchmarkPorts.search).toHaveBeenCalledTimes(5);
    for (const [body] of vi.mocked(benchmarkPorts.search).mock.calls)
      expect(body).toMatchObject({ profile_id: "source-profile", require_current: true, limit: 10 });
    expect(vi.mocked(benchmarkPorts.search).mock.calls.slice(2).every(([body]) => body.queries.space.kind === "artifact")).toBe(true);
    expect(benchmarkPorts.original).toHaveBeenCalledTimes(1);
  });
  it("never enables a run after incomplete-coverage verification", async () => {
    vi.mocked(verifyTarget).mockRejectedValue(new BenchmarkError("incomplete_coverage"));
    render(<RetrievalBenchmark />);
    await selectFingerprint();
    fireEvent.click(screen.getByRole("button", { name: "Verify embeddings" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Coverage is incomplete or changed.");
    expect(screen.getByRole("button", { name: "Run benchmark" })).toBeDisabled();
  });
  it("validates request bounds before dispatch", async () => {
    render(<RetrievalBenchmark />);
    await verify();
    fireEvent.change(screen.getByLabelText("Requests"), { target: { value: "101" } });
    fireEvent.click(screen.getByRole("button", { name: "Run benchmark" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Use 1–100 requests");
    expect(runBenchmark).not.toHaveBeenCalled();
  });
  it("shows progress, stops dispatch and exports only finalized aggregate results", async () => {
    const cancelled: Summary = { ...summary, counts: { requested: 10, started: 2, succeeded: 1, failed: 0, cancelled: 1, notStarted: 8 }, failures: {}, returnedMatches: 10 };
    vi.mocked(runBenchmark).mockImplementation((_verified, _options, _ports, signal, progress) => new Promise(resolve => {
      progress?.({ requested: 10, started: 2, succeeded: 1, failed: 0, cancelled: 0, notStarted: 8 });
      signal.addEventListener("abort", () => resolve(cancelled), { once: true });
    }));
    const click = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => {});
    render(<RetrievalBenchmark />);
    await verify();
    fireEvent.click(screen.getByRole("button", { name: "Run benchmark" }));
    expect(await screen.findByText(/Progress: 1 succeeded/)).toBeVisible();
    expect(screen.queryByRole("button", { name: "Download JSON" })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Stop sending requests" }));
    expect(await screen.findByText(/Run finished: 1 succeeded · 0 failed · 1 cancelled · 8 not started/)).toBeVisible();
    fireEvent.click(screen.getByRole("button", { name: "Download JSON" }));
    expect(benchmarkExport).toHaveBeenCalledWith(verification, { requests: 10, concurrency: 1, timeoutMs: 30000 }, cancelled);
    expect(click).toHaveBeenCalledOnce();
    await waitFor(() => expect(URL.revokeObjectURL).toHaveBeenCalledWith("blob:benchmark"));
    click.mockRestore();
  });
  it("aborts selection changes and ignores a stale successful verification", async () => {
    const pending = deferred<Verification>();
    vi.mocked(verifyTarget).mockReturnValue(pending.promise);
    render(<RetrievalBenchmark />);
    await selectFingerprint();
    fireEvent.click(screen.getByRole("button", { name: "Verify embeddings" }));
    const signal = vi.mocked(verifyTarget).mock.calls[0][2];
    fireEvent.change(screen.getByLabelText("Retained embedding"), { target: { value: "" } });
    expect(signal.aborted).toBe(true);
    await act(async () => { pending.resolve(verification); });
    expect(screen.queryByText(/PASS — full coverage/)).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Run benchmark" })).toBeDisabled();
  });
  it("aborts an in-flight run when the page unmounts", async () => {
    const pending = deferred<Summary>();
    vi.mocked(runBenchmark).mockReturnValue(pending.promise);
    const view = render(<RetrievalBenchmark />);
    await verify();
    fireEvent.click(screen.getByRole("button", { name: "Run benchmark" }));
    const signal = vi.mocked(runBenchmark).mock.calls[0][3];
    view.unmount();
    expect(signal.aborted).toBe(true);
    await act(async () => { pending.resolve(summary); });
  });
  it("loads artifact and corpus pages only on explicit requests", async () => {
    vi.mocked(retrievalApi.corpora).mockResolvedValueOnce({ items: [corpus], next_after: "corpus-next" }).mockResolvedValueOnce({ items: [{ ...corpus, id: "other" }] });
    vi.mocked(retrievalApi.artifacts).mockResolvedValueOnce({ items: [artifact], next_after: "artifact-next" }).mockResolvedValueOnce({ items: [{ ...artifact, artifact_id: "artifact-two" }] });
    render(<RetrievalBenchmark />);
    await selectFingerprint();
    expect(retrievalApi.corpora).toHaveBeenCalledTimes(1);
    expect(retrievalApi.artifacts).toHaveBeenCalledTimes(1);
    fireEvent.click(screen.getByRole("button", { name: "Load more fingerprints" }));
    await screen.findByRole("option", { name: /artifact-two/ });
    expect(retrievalApi.artifacts).toHaveBeenLastCalledWith("l2a", undefined, "artifact-next");
    fireEvent.click(screen.getByRole("button", { name: "Load more corpora" }));
    await screen.findByRole("option", { name: "other" });
    expect(retrievalApi.corpora).toHaveBeenLastCalledWith("corpus-next");
  });
});

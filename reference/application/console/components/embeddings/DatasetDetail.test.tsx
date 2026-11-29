// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { retrievalApi } from "@/lib/retrieval-api";
import { DatasetDetail } from "./DatasetDetail";
import { fixtureArtifact, fixtureContracts, fixtureSpace, fixtureSummary } from "./workspace-fixtures";

vi.mock('@/lib/retrieval-api', async original => ({ ...await original<typeof import('@/lib/retrieval-api')>(), retrievalApi: { summary: vi.fn(), contracts: vi.fn(), artifacts: vi.fn(), snapshots: vi.fn(), sample: vi.fn(), original: vi.fn(), search: vi.fn(), updateMetadata: vi.fn(), snapshot: vi.fn() } }));

describe('Dataset details and explorer', () => {
  beforeEach(() => {
    vi.clearAllMocks(); window.history.replaceState({}, '', '/embeddings/issue-20-l2a-full');
    vi.mocked(retrievalApi.summary).mockResolvedValue(fixtureSummary);
    vi.mocked(retrievalApi.contracts).mockResolvedValue(fixtureContracts);
    vi.mocked(retrievalApi.artifacts).mockResolvedValue({ items: [fixtureArtifact] });
    vi.mocked(retrievalApi.snapshots).mockResolvedValue({ items: [] });
    vi.mocked(retrievalApi.sample).mockResolvedValue({ items: [fixtureArtifact], seed: '1', method: 'deterministic_id_window', membership_revision: 1, manifest_id: 'manifest' });
  });
  it('uses the corpus space instead of the first global space and supports tab deep links', async () => {
    window.history.replaceState({}, '', '/embeddings/issue-20-l2a-full?tab=explore');
    render(<DatasetDetail corpusId={fixtureSummary.id} />);
    expect(await screen.findByLabelText('Embedding space')).toHaveValue('clay');
    expect(screen.queryByRole('option', { name: /Unrelated global/ })).toBeNull();
    await screen.findByRole('heading', { name: 'Browse embeddings' });
    await waitFor(() => expect(retrievalApi.artifacts).toHaveBeenCalledWith(fixtureSummary.id, undefined, undefined, 'clay', expect.any(AbortSignal)));
    fireEvent.click(within(screen.getByLabelText('Embedding browser')).getByText('l2a / part.parquet', { exact: true }));
    expect(await screen.findByText('36.7')).toBeVisible();
    expect(retrievalApi.original).not.toHaveBeenCalled();
    expect(screen.queryByRole('option', { name: 'Text' })).toBeNull();
    expect(screen.queryByRole('option', { name: 'Image or tensor' })).toBeNull();
  });
  it('finds neighbors from a selected embedding, labels distance, and keeps inspection separate from the query', async () => {
    window.history.replaceState({}, '', '/embeddings/issue-20-l2a-full?tab=explore');
    vi.mocked(retrievalApi.search).mockResolvedValue({ items: [{ id: 'neighbor', score: 0.016, matches: [{ artifact_id: 'neighbor', representation_id: 'neighbor', source: fixtureArtifact.source, space_id: 'clay', locator: { center_lat: 37 }, rank: 1, score: -0.25, origin: 'external' }] }], profile_id: 'profile', manifest_id: 'manifest', snapshot_id: null, historical: false, membership_revision: 1, source_watermark: 'release', coverage: { searchable_vectors: 52403033 }, partial: false, truncated: false, fusion: 'reciprocal_rank_fusion' });
    render(<DatasetDetail corpusId={fixtureSummary.id} />);
    fireEvent.click(await within(await screen.findByLabelText('Embedding browser')).findByText('l2a / part.parquet', { exact: true }));
    fireEvent.click(screen.getByRole('button', { name: 'Find similar to this embedding' }));
    expect(await screen.findByText('Distance 0.25000')).toBeVisible();
    expect(retrievalApi.search).toHaveBeenCalledWith(expect.objectContaining({ queries: { clay: { kind: 'artifact', artifact_id: 'artifact-1' } }, limit: 20 }));
    fireEvent.click(within(screen.getByLabelText('Embedding browser')).getByText('l2a / part.parquet', { exact: true }));
    expect(screen.getByLabelText('Query embedding')).toHaveValue('artifact-1');
    expect(screen.getByRole('heading', { name: 'Nearest neighbors' })).toBeVisible();
    expect(retrievalApi.original).not.toHaveBeenCalled();
  });
  it('labels biased sampling and performs no ANN search when browsing or sampling', async () => {
    window.history.replaceState({}, '', '/embeddings/issue-20-l2a-full?tab=explore');
    render(<DatasetDetail corpusId={fixtureSummary.id} />);
    await within(await screen.findByLabelText('Embedding browser')).findByText('l2a / part.parquet', { exact: true }); fireEvent.click(screen.getByRole('button', { name: 'New sample' }));
    expect(await screen.findByText(/Deterministic ID-window sample/)).toHaveTextContent('biased, not representative');
    await waitFor(() => expect(retrievalApi.sample).toHaveBeenCalledWith(fixtureSummary.id, 'clay', expect.any(String), expect.any(AbortSignal)));
    expect(retrievalApi.search).not.toHaveBeenCalled();
  });
  it('keeps read-only metadata readable without executable controls', async () => {
    vi.mocked(retrievalApi.summary).mockResolvedValue({ ...fixtureSummary, can_edit: false });
    window.history.replaceState({}, '', '/embeddings/issue-20-l2a-full?tab=configuration');
    render(<DatasetDetail corpusId={fixtureSummary.id} />);
    expect(await screen.findByRole('button', { name: 'Save metadata' })).toBeDisabled();
    expect(screen.queryByRole('button', { name: 'Generate embedding' })).toBeNull();
  });
  it('enforces the fixed-release result budget before a similarity request', async () => {
    window.history.replaceState({}, '', '/embeddings/issue-20-l2a-full?tab=explore&limit=241');
    render(<DatasetDetail corpusId={fixtureSummary.id} />);
    fireEvent.click(await within(await screen.findByLabelText('Embedding browser')).findByText('l2a / part.parquet', { exact: true }));
    fireEvent.click(screen.getByRole('button', { name: 'Find similar to this embedding' }));
    expect(await screen.findByText('Choose between 1 and 240 results.')).toBeVisible();
    expect(retrievalApi.search).not.toHaveBeenCalled();
  });
  it('sends a typed metadata filter only when the selected corpus supports it', async () => {
    window.history.replaceState({}, '', '/embeddings/issue-20-l2a-full?tab=explore&filterField=metadata.cloud_cover&filterOp=lt&filterValue=20&filterType=number');
    vi.mocked(retrievalApi.summary).mockResolvedValue({ ...fixtureSummary, membership: 'maintained', spaces: [{ ...fixtureSpace, filters_supported: true, filter_fields: ['metadata.cloud_cover'] }] });
    vi.mocked(retrievalApi.search).mockRejectedValue(new Error('Stop after validated request'));
    render(<DatasetDetail corpusId={fixtureSummary.id} />);
    fireEvent.click(await within(await screen.findByLabelText('Embedding browser')).findByText('l2a / part.parquet', { exact: true }));
    fireEvent.click(screen.getByRole('button', { name: 'Find similar to this embedding' }));
    await waitFor(() => expect(retrievalApi.search).toHaveBeenCalledWith(expect.objectContaining({ filters: [{ field: 'metadata.cloud_cover', op: 'lt', value: 20 }] })));
  });
  it('rejects stale originals after selecting another embedding', async () => {
    window.history.replaceState({}, '', '/embeddings/issue-20-l2a-full?tab=explore');
    const second = { ...fixtureArtifact, artifact_id: 'artifact-2', locator: { product_name: 'Second chip' } };
    vi.mocked(retrievalApi.artifacts).mockResolvedValue({ items: [fixtureArtifact, second] });
    let resolve!: (v: typeof fixtureArtifact & { values: number[] }) => void;
    vi.mocked(retrievalApi.original).mockReturnValue(new Promise(r => { resolve = r; }));
    render(<DatasetDetail corpusId={fixtureSummary.id} />);
    fireEvent.click(await within(await screen.findByLabelText('Embedding browser')).findByText('l2a / part.parquet', { exact: true })); fireEvent.click(screen.getByRole('button', { name: 'Load original vector' }));
    fireEvent.click(within(screen.getByLabelText('Embedding browser')).getByText('Second chip', { exact: true })); resolve({ ...fixtureArtifact, values: [1,0] });
    await waitFor(() => expect(screen.queryByText(/components · norm/)).toBeNull());
    expect(screen.getAllByText('Second chip').length).toBeGreaterThan(0);
  });
  it('discards an old pagination response after browser history changes the sample', async () => {
    window.history.replaceState({}, '', '/embeddings/issue-20-l2a-full?tab=explore');
    let resolve!: (v: { items: typeof fixtureArtifact[] }) => void;
    vi.mocked(retrievalApi.artifacts).mockResolvedValueOnce({ items: [fixtureArtifact], next_after: 'next' }).mockReturnValueOnce(new Promise(r => { resolve = r; }));
    render(<DatasetDetail corpusId={fixtureSummary.id} />);
    fireEvent.click(await screen.findByRole('button', { name: 'Load more embeddings' }));
    window.history.pushState({}, '', '/embeddings/issue-20-l2a-full?tab=explore&sample=history-seed');
    fireEvent.popState(window);
    await waitFor(() => expect(retrievalApi.sample).toHaveBeenCalledWith(fixtureSummary.id, 'clay', 'history-seed', expect.any(AbortSignal)));
    await act(async () => resolve({ items: [{ ...fixtureArtifact, artifact_id: 'stale', locator: { product_name: 'Stale pagination item' } }] }));
    expect(screen.queryByText('Stale pagination item')).toBeNull();
    expect(screen.getByText(/Deterministic ID-window sample/)).toHaveTextContent('history-seed');
  });

  it.each(['sample=history-seed', 'query=artifact-2', 'snapshot=certificate', 'filterField=source_id&filterValue=changed'])(
    'discards a pending search when history changes %s', async context => {
      window.history.replaceState({}, '', '/embeddings/issue-20-l2a-full?tab=explore');
      let resolve!: (v: Awaited<ReturnType<typeof retrievalApi.search>>) => void;
      vi.mocked(retrievalApi.search).mockReturnValue(new Promise(r => { resolve = r; }));
      render(<DatasetDetail corpusId={fixtureSummary.id} />);
      fireEvent.click(await within(await screen.findByLabelText('Embedding browser')).findByText('l2a / part.parquet', { exact: true }));
      fireEvent.click(screen.getByRole('button', { name: 'Find similar to this embedding' }));
      await waitFor(() => expect(retrievalApi.search).toHaveBeenCalledTimes(1));
      window.history.pushState({}, '', `/embeddings/issue-20-l2a-full?tab=explore&${context}`);
      fireEvent.popState(window);
      await waitFor(() => expect(screen.getByRole('button', { name: 'Find similar' })).toBeEnabled());
      await act(async () => resolve({ items: [], profile_id: 'profile', manifest_id: 'manifest', snapshot_id: null, historical: false, membership_revision: 1, source_watermark: 'release', coverage: { searchable_vectors: 52403033 }, partial: false, truncated: false, fusion: 'reciprocal_rank_fusion' }));
      expect(screen.queryByRole('heading', { name: 'Nearest neighbors' })).toBeNull();
      expect(screen.getByRole('heading', { name: 'Browse embeddings' })).toBeVisible();
    }
  );

  it('discards a pending search error after history navigation', async () => {
    window.history.replaceState({}, '', '/embeddings/issue-20-l2a-full?tab=explore');
    let reject!: (error: Error) => void;
    vi.mocked(retrievalApi.search).mockReturnValue(new Promise((_, r) => { reject = r; }));
    render(<DatasetDetail corpusId={fixtureSummary.id} />);
    fireEvent.click(await within(await screen.findByLabelText('Embedding browser')).findByText('l2a / part.parquet', { exact: true }));
    fireEvent.click(screen.getByRole('button', { name: 'Find similar to this embedding' }));
    window.history.pushState({}, '', '/embeddings/issue-20-l2a-full?tab=explore&query=another');
    fireEvent.popState(window);
    await act(async () => reject(new Error('Stale search failure')));
    expect(screen.queryByText('Stale search failure')).toBeNull();
  });
});

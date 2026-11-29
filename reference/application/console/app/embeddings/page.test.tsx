// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { retrievalApi } from "@/lib/retrieval-api";
import { fixtureContracts, fixtureDirectory, fixtureSummary } from "@/components/embeddings/workspace-fixtures";
import EmbeddingsPage from "./page";

const push = vi.fn();
vi.mock('next/navigation', () => ({ useRouter: () => ({ push }) }));
vi.mock('@/lib/retrieval-api', () => ({ retrievalApi: { contracts: vi.fn(), directory: vi.fn(), resolve: vi.fn(), create: vi.fn(), submit: vi.fn() } }));

describe('Embedding dataset dashboard', () => {
  beforeEach(() => {
    vi.clearAllMocks(); window.history.replaceState({}, '', '/embeddings');
    vi.mocked(retrievalApi.contracts).mockResolvedValue(fixtureContracts);
    vi.mocked(retrievalApi.directory).mockResolvedValue(fixtureDirectory);
  });
  it('distinguishes searchable vectors and fragments and links to an explorer without inference', async () => {
    render(<EmbeddingsPage />);
    expect(await screen.findByRole('link', { name: 'CONUS L2A' })).toHaveAttribute('href', '/embeddings/datasets/issue-20-l2a-full');
    expect(screen.getByText('282,341 Parquet fragments')).toBeVisible();
    expect(screen.getAllByText('52,403,033').length).toBeGreaterThan(0);
    expect(screen.getByRole('link', { name: 'Explore' })).toHaveAttribute('href', '/embeddings/datasets/issue-20-l2a-full?tab=explore');
    expect(screen.queryByRole('textbox', { name: 'New corpus ID' })).toBeNull();
    expect(retrievalApi.submit).not.toHaveBeenCalled();
  });
  it('sends filters and pagination to the service and restores browser history', async () => {
    vi.mocked(retrievalApi.directory).mockResolvedValue({ ...fixtureDirectory, next_after: 'cursor' });
    render(<EmbeddingsPage />); await screen.findByRole('link', { name: 'CONUS L2A' });
    fireEvent.change(screen.getByLabelText('Membership filter'), { target: { value: 'fixed_release' } });
    await waitFor(() => expect(retrievalApi.directory).toHaveBeenLastCalledWith({ membership: 'fixed_release' }, expect.any(AbortSignal)));
    await screen.findByRole('button', { name: 'Next page' });
    fireEvent.click(screen.getByRole('button', { name: 'Next page' }));
    await waitFor(() => expect(retrievalApi.directory).toHaveBeenLastCalledWith({ membership: 'fixed_release', after: 'cursor' }, expect.any(AbortSignal)));
    window.history.replaceState({}, '', '/embeddings?family=gkb'); window.dispatchEvent(new PopStateEvent('popstate'));
    await waitFor(() => expect(screen.getByLabelText('Source family filter')).toHaveValue('gkb'));
  });
  it('does not let a slow old request replace the selected filter', async () => {
    let resolveOld!: (v: typeof fixtureDirectory) => void;
    vi.mocked(retrievalApi.directory).mockReturnValueOnce(new Promise(resolve => { resolveOld = resolve; })).mockResolvedValue({ ...fixtureDirectory, items: [], matched_datasets: 0 });
    render(<EmbeddingsPage />); await waitFor(() => expect(retrievalApi.directory).toHaveBeenCalled());
    fireEvent.change(screen.getByLabelText('Source family filter'), { target: { value: 'gkb' } });
    await screen.findByText('No datasets match this view.'); resolveOld(fixtureDirectory);
    await waitFor(() => expect(screen.queryByRole('link', { name: 'CONUS L2A' })).toBeNull());
  });
  it('preserves source entry links and creates captured membership separately from inference', async () => {
    window.history.replaceState({}, '', '/embeddings?authority=catalog&collection=imagery&source=record-1');
    vi.mocked(retrievalApi.resolve).mockResolvedValue({ source_key: 'source', source: { authority: 'catalog', source_id: 'record-1', revision: '1', media_type: 'image/jpeg', metadata_json: '{}' } });
    vi.mocked(retrievalApi.create).mockResolvedValue({ id: 'new-dataset', maintained: false, automatic: false, revision: 1, counts: { sources: 1 }, manifest_id: null, source_watermark: null });
    render(<EmbeddingsPage />); await screen.findByLabelText('New corpus ID');
    await waitFor(() => expect(screen.getByLabelText('Source collection')).toHaveValue('imagery')); expect(screen.getByLabelText('Source IDs')).toHaveValue('record-1');
    fireEvent.change(screen.getByLabelText('New corpus ID'), { target: { value: 'new-dataset' } }); fireEvent.click(screen.getByRole('button', { name: 'Create corpus' }));
    await waitFor(() => expect(push).toHaveBeenCalledWith('/embeddings/datasets/new-dataset?tab=configuration'));
    expect(retrievalApi.submit).not.toHaveBeenCalled();
  });
  it('displays unknown counts rather than turning them into zeros', async () => {
    vi.mocked(retrievalApi.directory).mockResolvedValue({ ...fixtureDirectory, items: [{ ...fixtureSummary, searchable_vectors: null }] });
    render(<EmbeddingsPage />); expect(await screen.findByText('Unknown')).toBeVisible();
  });
  it('keeps dataset creation unavailable to a read-only account even from a direct link', async () => {
    window.history.replaceState({}, '', '/embeddings?create=true');
    vi.mocked(retrievalApi.directory).mockResolvedValue({ ...fixtureDirectory, can_create: false });
    render(<EmbeddingsPage />);
    expect(await screen.findByText(/Dataset creation requires execute access/)).toBeVisible();
    expect(screen.getByRole('button', { name: 'Create dataset' })).toBeDisabled();
    expect(screen.queryByLabelText('New corpus ID')).toBeNull();
  });
});

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { EmbeddingSourcePreview } from './EmbeddingSourcePreview';
import { fixtureArtifact } from './workspace-fixtures';
import { previewCollections, resolvePreviewImage, resolvePreviewSource, type PreviewSource } from '@/lib/embedding-previews';
import { ServiceApiError } from '@/lib/api';

vi.mock('@/lib/embedding-previews', async original => ({ ...await original<typeof import('@/lib/embedding-previews')>(), previewCollections: vi.fn(), resolvePreviewSource: vi.fn(), resolvePreviewImage: vi.fn() }));
const item = { ...fixtureArtifact, locator: { product_name: 'scene.SAFE', chip_col: 0, chip_row: 0, chip_size: 128 } };
const source = { base: '/v1/media/records/imagery/scene', asset: 'rgb' } as PreviewSource;
const image = { kind: 'chip' as const, label: { key: 'RGB chip preview · {p1} × {p2} pixels' as const, values: { p1: 128, p2: 128 } }, tiles: [{url:'/api/services/v1/media/records/imagery/scene/tiles/1/0/0',left:0,top:0,width:200,height:200}] };
let client: QueryClient;
let intersections: IntersectionObserverCallback[];
beforeEach(()=>{
  vi.clearAllMocks(); intersections=[];
  client=new QueryClient({defaultOptions:{queries:{retry:false}}});
  vi.stubGlobal('IntersectionObserver',class { constructor(callback:IntersectionObserverCallback){intersections.push(callback);} observe(){} disconnect(){} });
  vi.mocked(previewCollections).mockResolvedValue(['imagery']);
  vi.mocked(resolvePreviewSource).mockResolvedValue(source);
  vi.mocked(resolvePreviewImage).mockResolvedValue(image);
});
afterEach(()=>{client.clear();vi.unstubAllGlobals();});
function show(){act(()=>intersections.forEach(callback=>callback([{isIntersecting:true} as IntersectionObserverEntry],{} as IntersectionObserver)));}
function view(children:React.ReactNode){return render(<QueryClientProvider client={client}>{children}</QueryClientProvider>);}

it('does not request previews until visible and shares product resolution across cards',async()=>{
  view(<><EmbeddingSourcePreview item={item} layout="grid"/><EmbeddingSourcePreview item={{...item,locator:{...item.locator,chip_col:128}}} layout="grid"/></>);
  expect(previewCollections).not.toHaveBeenCalled();expect(resolvePreviewSource).not.toHaveBeenCalled();
  show();await waitFor(()=>expect(screen.getAllByRole('img',{name:'RGB chip preview · 128 × 128 pixels'})).toHaveLength(2));
  expect(previewCollections).toHaveBeenCalledTimes(1);expect(resolvePreviewSource).toHaveBeenCalledTimes(1);expect(resolvePreviewImage).toHaveBeenCalledTimes(2);
});
it('keeps document and vector-only fallbacks without making requests',()=>{
  view(<><EmbeddingSourcePreview item={fixtureArtifact} layout="grid"/><EmbeddingSourcePreview item={{...fixtureArtifact,source:{...fixtureArtifact.source,authority:'gkb'}}} layout="list"/></>);
  expect(screen.getByText('Original image not recorded')).toBeVisible();expect(screen.getByText('Document source')).toBeVisible();expect(previewCollections).not.toHaveBeenCalled();
});
it('shows denied access instead of a static unavailable label',async()=>{
  vi.mocked(resolvePreviewSource).mockRejectedValue(new ServiceApiError('private error',403));
  view(<EmbeddingSourcePreview item={item} layout="grid"/>);show();
  expect(await screen.findByText('Preview access denied.')).toBeVisible();expect(resolvePreviewImage).not.toHaveBeenCalled();
});
it('replaces failed image tiles with a useful fallback',async()=>{
  const {container}=view(<EmbeddingSourcePreview item={item} layout="grid"/>);show();
  await screen.findByRole('img',{name:'RGB chip preview · 128 × 128 pixels'});fireEvent.error(container.querySelector('img')!);
  expect(screen.getByText('Source image could not be loaded.')).toBeVisible();expect(screen.queryByRole('img')).toBeNull();
});
it('cancels source discovery on unmount and never resolves an obsolete chip',async()=>{
  let finish!:(value:PreviewSource)=>void;
  vi.mocked(resolvePreviewSource).mockReturnValue(new Promise(resolve=>{finish=resolve;}));
  const {unmount}=view(<EmbeddingSourcePreview item={item} layout="grid"/>);show();
  await waitFor(()=>expect(resolvePreviewSource).toHaveBeenCalledTimes(1));
  const signal=vi.mocked(resolvePreviewSource).mock.calls[0][2];unmount();expect(signal.aborted).toBe(true);
  await act(async()=>finish(source));expect(resolvePreviewImage).not.toHaveBeenCalled();
});

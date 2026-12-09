// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { beforeEach, describe, expect, it, vi } from 'vitest';
import { api, ServiceApiError } from './api';
import { english, type LocalMessage } from '@/lib/i18n/messages';
const englishText = (copy: LocalMessage) => english.t(copy.key, copy.values);
import { previewCollections, previewError, previewTarget, resolvePreviewImage, resolvePreviewSource, type PreviewSource } from './embedding-previews';
import { fixtureArtifact } from '@/components/embeddings/workspace-fixtures';

vi.mock('./api', async original => ({ ...await original<typeof import('./api')>(), api: vi.fn() }));
const signal = () => new AbortController().signal;
const source = (): PreviewSource => ({ base: '/v1/media/records/imagery/b64.c2NlbmU', asset: 'rgb', inspection: { contract_version: '2.0', collection: 'imagery', record_id: 'scene', width: 512, height: 512, band_count: 3, bands: ['R','G','B'], band_names: ['R','G','B'], mode: 'uint8', dtypes: ['uint8','uint8','uint8'], byte_size: 10, tile_size: 256, max_level: 1, native_values: true, selected_asset_id: 'rgb', preview_asset_id: 'rgb', assets: [{ id: 'rgb', label: 'RGB', byte_size: 10, media_type: 'image/jp2', roles: ['preview','inspection'], resolution_m: 10, spectral_band: 'TCI' }], georeferencing: { status: 'supported', method: 'affine_crs', crs: 'EPSG:32610' } } });
const locator = { chip_col: 128, chip_row: 0, chip_size: 128, gsd: 10, center_lat: 37, center_lon: -120 };

describe('embedding source preview resolution', () => {
  beforeEach(() => { vi.mocked(api).mockReset(); });
  it('accepts only supported source identities, never arbitrary producer URLs or paths', () => {
    expect(previewTarget({ ...fixtureArtifact, locator: { product_name: 'scene.SAFE' } })).toEqual({ kind: 'product', filename: 'scene.SAFE' });
    for (const product_name of ['https://host/scene.SAFE','/private/scene.SAFE','..\\scene.SAFE','scene.SAFE\u0000','some archive']) expect(previewTarget({ ...fixtureArtifact, locator: { product_name } })).toBeNull();
    expect(previewTarget({ ...fixtureArtifact, source: { ...fixtureArtifact.source, authority: 'gkb' } })).toBeNull();
    expect(previewTarget({ ...fixtureArtifact, source: { ...fixtureArtifact.source, authority: 'catalog', source_id: '["imagery","a/b:scene"]' } })).toEqual({ kind: 'catalog', collection: 'imagery', record: 'a/b:scene' });
  });
  it('uses bounded exact filename filters across collections and verifies the returned identity', async () => {
    vi.mocked(api).mockResolvedValueOnce({ items: [], total: 0 }).mockResolvedValueOnce({ items: [{ id: 'scene', collection: 'imagery', metadata: { filename: 'scene.SAFE', cloud_fraction: .96 } }], total: 1 }).mockResolvedValueOnce(source().inspection);
    const result = await resolvePreviewSource({ kind: 'product', filename: 'scene.SAFE' }, ['other','imagery'], signal());
    expect(result.asset).toBe('rgb'); expect(result.cloudFraction).toBe(.96);
    const requests = vi.mocked(api).mock.calls.slice(0,2);
    for (const [, init] of requests) expect(JSON.parse(String(init?.body))).toMatchObject({ filters: { filename: 'scene.SAFE' }, limit: 2 });
    expect(api).toHaveBeenLastCalledWith('/v1/media/records/imagery/b64.c2NlbmU/inspect', expect.objectContaining({ signal: expect.any(AbortSignal) }));
  });
  it.each([
    [{ items: [{ id: 'a', collection: 'imagery', metadata: { filename: 'scene.SAFE' } }, { id: 'b' }], total: 2 }, /Multiple/],
    [{ items: [{ id: 'a', collection: 'imagery', metadata: { filename: 'different.SAFE' } }], total: 1 }, /identity/],
    [{ items: [], total: 0 }, /not in the available catalog/],
  ])('does not choose an unrelated or ambiguous source', async (response, message) => {
    vi.mocked(api).mockResolvedValue(response);
    await expect(resolvePreviewSource({ kind: 'product', filename: 'scene.SAFE' }, ['imagery'], signal())).rejects.toThrow(message);
    expect(api).toHaveBeenCalledTimes(1);
  });
  it('encodes direct catalog records and pins the preview asset without searching collections', async () => {
    vi.mocked(api).mockResolvedValueOnce({ ...source().inspection, selected_asset_id: 'other', preview_asset_id: 'rgb' }).mockResolvedValueOnce(source().inspection);
    const result = await resolvePreviewSource({ kind: 'catalog', collection: 'imagery', record: 'a/b:scene' }, [], signal());
    expect(result.base).toMatch(/^\/v1\/media\/records\/imagery\/b64\.[A-Za-z0-9_-]+$/);
    expect(api).toHaveBeenCalledTimes(2); expect(vi.mocked(api).mock.calls[1][0]).toContain('/inspect?asset=rgb');
  });
  it('reports denied access and service errors without treating them as missing imagery', async () => {
    vi.mocked(api).mockRejectedValue(new ServiceApiError('private error detail', 403));
    await expect(resolvePreviewSource({ kind: 'product', filename: 'scene.SAFE' }, ['imagery'], signal())).rejects.toThrow('Preview access denied');
    expect(englishText(previewError(new ServiceApiError('private path',503)))).toBe('Preview temporarily unavailable.');
    expect(englishText(previewError(new ServiceApiError('private path',403)))).toBe('Preview access denied.');
    expect(englishText(previewError(new Error('private path')))).toBe('Preview temporarily unavailable.');
  });
  it.each([false, true])('does not select an accessible match when another collection denies the identity check (denied first: %s)', async deniedFirst => {
    const denied = () => Promise.reject(new ServiceApiError('private error detail', 403));
    const match = () => Promise.resolve({ items: [{ id: 'scene', collection: 'imagery', metadata: { filename: 'scene.SAFE' } }], total: 1 });
    vi.mocked(api).mockImplementationOnce(deniedFirst ? denied : match).mockImplementationOnce(deniedFirst ? match : denied);
    await expect(resolvePreviewSource({ kind: 'product', filename: 'scene.SAFE' }, deniedFirst ? ['restricted','imagery'] : ['imagery','restricted'], signal())).rejects.toThrow('Preview access denied');
    expect(api).toHaveBeenCalledTimes(2);
  });
  it('fails explicitly at the catalog admission budget instead of silently missing a source', async () => {
    vi.mocked(api).mockResolvedValue({ items: Array.from({length:64},(_,i)=>({name:`collection-${i}`})) });
    await expect(previewCollections(signal())).rejects.toThrow('budget');
  });
  it('limits concurrent metadata requests to four and removes canceled queued work', async () => {
    const finish: Array<() => void> = [];
    vi.mocked(api).mockImplementation(() => new Promise(resolve => finish.push(() => resolve({ items: [] }))));
    const controllers = Array.from({length:8},()=>new AbortController());
    const pending = controllers.map(c=>previewCollections(c.signal));
    expect(api).toHaveBeenCalledTimes(4);
    const canceled = expect(pending[7]).rejects.toThrow(); controllers[7].abort(); await canceled;
    for(let i=0;i<7;i++){ await vi.waitFor(()=>expect(finish[i]).toBeTypeOf('function')); finish[i](); }
    await Promise.all(pending.slice(0,7)); expect(api).toHaveBeenCalledTimes(7);
  });
});

describe('source chip geometry', () => {
  beforeEach(()=>{ vi.mocked(api).mockReset().mockResolvedValue({ lonlat: [-120,37] }); });
  it('crops an aligned 128-pixel embedding from its native tile without reading vectors', async () => {
    const result=await resolvePreviewImage(source(),locator,signal());
    expect(result.kind).toBe('chip'); expect(result.tiles).toHaveLength(1);
    expect(result.tiles[0]).toMatchObject({left:-100,top:0,width:200,height:200});
    expect(result.tiles[0].url).toContain('/tiles/1/0/0?stretch=none&asset=rgb');
    expect(vi.mocked(api).mock.calls[0][0]).toContain('/pixel?x=192&y=64&asset=rgb');
  });
  it('composes at most four native tiles when a chip straddles tile boundaries', async () => {
    const result=await resolvePreviewImage(source(),{...locator,chip_col:192,chip_row:192},signal());
    expect(result.kind).toBe('chip'); expect(result.tiles).toHaveLength(4);
    expect(result.tiles.map(t=>[t.left,t.top])).toEqual([[-150,-150],[50,-150],[-150,50],[50,50]]);
  });
  it('accounts for partial edge tiles without stretching their source pixels', async () => {
    const value=source(); value.inspection.width=300;value.inspection.height=300;
    const result=await resolvePreviewImage(value,{...locator,chip_col:256,chip_row:256,chip_size:32},signal());
    expect(result.tiles[0]).toMatchObject({left:0,top:0,width:137.5,height:137.5});
  });
  it.each([{chip_size:1024},{gsd:20},{chip_row:-1},{center_lat:NaN},{chip_col:500}])('labels a bounded scene fallback when the chip contract is invalid: %j', async changes => {
    const result=await resolvePreviewImage(source(),{...locator,...changes},signal());
    expect(result.kind).toBe('scene');expect(english.t(result.label.key, result.label.values)).toContain('alignment unavailable');expect(api).not.toHaveBeenCalled();
  });
  it('rejects a plausible pixel window whose georeferenced center belongs elsewhere', async () => {
    vi.mocked(api).mockResolvedValue({lonlat:[0,0]});
    const result=await resolvePreviewImage(source(),locator,signal());expect(result.kind).toBe('scene');expect(english.t(result.label.key, result.label.values)).toContain('alignment unavailable');
  });
});

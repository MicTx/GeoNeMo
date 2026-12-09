// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { api, ServiceApiError } from './api';
import type { components } from './generated/schema';
import type { Artifact } from './retrieval-api';
import { message, type LocalMessage } from '@/lib/i18n/messages';

type Schema = components['schemas'];
export type PreviewItem = Pick<Artifact, 'source' | 'locator'>;
export type PreviewTarget = { kind: 'catalog'; collection: string; record: string } | { kind: 'product'; filename: string };
export type PreviewSource = { base: string; inspection: Schema['MediaInspection']; asset: string | null; cloudFraction?: number };
export type PreviewTile = { url: string; left: number; top: number; width: number; height: number };
export type PreviewImage = { kind: 'chip' | 'scene'; label: LocalMessage; tiles: PreviewTile[] };
export const PREVIEW_KEY = 'embedding-preview';
class PreviewUnavailable extends Error {
  constructor(readonly copy: LocalMessage) { super(copy.key); }
}
const COLLECTION = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;

export function previewTarget(item: PreviewItem): PreviewTarget | null {
  if (item.source.authority === 'catalog') {
    try {
      const value: unknown = JSON.parse(item.source.source_id);
      if (Array.isArray(value) && value.length === 2 && typeof value[0] === 'string' && COLLECTION.test(value[0]) && typeof value[1] === 'string' && value[1].length > 0 && value[1].length <= 5500) return { kind: 'catalog', collection: value[0], record: value[1] };
    } catch { /* A malformed source is not authority to fetch an image. */ }
  }
  const filename = item.locator.product_name;
  if (item.source.authority === 'dataset' && typeof filename === 'string' && filename.length <= 1000 && !/[\\/\u0000-\u001f]/.test(filename) && /\.(SAFE|tiff?|jp2|png|jpe?g|webp)$/i.test(filename)) return { kind: 'product', filename };
  return null;
}

function mediaBase(collection: string, record: string) {
  const bytes = new TextEncoder().encode(record);
  const encoded = btoa(Array.from(bytes, byte => String.fromCharCode(byte)).join('')).replaceAll('+', '-').replaceAll('/', '_').replace(/=+$/g, '');
  return `/v1/media/records/${encodeURIComponent(collection)}/b64.${encoded}`;
}

// Bound metadata requests across all visible cards, including shared lookups.
let active = 0;
const waiting: Array<() => void> = [];
async function request<T>(path: string, signal: AbortSignal, init: RequestInit = {}): Promise<T> {
  signal.throwIfAborted();
  if (active >= 4) await new Promise<void>((resolve, reject) => {
    const enter = () => { signal.removeEventListener('abort', abort); resolve(); };
    const abort = () => { const index = waiting.indexOf(enter); if (index >= 0) waiting.splice(index, 1); reject(signal.reason ?? new DOMException('Aborted', 'AbortError')); };
    waiting.push(enter); signal.addEventListener('abort', abort, { once: true });
  });
  else active += 1;
  try { signal.throwIfAborted(); return await api<T>(path, { ...init, signal }); }
  finally { const next = waiting.shift(); if (next) next(); else active -= 1; }
}

export async function previewCollections(signal: AbortSignal): Promise<string[]> {
  const response = await request<Schema['CollectionList']>('/v1/catalog/collections', signal);
  // The public catalog directory admits at most 64 entries. Do not silently
  // claim complete filename discovery when that directory could be truncated.
  if (response.items.length >= 64) throw new PreviewUnavailable(message('Catalog inventory exceeds the preview lookup budget.'));
  return [...new Set(response.items.map(item => item.name))].filter(name => COLLECTION.test(name));
}

export async function resolvePreviewSource(target: PreviewTarget, collections: string[], signal: AbortSignal): Promise<PreviewSource> {
  let collection: string; let record: string; let cloudFraction: number | undefined;
  if (target.kind === 'catalog') ({ collection, record } = target);
  else {
    const matches: Schema['CatalogHit'][] = [];
    let denied = false;
    for (const name of collections) {
      let response: Schema['CatalogSearchPageResponse'];
      try {
        response = await request('/v1/catalog/search-page', signal, { method: 'POST', body: JSON.stringify({ collection: name, filters: { filename: target.filename }, limit: 2 }) });
      } catch (error) {
        if (error instanceof ServiceApiError && (error.status === 403 || error.status === 404)) { denied ||= error.status === 403; continue; }
        throw error;
      }
      if (response.next_cursor || response.total > 1 || matches.length + response.items.length > 1) throw new PreviewUnavailable(message('Multiple catalog images match this source.'));
      for (const item of response.items) {
        if (item.collection !== name || item.metadata?.filename !== target.filename) throw new PreviewUnavailable(message('Catalog image identity does not match this source.'));
        matches.push(item);
      }
    }
    if (denied) throw new PreviewUnavailable(message('Preview access denied.'));
    if (!matches.length) throw new PreviewUnavailable(message('Source image is not in the available catalog.'));
    ({ collection, id: record } = matches[0]);
    const value = matches[0].metadata?.cloud_fraction;
    if (typeof value === 'number' && Number.isFinite(value) && value >= 0 && value <= 1) cloudFraction = value;
  }
  const base = mediaBase(collection, record);
  let inspection = await request<Schema['MediaInspection']>(`${base}/inspect`, signal);
  const asset = inspection.preview_asset_id ?? inspection.selected_asset_id ?? null;
  if (asset && asset !== inspection.selected_asset_id) inspection = await request(`${base}/inspect?${new URLSearchParams({ asset })}`, signal);
  if (!Number.isInteger(inspection.width) || !Number.isInteger(inspection.height) || inspection.width < 1 || inspection.height < 1) throw new PreviewUnavailable(message('Source image dimensions are unavailable.'));
  return { base, inspection, asset, cloudFraction };
}

function scene(source: PreviewSource, reason: LocalMessage): PreviewImage {
  const query = new URLSearchParams({ max_width: '384', max_height: '384' });
  if (source.asset) query.set('asset', source.asset);
  return { kind: 'scene', label: message("Source scene · {p1}", { p1: reason }), tiles: [{ url: `/api/services${source.base}/preview?${query}`, left: 0, top: 0, width: 100, height: 100 }] };
}

function distanceMeters(first: number[], second: number[]) {
  const radians = Math.PI / 180;
  const lat = (second[1] - first[1]) * radians;
  const lon = (second[0] - first[0]) * radians;
  const a = Math.sin(lat / 2) ** 2 + Math.cos(first[1] * radians) * Math.cos(second[1] * radians) * Math.sin(lon / 2) ** 2;
  return 6371000 * 2 * Math.asin(Math.sqrt(Math.min(1, a)));
}

export async function resolvePreviewImage(source: PreviewSource, locator: PreviewItem['locator'], signal: AbortSignal): Promise<PreviewImage> {
  const { chip_col: x, chip_row: y, chip_size: size, gsd, center_lat: lat, center_lon: lon } = locator;
  if (x == null && y == null && size == null) return scene(source, message('chip window not recorded'));
  const values = [x, y, size, gsd, lat, lon];
  if (!values.every(value => typeof value === 'number' && Number.isFinite(value))) return scene(source, message('chip alignment unavailable'));
  const [left, top, length, resolution, latitude, longitude] = values as number[];
  const info = source.inspection;
  const asset = info.assets?.find(item => item.id === source.asset);
  if (!Number.isInteger(left) || !Number.isInteger(top) || !Number.isInteger(length) || left < 0 || top < 0 || length < 1 || length > 256 || resolution <= 0 || latitude < -90 || latitude > 90 || longitude < -180 || longitude > 180 || left + length > info.width || top + length > info.height || info.tile_size !== 256 || !asset || asset.resolution_m !== resolution || asset.spectral_band !== 'TCI' || info.georeferencing?.status !== 'supported') return scene(source, message('chip alignment unavailable'));
  const params = new URLSearchParams({ x: String(left + Math.floor(length / 2)), y: String(top + Math.floor(length / 2)) });
  if (source.asset) params.set('asset', source.asset);
  const pixel = await request<Schema['MediaPixel']>(`${source.base}/pixel?${params}`, signal);
  if (!pixel.lonlat || pixel.lonlat.length !== 2 || !pixel.lonlat.every(Number.isFinite) || distanceMeters(pixel.lonlat, [longitude, latitude]) > Math.max(5, resolution * 1.5)) return scene(source, message('chip alignment unavailable'));
  const tiles: PreviewTile[] = [];
  const maxLevel = Math.max(0, Math.ceil(Math.log2(Math.max(info.width, info.height) / 256)));
  for (let row = Math.floor(top / 256); row <= Math.floor((top + length - 1) / 256); row++) {
    for (let col = Math.floor(left / 256); col <= Math.floor((left + length - 1) / 256); col++) {
      const query = new URLSearchParams({ stretch: 'none' });
      if (source.asset) query.set('asset', source.asset);
      tiles.push({ url: `/api/services${source.base}/tiles/${maxLevel}/${col}/${row}?${query}`, left: (col * 256 - left) / length * 100, top: (row * 256 - top) / length * 100, width: Math.min(256, info.width - col * 256) / length * 100, height: Math.min(256, info.height - row * 256) / length * 100 });
    }
  }
  return { kind: 'chip', label: message('RGB chip preview · {p1} × {p2} pixels', { p1: length, p2: length }), tiles };
}

export function previewError(error: unknown): LocalMessage {
  if (error instanceof ServiceApiError) {
    if (error.status === 401 || error.status === 403) return message("Preview access denied.");
    if (error.status === 404 || error.status === 415) return message("Source image is unavailable.");
    return message("Preview temporarily unavailable.");
  }
  return error instanceof PreviewUnavailable ? error.copy : message("Preview temporarily unavailable.");
}

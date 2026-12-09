// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import { useLocale } from "@/components/locale-provider";
import { useEffect, useRef, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { FileText, MapPin } from 'lucide-react';
import { useServiceSession } from '@/components/query-provider';
import { PREVIEW_KEY, previewCollections, previewError, previewTarget, resolvePreviewImage, resolvePreviewSource, type PreviewImage, type PreviewItem, type PreviewTarget } from '@/lib/embedding-previews';

function Fallback({ message: text, document = false }: { message: string; document?: boolean }) {
  const Icon = document ? FileText : MapPin;
  return <div title={text} className="absolute inset-0 flex flex-col items-center justify-center gap-2 p-2 text-muted-foreground"><Icon size={22} aria-hidden="true" /><span className="text-center text-xs">{text}</span></div>;
}

function ResolvedImage({ image, cloudFraction }: { image: PreviewImage; cloudFraction?: number }) {
  const { t, text: localText } = useLocale();
  const [loaded, setLoaded] = useState<string[]>([]);
  const [failed, setFailed] = useState(false);
  if (failed) return <Fallback message={t("Source image could not be loaded.")} />;
  return <>
    <div role="img" aria-label={localText(image.label)} className={image.kind === 'chip' ? 'absolute inset-y-0 left-1/2 aspect-square h-full -translate-x-1/2 overflow-hidden' : 'absolute inset-0 overflow-hidden'}>
      {image.tiles.map(tile => <img key={tile.url} src={tile.url} alt="" aria-hidden="true" loading="lazy" decoding="async" className={`absolute max-w-none ${image.kind === 'scene' ? 'object-contain' : ''}`} style={{ left: `${tile.left}%`, top: `${tile.top}%`, width: `${tile.width}%`, height: `${tile.height}%` }} onLoad={() => setLoaded(previous => previous.includes(tile.url) ? previous : [...previous, tile.url])} onError={() => setFailed(true)} />)}
    </div>
    {loaded.length < image.tiles.length && <span role="status" className="absolute inset-0 flex items-center justify-center bg-muted/80 text-xs text-muted-foreground">{t("Loading source image…")}</span>}
    <span className="absolute inset-x-0 bottom-0 bg-black/65 px-2 py-1 text-[10px] text-white">{localText(image.label)}{cloudFraction != null && t("· scene cloud {p1}%", { p1: Math.round(cloudFraction * 100) })}</span>
  </>;
}

function ImagePreview({ item, target }: { item: PreviewItem; target: PreviewTarget }) {
  const { t, text: localText } = useLocale();
  const session = useServiceSession();
  const element = useRef<HTMLDivElement>(null);
  const [visible, setVisible] = useState(typeof IntersectionObserver === 'undefined');
  useEffect(() => {
    if (typeof IntersectionObserver === 'undefined' || !element.current) return;
    const observer = new IntersectionObserver(entries => setVisible(entries.some(entry => entry.isIntersecting)), { rootMargin: '200px' });
    observer.observe(element.current);
    return () => observer.disconnect();
  }, []);
  const enabled = visible && session !== 'pending';
  const options = { staleTime: 300_000, gcTime: 600_000, retry: false, refetchOnWindowFocus: false } as const;
  const collections = useQuery({ queryKey: [PREVIEW_KEY, session, 'collections'], queryFn: ({ signal }) => previewCollections(signal), enabled: enabled && target.kind === 'product', ...options });
  const source = useQuery({ queryKey: [PREVIEW_KEY, session, 'source', target], queryFn: ({ signal }) => resolvePreviewSource(target, collections.data ?? [], signal), enabled: enabled && (target.kind === 'catalog' || collections.isSuccess), ...options });
  const image = useQuery({ queryKey: [PREVIEW_KEY, session, 'image', source.data?.base, source.data?.asset, source.dataUpdatedAt, ...['chip_col','chip_row','chip_size','gsd','center_lat','center_lon'].map(key => item.locator[key])], queryFn: ({ signal }) => resolvePreviewImage(source.data!, item.locator, signal), enabled: enabled && source.isSuccess, ...options });
  const error = (target.kind === 'product' && collections.error) || source.error || image.error;
  return <div ref={element} className="absolute inset-0">{error ? <Fallback message={localText(previewError(error))} /> : image.data ? <ResolvedImage key={`${session}:${JSON.stringify(image.data.tiles)}`} image={image.data} cloudFraction={source.data?.cloudFraction} /> : <Fallback message={visible ? t("Loading source preview…") : t("Source preview loads when visible")} />}</div>;
}

export function EmbeddingSourcePreview({ item, layout }: { item: PreviewItem; layout: 'grid' | 'list' }) {
  const { t } = useLocale();
  const target = previewTarget(item);
  return <div className={`relative overflow-hidden bg-muted/40 ${layout === 'grid' ? 'aspect-[4/3] w-full border-b' : 'h-16 w-16 shrink-0 rounded'}`}>
    {target ? <ImagePreview key={JSON.stringify(target)} item={item} target={target} /> : <Fallback document={item.source.authority === 'gkb'} message={item.source.authority === 'gkb' ? t("Document source") : t("Original image not recorded")} />}
  </div>;
}

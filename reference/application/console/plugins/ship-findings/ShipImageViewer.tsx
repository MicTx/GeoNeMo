// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import { message, type LocalMessage } from "@/lib/i18n/messages";
import { useLocale } from "@/components/locale-provider";
import { useEffect, useRef, useState } from "react";
import type OpenSeadragon from "openseadragon";
import type { components } from "@/lib/generated/schema";
import { Button } from "@/components/ui/button";

type Source = components["schemas"]["GkbShipTileSource"];

export function ShipImageViewer({ source, pixel, onReady }: {
  source: Source; pixel: number[] | null; onReady: (ready: boolean) => void;
}) {
  const { t, text: localText } = useLocale();
  const host = useRef<HTMLDivElement>(null);
  const viewer = useRef<OpenSeadragon.Viewer | null>(null);
  const [zoom, setZoom] = useState<number | null>(null);
  const [error, setError] = useState<string | null | LocalMessage>(null);
  const [loading, setLoading] = useState(true);
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    let disposed = false;
    let next: OpenSeadragon.Viewer | null = null;
    setLoading(true); setError(null); setZoom(null); onReady(false);
    void import("openseadragon").then(({ default: createViewer }) => {
      if (disposed || !host.current) return;
      next = createViewer({
        element: host.current, showNavigator: true, showNavigationControl: false,
        animationTime: 0.3, imageLoaderLimit: 4, timeout: 120000,
        tileRetryMax: 2, tileRetryDelay: 1000,
        tileSources: {
          width: source.width, height: source.height, tileSize: source.tile_size,
          minLevel: 0, maxLevel: source.max_level,
          getTileUrl: (level: number, x: number, y: number) =>
            `/api/services${source.tile_endpoint}/${level}/${x}/${y}`,
        },
      });
      viewer.current = next;
      const updateZoom = () => {
        const value = next?.viewport.viewportToImageZoom(next.viewport.getZoom());
        setZoom(value != null && Number.isFinite(value) && value > 0 ? value : null);
      };
      next.addHandler("open", updateZoom);
      next.addHandler("zoom", updateZoom);
      next.addHandler("tile-loaded", () => {
        setLoading(false); setError(null); onReady(true);
      });
      next.addHandler("tile-load-failed", () => {
        setLoading(false); onReady(false);
        setError(message("Some image tiles could not load. The viewer retries automatically; retry the image if needed."));
      });
      next.addHandler("open-failed", () => {
        setLoading(false); onReady(false); setError(message("The image could not be opened. Retry the image."));
      });
    }).catch(() => {
      if (!disposed) { setLoading(false); setError(message("The image viewer could not load. Retry the image.")); }
    });
    return () => { disposed = true; next?.destroy(); viewer.current = null; };
  }, [source, onReady, attempt]);

  useEffect(() => {
    const current = viewer.current;
    if (!current || !pixel) return;
    current.viewport.panTo(current.viewport.imageToViewportCoordinates(pixel[0], pixel[1]));
    current.viewport.zoomTo(current.viewport.imageToViewportZoom(4));
  }, [pixel]);

  return <div className="space-y-2">
    <div className="flex flex-wrap items-center gap-2">
      <Button variant="outline" onClick={() => viewer.current?.viewport.goHome()}>{t("Fit")}</Button>
      <Button variant="outline" onClick={() => {
        const current = viewer.current;
        if (current) current.viewport.zoomTo(current.viewport.imageToViewportZoom(1));
      }}>1:1</Button>
      <Button variant="outline" aria-label={t("Zoom out")} onClick={() => viewer.current?.viewport.zoomBy(0.5)}>−</Button>
      <Button variant="outline" aria-label={t("Zoom in")} onClick={() => viewer.current?.viewport.zoomBy(2)}>+</Button>
      <span>{zoom == null ? t("Zoom pending") : t("{p1}% · {p2} screen px/source px", { p1: Math.round(zoom * 100), p2: zoom.toFixed(2) })}</span>
      <span>{t("Wheel: zoom · drag: pan · circles leave target centers visible")}</span>
    </div>
    {loading && <p>{t("Loading image tiles…")}</p>}
    {error && <div><p role="alert">{localText(error)}</p><Button onClick={() => setAttempt(value => value + 1)}>{t("Retry image")}</Button></div>}
    <div ref={host} aria-label={t("Satellite ship findings image")} className="h-[600px] w-full border bg-black" />
  </div>;
}

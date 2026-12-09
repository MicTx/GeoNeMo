// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import { message, type LocalMessage, type MessageKey } from "@/lib/i18n/messages";
import { useLocale } from "@/components/locale-provider";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type OpenSeadragon from "openseadragon";
import {
  BarChart3,
  ChevronLeft,
  ChevronRight,
  Copy,
  Download,
  ExternalLink,
  Loader2,
  X,
} from "lucide-react";
import { collectionApi as api } from "@/lib/collection-adapter";
import { collectionMapLinks, isInspectorInteractiveTarget } from "@/lib/collection-adapter";
import type {
  CollectionInspect,
  CollectionRecord,
  HistogramResponse,
  PixelInspect,
} from "@/lib/collection-adapter";
import { RelatedRetrieval } from "./RelatedRetrieval";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Select } from "@/components/ui/select";

interface Props {
  record: CollectionRecord;
  hasPrevious: boolean;
  hasNext: boolean;
  onPrevious: () => void;
  onNext: () => void;
  onClose: () => void;
  onInspectId: (id: string) => void;
}

type Tab = "visual" | "metadata" | "location" | "related";

function geometryBounds(geometry: unknown): number[] | null {
  const values: number[] = [];
  const visit = (value: unknown) => {
    if (!Array.isArray(value)) return;
    if (value.length >= 2 && typeof value[0] === "number" && typeof value[1] === "number") {
      values.push(value[0], value[1]);
    } else value.forEach(visit);
  };
  if (geometry && typeof geometry === "object") {
    visit((geometry as { coordinates?: unknown }).coordinates);
  }
  if (!values.length) return null;
  const xs = values.filter((_, index) => index % 2 === 0);
  const ys = values.filter((_, index) => index % 2 === 1);
  return [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)];
}

function MetadataView({ record }: { record: CollectionRecord }) {
  const { t } = useLocale();
  const [search, setSearch] = useState("");
  const groups = useMemo(() => {
    const flatten = (value: unknown, prefix = ""): Array<[string, unknown]> => {
      if (value && typeof value === "object" && !Array.isArray(value)) {
        return Object.entries(value as Record<string, unknown>).flatMap(([key, child]) =>
          flatten(child, prefix ? `${prefix}.${key}` : key),
        );
      }
      return [[prefix, value]];
    };
    const needle = search.toLowerCase();
    const rows = flatten(record.payload).filter(
      ([key, value]) =>
        !needle ||
        key.toLowerCase().includes(needle) ||
        String(value).toLowerCase().includes(needle),
    );
    const grouped: Record<string, Array<[string, unknown]>> = {
      Source: [],
      Catalog: [],
      Geospatial: [],
      Internal: [],
    };
    for (const row of rows) {
      const key = row[0];
      if (key.startsWith("preview_") || key === "source_id") grouped.Internal.push(row);
      else if (key.startsWith("geo_") || key === "crs" || key === "transform") {
        grouped.Geospatial.push(row);
      } else if (["path", "filename", "format", "width", "height"].includes(key)) {
        grouped.Source.push(row);
      } else grouped.Catalog.push(row);
    }
    return grouped;
  }, [record.payload, search]);
  return (
    <div className="space-y-3">
      <div className="flex gap-2">
        <Input
          value={search}
          onChange={(event) => setSearch(event.target.value)}
          placeholder={t("Search metadata…")}
        />
        <Button
          variant="outline"
          size="icon"
          title={t("Copy raw metadata JSON")}
          onClick={() => navigator.clipboard.writeText(JSON.stringify(record.payload, null, 2))}
        >
          <Copy className="h-4 w-4" />
        </Button>
      </div>
      {Object.entries(groups).map(
        ([group, rows]) =>
          rows.length > 0 && (
            <section key={group}>
              <h3 className="mb-1 text-xs font-semibold uppercase tracking-wide text-muted-foreground">
                {group}
              </h3>
              <dl className="divide-y divide-border rounded-md border border-border">
                {rows.map(([key, value]) => (
                  <div
                    key={key}
                    className="grid grid-cols-[minmax(8rem,35%)_1fr_auto] gap-3 px-3 py-2 text-xs"
                  >
                    <dt className="break-all font-medium">{key}</dt>
                    <dd className="break-all text-muted-foreground">
                      {typeof value === "string" ? value : JSON.stringify(value)}
                    </dd>
                    <button
                      type="button"
                      title={t("Copy {p1}", { p1: key })}
                      onClick={() =>
                        navigator.clipboard.writeText(
                          typeof value === "string" ? value : JSON.stringify(value),
                        )
                      }
                    >
                      <Copy className="h-3 w-3" />
                    </button>
                  </div>
                ))}
              </dl>
            </section>
          ),
      )}
      <details>
        <summary className="cursor-pointer text-xs text-muted-foreground">{t("Raw JSON")}</summary>
        <pre className="mt-2 max-h-80 overflow-auto rounded-md bg-muted p-3 text-xs">
          {JSON.stringify(record.payload, null, 2)}
        </pre>
      </details>
    </div>
  );
}

export function CollectionInspector({
  record,
  hasPrevious,
  hasNext,
  onPrevious,
  onNext,
  onClose,
  onInspectId,
}: Props) {
  const { t, intlLocale, text: localText } = useLocale();
  const host = useRef<HTMLDivElement>(null);
  const viewer = useRef<OpenSeadragon.Viewer | null>(null);
  const inspectionRequest = useRef(0);
  const companionRequest = useRef(0);
  const [detail, setDetail] = useState<CollectionInspect | null>(null);
  const [tab, setTab] = useState<Tab>("visual");
  const [bands, setBands] = useState("1,2,3");
  const [stretch, setStretch] = useState("percentile");
  const [pixel, setPixel] = useState<PixelInspect | null>(null);
  const [histogram, setHistogram] = useState<HistogramResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [zoom, setZoom] = useState(1);
  const [viewerLoading, setViewerLoading] = useState(true);
  const [viewerError, setViewerError] = useState<string | null | LocalMessage>(null);
  const [companionFailed, setCompanionFailed] = useState(false);
  const [assetError, setAssetError] = useState<string | null | LocalMessage>(null);

  const resetInspectionState = useCallback(() => {
    companionRequest.current += 1;
    setPixel(null);
    setHistogram(null);
    setViewerLoading(true);
    setViewerError(null);
    setZoom(1);
    viewer.current?.destroy();
    viewer.current = null;
  }, []);

  const applyInspection = useCallback((data: CollectionInspect) => {
    setDetail(data);
    if (data.source) {
      setBands(
        Array.from(
          { length: Math.min(3, data.source.band_count) },
          (_, index) => index + 1,
        ).join(","),
      );
    }
  }, []);

  useEffect(() => {
    const request = ++inspectionRequest.current;
    setLoading(true);
    setDetail(null);
    resetInspectionState();
    setCompanionFailed(false);
    setAssetError(null);
    api
      .inspectCollectionRecord(record.id)
      .then((data) => {
        if (inspectionRequest.current === request) applyInspection(data);
      })
      .finally(() => {
        if (inspectionRequest.current === request) setLoading(false);
      });
    return () => { inspectionRequest.current += 1; };
  }, [applyInspection, record.id, resetInspectionState]);

  const selectAsset = useCallback((asset: string) => {
    const request = ++inspectionRequest.current;
    setLoading(true);
    setAssetError(null);
    api.inspectCollectionRecord(record.id, asset)
      .then((data) => {
        if (inspectionRequest.current === request) {
          resetInspectionState();
          applyInspection(data);
        }
      })
      .catch(() => {
        if (inspectionRequest.current === request) {
          setAssetError(message("The selected asset could not be opened. The previous asset remains active."));
        }
      })
      .finally(() => {
        if (inspectionRequest.current === request) setLoading(false);
      });
  }, [applyInspection, record.id, resetInspectionState]);

  const selectedAsset = detail?.source?.selected_asset_id ?? null;

  const loadPixel = useCallback(
    (x: number, y: number) => {
      const request = ++companionRequest.current;
      api.inspectCollectionPixel(record.id, x, y, selectedAsset)
        .then((value) => {
          if (companionRequest.current === request) setPixel(value);
        })
        .catch(() => {
          if (companionRequest.current === request) setPixel(null);
        });
    },
    [record.id, selectedAsset],
  );

  useEffect(() => {
    if (!detail || !host.current || tab !== "visual") return;
    viewer.current?.destroy();
    const bandArg = encodeURIComponent(bands);
    let disposed = false;
    let next: OpenSeadragon.Viewer | null = null;
    void import("openseadragon").then((module) => {
      if (disposed || !host.current || !detail.source) return;
      const createViewer = module.default;
      const source = detail.source;
      next = createViewer({
        element: host.current,
        showNavigator: true,
        showNavigationControl: false,
        showRotationControl: false,
        animationTime: 0.3,
        imageLoaderLimit: 4,
        timeout: 120000,
        tileRetryMax: 2,
        tileRetryDelay: 1000,
        tileSources: {
          width: source.width,
          height: source.height,
          tileSize: source.tile_size,
          minLevel: 0,
          maxLevel: source.max_level,
          getTileUrl: (level: number, x: number, y: number) =>
            `${source.tile_endpoint}/${level}/${x}/${y}?bands=${bandArg}&stretch=${stretch}${selectedAsset ? `&asset=${encodeURIComponent(selectedAsset)}` : ""}`,
        },
      });
      next.addHandler("canvas-click", (event) => {
        if (!next) return;
        const viewportPoint = next.viewport.pointFromPixel(event.position);
        const imagePoint = next.viewport.viewportToImageCoordinates(viewportPoint);
        loadPixel(Math.floor(imagePoint.x), Math.floor(imagePoint.y));
      });
      const updateZoom = () => {
        if (next) {
          setZoom(next.viewport.viewportToImageZoom(next.viewport.getZoom()));
        }
      };
      next.addHandler("open", updateZoom);
      next.addHandler("zoom", updateZoom);
      next.addHandler("tile-loaded", () => {
        setViewerLoading(false);
        setViewerError(null);
      });
      next.addHandler("tile-load-failed", () => {
        setViewerLoading(false);
        setViewerError(message("Some image tiles timed out. The viewer will retry them."));
      });
      next.addHandler("open-failed", () => {
        setViewerLoading(false);
        setViewerError(message("The source image could not be opened."));
      });
      viewer.current = next;
    });
    return () => {
      disposed = true;
      next?.destroy();
      viewer.current = null;
    };
  }, [bands, detail, loadPixel, selectedAsset, stretch, tab]);

  useEffect(() => {
    const handler = (event: KeyboardEvent) => {
      if (isInspectorInteractiveTarget(event.target)) return;
      if (event.key === "Escape") onClose();
      if (event.key === "ArrowLeft" && hasPrevious) onPrevious();
      if (event.key === "ArrowRight" && hasNext) onNext();
    };
    window.addEventListener("keydown", handler);
    return () => window.removeEventListener("keydown", handler);
  }, [hasNext, hasPrevious, onClose, onNext, onPrevious]);

  const catalogBounds = geometryBounds(detail?.record.payload.geometry);
  const locationBounds = detail?.source?.geo_bbox ?? catalogBounds;
  const links = collectionMapLinks(locationBounds, pixel);
  const tabs: Array<[Tab, MessageKey]> = [
    ["visual", "Visual"],
    ["metadata", "Metadata"],
    ["location", "Location"],
    ["related", "Related"],
  ];

  return (
    <aside className="fixed inset-0 z-40 flex min-h-0 flex-col bg-background lg:static lg:z-auto lg:h-full lg:min-w-0 lg:border-l lg:border-border">
      <header className="flex items-center gap-2 border-b border-border px-3 py-2">
        <Button aria-label={t("Previous records")} variant="ghost" size="icon" onClick={onPrevious} disabled={!hasPrevious}>
          <ChevronLeft className="h-4 w-4" />
        </Button>
        <Button aria-label={t("Next records")} variant="ghost" size="icon" onClick={onNext} disabled={!hasNext}>
          <ChevronRight className="h-4 w-4" />
        </Button>
        <div className="min-w-0 flex-1">
          <p className="truncate text-sm font-medium">{record.filename}</p>
          <p className="truncate text-[11px] text-muted-foreground">{record.path}</p>
        </div>
        {detail?.source && (
          <a href={api.collectionDownloadUrl(record.id, selectedAsset)}>
            <Button variant="outline" size="icon" title={t("Download selected asset")} aria-label={t("Download selected asset")}>
              <Download className="h-4 w-4" />
            </Button>
          </a>
        )}
        <Button aria-label={t("Close")} variant="ghost" size="icon" onClick={onClose}>
          <X className="h-4 w-4" />
        </Button>
      </header>

      <div className="flex gap-1 border-b border-border px-3 py-2">
        {tabs.map(([value, label]) => (
          <Button
            key={value}
            variant={tab === value ? "secondary" : "ghost"}
            size="sm"
            onClick={() => setTab(value)}
          >
            {t(label)}
          </Button>
        ))}
      </div>

      <div className="min-h-0 flex-1 overflow-auto p-3">
        {loading && (
          <div className="flex h-full items-center justify-center">
            <Loader2 className="h-6 w-6 animate-spin" />
          </div>
        )}
        {!loading && detail && !detail.source && tab === "visual" && (
          <div className="space-y-3">
            <p className="rounded-md border border-amber-500/40 bg-amber-500/10 p-3 text-sm">
              {t("The native {p1} raster is unavailable. Showing the configured same-scene companion preview; native bands, pixels, histograms, tiles, and download remain unavailable.", { p1: String(detail.record.payload.product ?? "source") })}
            </p>
            {!companionFailed ? (
              <img
                src={detail.record.src}
                alt={t("Same-scene companion preview for {p1}", { p1: detail.record.filename })}
                className="max-h-[65vh] w-full rounded-md bg-black object-contain"
                onError={() => setCompanionFailed(true)}
              />
            ) : (
              <p role="alert" className="rounded-md border border-border p-4 text-sm text-muted-foreground">
                {t("Neither the native source nor a configured companion preview is available. Metadata and location inspection remain available.")}
              </p>
            )}
          </div>
        )}
        {!loading && detail?.source && tab === "visual" && (
          <div className="space-y-3">
            {assetError && (
              <p role="alert" className="rounded-md border border-amber-500/40 bg-amber-500/10 p-2 text-xs">
                {localText(assetError)}
              </p>
            )}
            {detail.source.assets.filter((asset) => asset.roles.includes("inspection") || asset.roles.includes("raw")).length > 1 && (
              <div>
                <label className="mb-1 block text-[11px] text-muted-foreground" htmlFor="inspection-asset">
                  {t("Inspection asset")}
                </label>
                <Select
                  id="inspection-asset"
                  value={selectedAsset ?? ""}
                  onChange={(event) => selectAsset(event.target.value)}
                >
                  {detail.source.assets
                    .filter((asset) => asset.roles.includes("inspection") || asset.roles.includes("raw"))
                    .map((asset) => (
                      <option key={asset.id} value={asset.id}>{asset.label}</option>
                    ))}
                </Select>
              </div>
            )}
            <div className="relative">
              <div ref={host} className="h-[55vh] min-h-80 overflow-hidden rounded-md bg-black" />
              {viewerLoading && (
                <div
                  className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center gap-2 rounded-md bg-black/55 text-white"
                  role="status"
                  aria-label={t("Loading full-resolution image")}
                >
                  <Loader2 className="h-8 w-8 animate-spin" />
                  <span className="text-sm">{t("Loading full-resolution image…")}</span>
                </div>
              )}
            </div>
            {viewerError && (
              <p className="rounded-md border border-amber-500/40 bg-amber-500/10 p-2 text-xs">
                {localText(viewerError)}
              </p>
            )}
            <div className="flex flex-wrap items-end gap-2">
              <div>
                <label className="mb-1 block text-[11px] text-muted-foreground">{t("Bands")}</label>
                <Input
                  value={bands}
                  onChange={(event) => setBands(event.target.value)}
                  className="w-28"
                  title={t("One grayscale band or three RGB bands, e.g. 1,2,3")}
                />
              </div>
              <div>
                <label className="mb-1 block text-[11px] text-muted-foreground">{t("Stretch")}</label>
                <Select value={stretch} onChange={(event) => setStretch(event.target.value)}>
                  <option value="percentile">{t("2–98% display")}</option>
                  <option value="minmax">{t("Global min/max")}</option>
                  <option value="none">{t("Native dtype range")}</option>
                </Select>
              </div>
              <Button
                variant="outline"
                onClick={() => {
                  const request = ++companionRequest.current;
                  api.getCollectionHistogram(record.id, bands, selectedAsset).then((value) => {
                    if (companionRequest.current === request) setHistogram(value);
                  }).catch(() => {
                    if (companionRequest.current === request) setHistogram(null);
                  });
                }}
              >
                <BarChart3 className="h-4 w-4" />
                {t("Analyze")}
              </Button>
              <Button variant="outline" onClick={() => viewer.current?.viewport.goHome()}>
                {t("Fit")}
              </Button>
              <Button
                variant="outline"
                onClick={() => {
                  const current = viewer.current;
                  if (!current) return;
                  current.viewport.zoomTo(current.viewport.imageToViewportZoom(1));
                }}
              >
                {t("1:1 pixels")}
              </Button>
              <Button
                variant="outline"
                onClick={() => host.current?.requestFullscreen()}
              >
                {t("Fullscreen")}
              </Button>
            </div>
            <p className="text-xs text-muted-foreground">
              {detail.source.assets.find((asset) => asset.id === selectedAsset)?.label && `${detail.source.assets.find((asset) => asset.id === selectedAsset)?.label} · `}
              {t("{p1}×{p2} · {p3} band(s) ·", { p1: detail.source.width, p2: detail.source.height, p3: detail.source.band_count })}
              {detail.source.assets.find((asset) => asset.id === selectedAsset)?.resolution_m != null && `${detail.source.assets.find((asset) => asset.id === selectedAsset)?.resolution_m} m · `}
              {t("{p1}× native scale · click the image for exact", { p1: zoom.toFixed(2) }) + " "}
              {detail.source.native_values ? t("source") : t("display")}{" " + t("values")}
            </p>
            {detail.source.remote_rendered && (
              <p className="rounded-md border border-amber-500/40 bg-amber-500/10 p-2 text-xs">
                {t("Production compatibility mode: this is a full-size, display-rendered image from the production media service. Native source band values are unavailable until the inspection API is deployed there.")}
              </p>
            )}
            {pixel && (
              <div className="rounded-md border border-border p-2 text-xs">
                {t("Pixel ({p1}, {p2}) · values", { p1: pixel.x, p2: pixel.y }) + " "}{pixel.values.join(", ")}
                {pixel.nodata ? t("· nodata") : ""}
                {pixel.lonlat && t("· lon/lat {p1}, {p2}", { p1: pixel.lonlat[0].toFixed(6), p2: pixel.lonlat[1].toFixed(6) })}
              </div>
            )}
            {histogram && (
              <div className="space-y-1 rounded-md border border-border p-2 text-xs">
                <p className="text-muted-foreground">
                  {histogram.value_kind === "display_rgb_uint8"
                    ? t("Sampled display RGB statistics")
                    : t("Sampled native statistics")}
                  {" " + t("· {p1} channel-value samples", { p1: histogram.sample_size.toLocaleString(intlLocale) })}
                </p>
                {histogram.bands.map((band) => (
                  <div key={band.band} className="space-y-1">
                    <p>
                      {histogram.channel_names[band.band - 1] ?? t("Band {p1}", { p1: band.band })}{t(": min") + " "}
                      {band.min.toPrecision(5)}{" " + t("· max") + " "}
                      {band.max.toPrecision(5)}{" " + t("· mean") + " "}{band.mean.toPrecision(5)} · σ{" "}
                      {band.stddev.toPrecision(5)}
                    </p>
                    <div
                      className="flex h-16 items-end gap-px"
                      role="img"
                      aria-label={t("Sampled histogram for {p1}", { p1: histogram.channel_names[band.band - 1] ?? `band ${band.band}` })}
                    >
                      {band.counts.map((count, index) => {
                        const peak = Math.max(...band.counts, 1);
                        return (
                          <span
                            key={index}
                            className="min-w-0 flex-1 bg-primary/70"
                            style={{ height: `${Math.max(1, (count / peak) * 100)}%` }}
                          />
                        );
                      })}
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}
        {!loading && detail && tab === "metadata" && <MetadataView record={detail.record} />}
        {!loading && detail && tab === "location" && (
          <div className="space-y-3 text-sm">
            <dl className="grid grid-cols-[8rem_1fr] gap-2 rounded-md border border-border p-3">
              <dt className="text-muted-foreground">{t("CRS")}</dt>
              <dd>{detail.source?.crs ?? t("Not georeferenced")}</dd>
              <dt className="text-muted-foreground">{t("Footprint")}</dt>
              <dd className="break-all">{locationBounds?.join(", ") ?? t("Unavailable")}</dd>
              <dt className="text-muted-foreground">{t("Inspection point")}</dt>
              <dd>{links ? `${links.lat.toFixed(6)}, ${links.lon.toFixed(6)}` : t("Unavailable")}</dd>
            </dl>
            {links && (
              <div className="flex flex-wrap gap-2">
                <a href={links.satellite} target="_blank" rel="noreferrer">
                  <Button>
                    <ExternalLink className="h-4 w-4" />
                    {t("Google Maps Satellite")}
                  </Button>
                </a>
                <a href={links.street} target="_blank" rel="noreferrer">
                  <Button variant="outline">
                    <ExternalLink className="h-4 w-4" />
                    {t("Street View")}
                  </Button>
                </a>
              </div>
            )}
            <p className="text-xs text-muted-foreground">
              {t("Opens currently available external imagery; it may not match the source acquisition date, and Street View coverage varies.")}
            </p>
          </div>
        )}
        {!loading && tab === "related" && <RelatedRetrieval
          key={JSON.stringify([record.collection, record.id])}
          collection={record.collection ?? ""} recordId={record.id} onInspectId={onInspectId}
        />}
      </div>
    </aside>
  );
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import { issue, LocalError, message, type LocalMessage } from "@/lib/i18n/messages";
import { useLocale } from "@/components/locale-provider";
import dynamic from "next/dynamic";
import { useEffect, useMemo, useRef, useState } from "react";
import { Eye, EyeOff, Focus, ImagePlus, Loader2, PanelRightOpen, RotateCcw, Trash2 } from "lucide-react";
import type {
  CatalogGlobeBounds,
  CatalogGlobeFootprints,
  CatalogGlobeImageOverlay,
  CatalogGlobeRendererStatus,
} from "./CatalogGlobeCanvas";
import {
  normalizeCatalogFootprints,
  validateClockwiseImageCorners,
} from "@/lib/catalog-geometry";
import type { CollectionFilter, CollectionRecord } from "@/lib/collection-adapter";
import { collectionApi as api } from "@/lib/collection-adapter";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Select } from "@/components/ui/select";

const CatalogGlobeCanvas = dynamic(
  () => import("./CatalogGlobeCanvas").then((module) => module.CatalogGlobeCanvas),
  {
    ssr: false,
    loading: GlobeLoading,
  },
);

function GlobeLoading() {
  const { t } = useLocale();
  return (
    <div className="flex h-[38rem] min-h-[24rem] items-center justify-center rounded-md bg-slate-950 text-sm text-slate-300">
      <Loader2 className="mr-2 h-4 w-4 animate-spin" /> {t("Preparing globe…")}
    </div>
  );
}

const SERVICE_PAGE_SIZE = 500;
const SIDEBAR_PAGE_SIZE = 100;
const MAX_OVERLAYS = 8;

type Criteria = {
  query: string;
  filters: CollectionFilter[];
  sort: { field: string; direction: "asc" | "desc" };
};

type Props = {
  active: boolean;
  collection: string;
  criteria: Criteria;
  onOpenDetails(record: CollectionRecord): void;
};

type LoadState = "idle" | "loading" | "complete" | "partial" | "error";

type LoadedOverlay = CatalogGlobeImageOverlay & {
  assetId: string | null;
  availableAssets: Array<{ id: string; label: string }>;
};

function recordBbox(record: CollectionRecord): unknown {
  const candidate = record.payload.bbox ?? record.payload.geo_bbox;
  return Array.isArray(candidate) ? candidate : undefined;
}

function footprintOnlyRecord(record: CollectionRecord): CollectionRecord {
  const payload: Record<string, unknown> = { source_id: record.id };
  if (Array.isArray(record.payload.bbox)) payload.bbox = record.payload.bbox;
  if (Array.isArray(record.payload.geo_bbox)) payload.geo_bbox = record.payload.geo_bbox;
  return {
    ...record,
    path: record.id,
    src: "",
    width: null,
    height: null,
    payload,
  };
}

function footprintGeoJson(records: readonly CollectionRecord[]) {
  const normalized = normalizeCatalogFootprints(
    records.map((record) => ({ id: record.id, geometry: record.geometry, bbox: recordBbox(record) })),
  );
  const collection: CatalogGlobeFootprints = {
    type: "FeatureCollection",
    features: normalized.footprints.flatMap((footprint) =>
      footprint.parts.map((part) => ({
        type: "Feature" as const,
        properties: { recordId: footprint.recordId, source: footprint.source },
        geometry: {
          type: "Polygon" as const,
          coordinates: [part.ring.map((position) => [position[0], position[1]])],
        },
      })),
    ),
  };
  const bounds = new Map<string, CatalogGlobeBounds>();
  for (const footprint of normalized.footprints) {
    let west = Math.min(...footprint.parts.map((part) => part.bounds[0]));
    const south = Math.min(...footprint.parts.map((part) => part.bounds[1]));
    let east = Math.max(...footprint.parts.map((part) => part.bounds[2]));
    const north = Math.max(...footprint.parts.map((part) => part.bounds[3]));
    if (east - west > 180) {
      const positive = footprint.parts.filter((part) => part.bounds[0] >= 0);
      const negative = footprint.parts.filter((part) => part.bounds[2] <= 0);
      if (positive.length && negative.length) {
        west = Math.min(...positive.map((part) => part.bounds[0]));
        east = Math.max(...negative.map((part) => part.bounds[2])) + 360;
      }
    }
    bounds.set(footprint.recordId, [west, south, east, north]);
  }
  return { collection, bounds, unusableCount: normalized.unusableCount };
}

function failureText(error: unknown) {
  return error instanceof Error ? issue(error) : message("The request failed.");
}

function mapImageCoordinates(coordinates: NonNullable<ReturnType<typeof validateClockwiseImageCorners>>) {
  const unwrapped = coordinates.map((coordinate) => [coordinate[0], coordinate[1]] as [number, number]);
  for (let index = 1; index < unwrapped.length; index += 1) {
    while (unwrapped[index][0] - unwrapped[index - 1][0] > 180) unwrapped[index][0] -= 360;
    while (unwrapped[index][0] - unwrapped[index - 1][0] < -180) unwrapped[index][0] += 360;
  }
  return unwrapped as LoadedOverlay["coordinates"];
}

export function CatalogGlobeWorkspace({ active, collection, criteria, onOpenDetails }: Props) {
  const { t, intlLocale, text: localText } = useLocale();
  const [records, setRecords] = useState<CollectionRecord[]>([]);
  const [total, setTotal] = useState<number | null>(null);
  const [loadState, setLoadState] = useState<LoadState>("idle");
  const [loadError, setLoadError] = useState<string | LocalMessage | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [listPage, setListPage] = useState(0);
  const [focusToken, setFocusToken] = useState(0);
  const [rendererStatus, setRendererStatus] = useState<CatalogGlobeRendererStatus>("initializing");
  const [rendererError, setRendererError] = useState<string | LocalMessage | null>(null);
  const [overlays, setOverlays] = useState<LoadedOverlay[]>([]);
  const [previewLoadingId, setPreviewLoadingId] = useState<string | null>(null);
  const [previewError, setPreviewError] = useState<string | null | LocalMessage>(null);
  const [reloadToken, setReloadToken] = useState(0);
  const criteriaKey = JSON.stringify(criteria);
  const previousCollection = useRef(collection);

  const spatial = useMemo(() => footprintGeoJson(records), [records]);
  const recordById = useMemo(() => new Map(records.map((record) => [record.id, record])), [records]);
  const selected = selectedId ? recordById.get(selectedId) ?? null : null;
  const selectedBounds = selectedId ? spatial.bounds.get(selectedId) ?? null : null;
  const pageCount = Math.max(1, Math.ceil(records.length / SIDEBAR_PAGE_SIZE));
  const visibleRecords = records.slice(
    listPage * SIDEBAR_PAGE_SIZE,
    (listPage + 1) * SIDEBAR_PAGE_SIZE,
  );
  const visibleIds = useMemo(() => new Set(records.map((record) => record.id)), [records]);
  const visibleOverlays = overlays.map((overlay) => ({
    ...overlay,
    visible: overlay.visible !== false && visibleIds.has(overlay.id),
  }));

  useEffect(() => {
    if (previousCollection.current !== collection) {
      previousCollection.current = collection;
      setOverlays([]);
      setSelectedId(null);
      setPreviewError(null);
    }
  }, [collection]);

  useEffect(() => {
    if (!active || !collection) return;
    const controller = new AbortController();
    let live = true;
    const fetchAll = async () => {
      setRecords([]);
      setTotal(null);
      setListPage(0);
      setLoadState("loading");
      setLoadError(null);
      let cursor: string | null = null;
      let loaded: CollectionRecord[] = [];
      const seenCursors = new Set<string>();
      try {
        do {
          const response = await api.queryCollection(
            { ...criteria, limit: SERVICE_PAGE_SIZE, cursor, total_mode: "sync" },
            controller.signal,
          );
          if (!live) return;
          loaded = [...loaded, ...response.records.map(footprintOnlyRecord)];
          setRecords(loaded);
          setTotal(response.total);
          cursor = response.next_cursor;
          if (cursor && seenCursors.has(cursor)) throw new LocalError(message("The catalog returned a repeated page cursor."));
          if (cursor) seenCursors.add(cursor);
        } while (cursor);
        setLoadState("complete");
      } catch (error) {
        if (!live || controller.signal.aborted) return;
        setLoadError(failureText(error));
        setLoadState(loaded.length ? "partial" : "error");
      }
    };
    void fetchAll();
    return () => {
      live = false;
      controller.abort();
    };
  }, [active, collection, criteriaKey, reloadToken]);

  useEffect(() => {
    if (listPage >= pageCount) setListPage(pageCount - 1);
  }, [listPage, pageCount]);

  function selectRecord(id: string) {
    setSelectedId(id);
    const index = records.findIndex((record) => record.id === id);
    if (index >= 0) setListPage(Math.floor(index / SIDEBAR_PAGE_SIZE));
  }

  async function loadPreview(record: CollectionRecord, requestedAsset?: string | null) {
    if (overlays.every((overlay) => overlay.id !== record.id) && overlays.length >= MAX_OVERLAYS) {
      setPreviewError(message("Remove an image before loading another; at most {p1} can be shown.", { p1: MAX_OVERLAYS }));
      return;
    }
    const controller = new AbortController();
    setPreviewLoadingId(record.id);
    setPreviewError(null);
    try {
      const capability = await api.getMediaCapability(controller.signal);
      if (capability === "unavailable") throw new LocalError(message("Media previews are not available from this service."));
      const source = await api.inspectCollectionMedia(record.id, requestedAsset, controller.signal);
      const assetId = requestedAsset ?? source.default_inspection_asset_id ?? source.preview_asset_id ?? source.assets[0]?.id ?? null;
      const corners = await api.inspectCollectionCornerPixels(
        record.id,
        source.width,
        source.height,
        assetId,
        controller.signal,
      );
      const coordinates = validateClockwiseImageCorners([
        corners.topLeft.lonlat,
        corners.topRight.lonlat,
        corners.bottomRight.lonlat,
        corners.bottomLeft.lonlat,
      ]);
      if (!coordinates) {
        throw new LocalError(message("This image does not expose four valid geographic corner coordinates, so it cannot be placed accurately."));
      }
      const overlay: LoadedOverlay = {
        id: record.id,
        assetId,
        availableAssets: source.assets.map((asset) => ({ id: asset.id, label: asset.label })),
        url: api.collectionPreviewUrl(record.id, assetId, 1024, 1024),
        coordinates: mapImageCoordinates(coordinates),
        opacity: overlays.find((item) => item.id === record.id)?.opacity ?? 0.75,
        visible: true,
      };
      setOverlays((current) => [...current.filter((item) => item.id !== record.id), overlay]);
    } catch (error) {
      setPreviewError(failureText(error));
    } finally {
      setPreviewLoadingId(null);
    }
  }

  const selectedOverlay = selectedId ? overlays.find((overlay) => overlay.id === selectedId) : undefined;
  const focusRequest = selectedBounds ? { bounds: selectedBounds, token: focusToken } : null;

  if (!active) return <section className="hidden" aria-label={t("Catalog globe explorer")} />;

  return (
    <section aria-label={t("Catalog globe explorer")}>
      <div className="mb-2 flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
        <Badge>{t("{p1} loaded", { p1: records.length.toLocaleString(intlLocale) })}</Badge>
        {total !== null && <span>{t("of {p1}", { p1: total.toLocaleString(intlLocale) })}</span>}
        <span>{t("{p1} mapped", { p1: spatial.bounds.size.toLocaleString(intlLocale) })}</span>
        <span>{t("{p1} footprint boxes", { p1: spatial.collection.features.length.toLocaleString(intlLocale) })}</span>
        {spatial.unusableCount > 0 && <span>{t("{p1} unmapped", { p1: spatial.unusableCount.toLocaleString(intlLocale) })}</span>}
        {loadState === "loading" && <Loader2 className="h-3.5 w-3.5 animate-spin" aria-label={t("Loading entire catalog")} />}
        {loadState === "complete" && <span className="text-emerald-500">{t("Entire matching catalog loaded")}</span>}
      </div>

      {(loadState === "partial" || loadState === "error") && (
        <div role="alert" className="mb-2 flex items-center justify-between gap-3 rounded-md border border-amber-500/50 bg-amber-500/10 p-2 text-sm">
          <span>{t("Loading stopped after {p1} records:", { p1: records.length.toLocaleString(intlLocale) }) + " "}{localText(loadError)}</span>
          <Button size="sm" variant="outline" onClick={() => setReloadToken((token) => token + 1)}>
            <RotateCcw className="h-4 w-4" />{" " + t("Retry search")}
          </Button>
        </div>
      )}

      <div className="grid min-h-[38rem] overflow-hidden rounded-md border border-border xl:grid-cols-[minmax(0,1fr)_22rem]">
        <div className="relative min-h-[28rem] bg-slate-950">
          <CatalogGlobeCanvas
            footprints={spatial.collection}
            selectedId={selectedId}
            overlays={visibleOverlays}
            focusRequest={focusRequest}
            onSelect={selectRecord}
            onRendererStatusChange={(status, error) => {
              setRendererStatus(status);
              setRendererError(error ? issue(error) : null);
            }}
            onOverlayError={(_id, error) => setPreviewError(issue(error))}
          />
          {rendererStatus === "error" && (
            <div role="alert" className="absolute inset-x-4 top-4 rounded-md border border-amber-500/60 bg-slate-950/95 p-3 text-sm text-slate-100">
              {t("Globe rendering is unavailable")}{rendererError ? `: ${localText(rendererError)}` : "."}{" " + t("The footprint list and details remain usable.")}
            </div>
          )}
        </div>

        <aside className="flex min-h-0 flex-col border-l border-border bg-background" aria-label={t("Footprint details")}>
          <div className="border-b border-border p-3">
            <h2 className="font-medium">{t("Footprints")}</h2>
            <p className="text-xs text-muted-foreground">{t("Bounding boxes load by default. Image data loads only when requested.")}</p>
          </div>

          {selected ? (
            <div className="space-y-3 border-b border-border p-3">
              <div>
                <p className="break-all text-sm font-medium">{selected.caption || selected.filename}</p>
                <p className="break-all text-xs text-muted-foreground">{selected.id}</p>
              </div>
              <div className="flex flex-wrap gap-2">
                <Button size="sm" variant="outline" disabled={!selectedBounds} onClick={() => setFocusToken((token) => token + 1)}>
                  <Focus className="h-4 w-4" />{" " + t("Focus")}
                </Button>
                <Button size="sm" variant="outline" onClick={() => onOpenDetails(selected)}>
                  <PanelRightOpen className="h-4 w-4" />{" " + t("Details")}
                </Button>
                {!selectedOverlay && (
                  <Button size="sm" onClick={() => void loadPreview(selected)} disabled={previewLoadingId === selected.id}>
                    {previewLoadingId === selected.id ? <Loader2 className="h-4 w-4 animate-spin" /> : <ImagePlus className="h-4 w-4" />}
                    {t("Load data")}
                  </Button>
                )}
              </div>

              {selectedOverlay && (
                <div className="space-y-2 rounded-md bg-muted/50 p-2">
                  {selectedOverlay.availableAssets.length > 1 && (
                    <Select value={selectedOverlay.assetId ?? ""} onChange={(event) => void loadPreview(selected, event.target.value)}>
                      {selectedOverlay.availableAssets.map((asset) => <option key={asset.id} value={asset.id}>{asset.label}</option>)}
                    </Select>
                  )}
                  <label className="block text-xs">
                    {t("Opacity") + " "}{Math.round((selectedOverlay.opacity ?? 0.75) * 100)}%
                    <input
                      className="mt-1 w-full"
                      type="range"
                      min="0"
                      max="1"
                      step="0.05"
                      value={selectedOverlay.opacity ?? 0.75}
                      onChange={(event) => setOverlays((current) => current.map((item) => item.id === selected.id ? { ...item, opacity: Number(event.target.value) } : item))}
                    />
                  </label>
                  <div className="flex gap-2">
                    <Button size="sm" variant="outline" onClick={() => setOverlays((current) => current.map((item) => item.id === selected.id ? { ...item, visible: item.visible === false } : item))}>
                      {selectedOverlay.visible === false ? <Eye className="h-4 w-4" /> : <EyeOff className="h-4 w-4" />}
                      {selectedOverlay.visible === false ? t("Show") : t("Hide")}
                    </Button>
                    <Button size="sm" variant="outline" onClick={() => setOverlays((current) => current.filter((item) => item.id !== selected.id))}>
                      <Trash2 className="h-4 w-4" />{" " + t("Remove")}
                    </Button>
                  </div>
                </div>
              )}
              {previewError && <p role="alert" className="text-xs text-amber-500">{localText(previewError)}</p>}
            </div>
          ) : (
            <p className="border-b border-border p-3 text-sm text-muted-foreground">{t("Select a footprint on the globe or in the list.")}</p>
          )}

          <div className="min-h-0 flex-1 overflow-y-auto">
            {visibleRecords.map((record) => {
              const mapped = spatial.bounds.has(record.id);
              return (
                <button
                  type="button"
                  key={record.id}
                  onClick={() => selectRecord(record.id)}
                  className={`block w-full border-b border-border px-3 py-2 text-left hover:bg-muted/60 ${selectedId === record.id ? "bg-secondary" : ""}`}
                >
                  <span className="block truncate text-sm">{record.caption || record.filename}</span>
                  <span className="block truncate text-xs text-muted-foreground">{mapped ? t("Mapped footprint") : t("No usable footprint")} · {record.id}</span>
                </button>
              );
            })}
          </div>
          <div className="flex items-center justify-between border-t border-border p-2 text-xs">
            <Button size="sm" variant="ghost" disabled={listPage === 0} onClick={() => setListPage((page) => page - 1)}>{t("Previous")}</Button>
            <span>{t("Page") + " "}{listPage + 1}{" " + t("of") + " "}{pageCount}</span>
            <Button size="sm" variant="ghost" disabled={listPage >= pageCount - 1} onClick={() => setListPage((page) => page + 1)}>{t("Next")}</Button>
          </div>
        </aside>
      </div>
    </section>
  );
}

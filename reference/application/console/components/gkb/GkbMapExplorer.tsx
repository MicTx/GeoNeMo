// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";
import { useLocale } from "@/components/locale-provider";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  useQuery,
  useQueryClient,
  keepPreviousData,
} from "@tanstack/react-query";
import { api, catalogVisualization } from "@/lib/api";
import type { GkbCatalogQuery, GkbCatalogResponse } from "@/lib/types";
import { useGkbSession } from "@/components/query-provider";
import type {
  CatalogGlobeBounds,
  CatalogGlobeCamera,
} from "@/components/catalog/CatalogGlobeCanvas";
import { GkbMapView } from "./GkbMapView";
import { GkbPageControls } from "./GkbPageControls";
import { loadViewerPage, pageSize, type PageSize } from "./paging";
import { normalizeViewport, setViewUrl } from "./navigation";

const empty: GkbCatalogResponse = {
  rows: [],
  next_cursor: null,
  previous_cursor: null,
  access_path: "postgres_projection",
  capabilities: {
    complete: true,
    pagination: true,
    supported_filters: [],
    supported_sorts: [],
    relations: false,
    reviews: false,
    diagnostics: false,
  },
  warnings: [],
};
function initialWindow(): CatalogGlobeBounds | null {
  const raw = new URLSearchParams(window.location.search).get("map_window");
  if (!raw) return null;
  const values = raw.split(",").map(Number);
  return values.length === 4 && values.every(Number.isFinite)
    ? (values as CatalogGlobeBounds)
    : null;
}
function initialCamera(): CatalogGlobeCamera | null {
  const raw = new URLSearchParams(window.location.search).get("map_camera");
  if (!raw) return null;
  const values = raw.split(",").map(Number);
  if (values.length !== 5 || !values.every(Number.isFinite)) return null;
  const [longitude, latitude, zoom, bearing, pitch] = values;
  if (
    latitude < -90 ||
    latitude > 90 ||
    zoom < -10 ||
    zoom > 24 ||
    pitch < 0 ||
    pitch > 85
  )
    return null;
  return { center: [longitude, latitude], zoom, bearing, pitch };
}
export function GkbMapExplorer({
  request,
  active,
  onPageSize,
}: {
  request: GkbCatalogQuery;
  active: boolean;
  onPageSize(size: PageSize): void;
}) {
  const { t } = useLocale();
  const session = useGkbSession();
  const client = useQueryClient();
  useEffect(() => {
    if (!active)
      void client.cancelQueries({ queryKey: ["gkb", session, "map-page-v1"] });
  }, [active, client, session]);
  const [initial] = useState(initialWindow);
  const [camera] = useState(initialCamera);
  const [windowBounds, setWindowBounds] = useState<CatalogGlobeBounds | null>(
    initial,
  );
  const [boxes, setBoxes] = useState<CatalogGlobeBounds[]>(
    initial ? normalizeViewport(initial) : [],
  );
  const [cursor, setCursor] = useState(() =>
    new URLSearchParams(window.location.search).get("map_cursor"),
  );
  const base = JSON.stringify({ ...request, cursor: null });
  const [scope, setScope] = useState(base);
  useEffect(() => {
    if (scope !== base) {
      setScope(base);
      setCursor(null);
      setViewUrl({ map_cursor: null });
    }
  }, [base, scope]);
  const onViewport = useCallback(
    (bounds: CatalogGlobeBounds, nextCamera?: CatalogGlobeCamera) => {
      if (nextCamera)
        setViewUrl({
          map_camera: [
            ...nextCamera.center,
            nextCamera.zoom,
            nextCamera.bearing,
            nextCamera.pitch,
          ].join(","),
        });
      setWindowBounds((prior) =>
        JSON.stringify(prior) === JSON.stringify(bounds) ? prior : bounds,
      );
    },
    [],
  );
  useEffect(() => {
    if (!active || !windowBounds) return;
    const timer = setTimeout(() => {
      const next = normalizeViewport(windowBounds);
      if (JSON.stringify(next) !== JSON.stringify(boxes)) {
        setBoxes(next);
        setCursor(null);
        setViewUrl({ map_window: windowBounds.join(","), map_cursor: null });
      }
    }, 300);
    return () => clearTimeout(timer);
  }, [active, windowBounds, boxes]);
  const query = useMemo(
    () => ({
      ...request,
      cursor: scope === base ? cursor : null,
      viewport_boxes: boxes,
    }),
    [request, cursor, boxes, scope, base],
  );
  const browse = useQuery({
    queryKey: ["gkb", session, "map-page-v1", query],
    queryFn: ({ signal }) => loadViewerPage(query, signal, api.searchGkbMap),
    enabled:
      active && session !== "pending" && boxes.length > 0 && scope === base,
    staleTime: 30000,
    gcTime: 300000,
    placeholderData: keepPreviousData,
  });
  const lastPage = useRef<{
    session: typeof session;
    data: GkbCatalogResponse;
  } | null>(null);
  useEffect(() => {
    if (browse.data && !browse.isPlaceholderData)
      lastPage.current = { session, data: browse.data };
  }, [browse.data, browse.isPlaceholderData, session]);
  const result =
    browse.data ??
    (browse.isError && lastPage.current?.session === session
      ? lastPage.current.data
      : null);
  const controls = (
    <GkbPageControls
      result={result}
      loading={browse.isFetching || !boxes.length}
      size={pageSize(request.limit)}
      onSize={onPageSize}
      onCursor={(value) => {
        setCursor(value);
        setViewUrl({ map_cursor: value });
      }}
      onRefresh={() => {
        setCursor(null);
        setViewUrl({ map_cursor: null });
        if (!cursor) void browse.refetch();
      }}
    />
  );
  return (
    <div className="space-y-4">
      {controls}
      {browse.error && (
        <div role="alert" className="rounded-lg border border-destructive p-3">
          {browse.error.message}{" "}
          {result
            ? t("The last loaded area remains visible.")
            : t("No area has loaded.")}{" " + t("Use Refresh results to retry.")}
        </div>
      )}
      {browse.isPlaceholderData && (
        <p role="status">{t("Updating area; the previous results remain visible.")}</p>
      )}
      {result?.next_cursor && (
        <p
          role="status"
          className="rounded-lg border border-amber-400 bg-amber-500/10 p-3"
        >
          {t("Showing {p1} records in this area; more are available. Narrow the area or use Next.", { p1: result.rows.length })}
        </p>
      )}
      {result?.warnings.map((warning) => (
        <p role="status" key={warning}>
          {warning}
        </p>
      ))}
      <GkbMapView
        data={catalogVisualization(result ?? empty)}
        active={active}
        onViewportChange={onViewport}
        initialCamera={camera}
      />
      {controls}
    </div>
  );
}

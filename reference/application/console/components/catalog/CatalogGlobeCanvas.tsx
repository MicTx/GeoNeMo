// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import { useLocale } from "@/components/locale-provider";
import { issue, LocalError, message, type LocalMessage } from "@/lib/i18n/messages";

import {
  forwardRef,
  useEffect,
  useImperativeHandle,
  useRef,
  useState,
} from "react";
import type { Ref } from "react";
import * as maplibregl from "maplibre-gl";
import "maplibre-gl/dist/maplibre-gl.css";
import type {
  ErrorEvent as MapLibreErrorEvent,
  GeoJSONSource,
  Map as MapLibreMap,
  MapLayerMouseEvent,
  StyleSpecification,
} from "maplibre-gl";

export type CatalogGlobePosition = [longitude: number, latitude: number];
export type CatalogGlobeBounds = [
  west: number,
  south: number,
  east: number,
  north: number,
];

export type CatalogGlobeFootprints = {
  type: "FeatureCollection";
  features: Array<{
    type: "Feature";
    geometry:
      | { type: "Polygon"; coordinates: CatalogGlobePosition[][] }
      | { type: "MultiPolygon"; coordinates: CatalogGlobePosition[][][] };
    properties: {
      recordId: string;
      [key: string]: unknown;
    };
  }>;
};

/** Coordinates follow MapLibre's top-left, top-right, bottom-right, bottom-left order. */
export type CatalogGlobeImageOverlay = {
  id: string;
  url: string;
  coordinates: [
    CatalogGlobePosition,
    CatalogGlobePosition,
    CatalogGlobePosition,
    CatalogGlobePosition,
  ];
  opacity?: number;
  visible?: boolean;
};

export type CatalogGlobeCamera = {center: [number, number]; zoom: number; bearing: number; pitch: number};

export type CatalogGlobeRendererStatus = "initializing" | "ready" | "error";

export type CatalogGlobeFocusRequest = {
  bounds: CatalogGlobeBounds;
  /** Change the token to repeat a focus operation for unchanged bounds. */
  token: string | number;
};

export type CatalogGlobeCanvasHandle = {
  fitFootprints(): void;
  focusBounds(bounds: CatalogGlobeBounds): void;
  worldOverview(): void;
  zoomIn(): void;
  zoomOut(): void;
};

type Props = {
  active?: boolean;
  /** Pass controls through lazy loaders that reserve the component ref. */
  controlsRef?: Ref<CatalogGlobeCanvasHandle>;
  footprints: CatalogGlobeFootprints;
  selectedId: string | null;
  overlays?: CatalogGlobeImageOverlay[];
  basemapUrl?: string;
  focusRequest?: CatalogGlobeFocusRequest | null;
  reducedMotion?: boolean;
  className?: string;
  startAtWorld?: boolean;
  featureColors?: boolean;
  ariaLabel?: string;
  fallbackDetails?: string;
  onSelect(recordId: string): void;
  onRendererStatusChange?(status: CatalogGlobeRendererStatus, error?: Error): void;
  onOverlayError?(overlayId: string, error: Error): void;
  onViewportChange?(bounds: CatalogGlobeBounds, camera: CatalogGlobeCamera): void;
  initialCamera?: CatalogGlobeCamera | null;
};

const BASEMAP_SOURCE_ID = "catalog-basemap";
const FOOTPRINT_SOURCE_ID = "catalog-footprints";
const FOOTPRINT_LAYER_ID = "catalog-footprint-outlines";
const SELECTED_LAYER_ID = "catalog-selected-footprint";
const HIT_LAYER_ID = "catalog-footprint-hit-targets";
const DEFAULT_BASEMAP_URL = "/maps/ne_110m_land.geojson";
const DEFAULT_WORKER_URL = "/vendor/maplibre/maplibre-gl-worker.mjs";
const EMPTY_SELECTION = "__catalog_no_selected_record__";
const MAX_OVERLAYS = 8;

function styleForBasemap(
  basemapUrl: string,
  initialFootprints: CatalogGlobeFootprints,
  featureColors: boolean,
): StyleSpecification {
  return {
    version: 8,
    sources: {
      [BASEMAP_SOURCE_ID]: { type: "geojson", data: basemapUrl },
      // Seed the initial style instead of waiting for a post-load setData call.
      // Prop changes still update this single source through applyFootprints.
      [FOOTPRINT_SOURCE_ID]: { type: "geojson", data: initialFootprints },
    },
    layers: [
      {
        id: "catalog-space",
        type: "background",
        paint: { "background-color": "#07111f" },
      },
      {
        id: "catalog-land",
        type: "fill",
        source: BASEMAP_SOURCE_ID,
        paint: { "fill-color": "#24485f", "fill-opacity": 0.98 },
      },
      {
        id: "catalog-coastline",
        type: "line",
        source: BASEMAP_SOURCE_ID,
        paint: { "line-color": "#91b6ca", "line-opacity": 0.82, "line-width": 1 },
      },
      {
        id: FOOTPRINT_LAYER_ID,
        type: "line",
        source: FOOTPRINT_SOURCE_ID,
        paint: {
          "line-color": featureColors ? ["get", "color"] : "#38bdf8",
          "line-opacity": 0.94,
          "line-width": ["interpolate", ["linear"], ["zoom"], 2, 1.5, 7, 2.5],
        },
      },
      {
        id: SELECTED_LAYER_ID,
        type: "line",
        source: FOOTPRINT_SOURCE_ID,
        filter: ["==", ["get", "recordId"], EMPTY_SELECTION],
        paint: {
          "line-color": "#fbbf24",
          "line-opacity": 1,
          "line-width": ["interpolate", ["linear"], ["zoom"], 1.6, 2.2, 7, 4],
        },
      },
      {
        id: HIT_LAYER_ID,
        type: "fill",
        source: FOOTPRINT_SOURCE_ID,
        paint: { "fill-color": "#ffffff", "fill-opacity": 0 },
      },
    ],
  };
}

function overlaySourceId(id: string): string {
  return `catalog-image-source-${encodeURIComponent(id)}`;
}

function overlayLayerId(id: string): string {
  return `catalog-image-layer-${encodeURIComponent(id)}`;
}

function asError(caught: unknown, fallback: LocalMessage): Error {
  return caught instanceof Error ? caught : new LocalError(fallback);
}

function browserSupportsWebGl(): boolean {
  try {
    const canvas = document.createElement("canvas");
    return Boolean(canvas.getContext("webgl2") || canvas.getContext("webgl"));
  } catch {
    return false;
  }
}

function focusMap(map: MapLibreMap, bounds: CatalogGlobeBounds, reducedMotion: boolean) {
  map.fitBounds(
    [
      [bounds[0], bounds[1]],
      [bounds[2], bounds[3]],
    ],
    { padding: 64, duration: reducedMotion ? 0 : 500, maxZoom: 8 },
  );
}

function footprintBounds(footprints: CatalogGlobeFootprints): CatalogGlobeBounds | null {
  let west = Infinity;
  let south = Infinity;
  let east = -Infinity;
  let north = -Infinity;
  const visit = (value: unknown) => {
    if (!Array.isArray(value)) return;
    if (
      value.length >= 2 &&
      typeof value[0] === "number" &&
      Number.isFinite(value[0]) &&
      typeof value[1] === "number" &&
      Number.isFinite(value[1])
    ) {
      west = Math.min(west, value[0]);
      south = Math.min(south, value[1]);
      east = Math.max(east, value[0]);
      north = Math.max(north, value[1]);
      return;
    }
    value.forEach(visit);
  };
  footprints.features.forEach((feature) => visit(feature.geometry.coordinates));
  return Number.isFinite(west) ? [west, south, east, north] : null;
}

export const CatalogGlobeCanvas = forwardRef<CatalogGlobeCanvasHandle, Props>(
  function CatalogGlobeCanvas(
    {
      active = true,
      controlsRef,
      footprints,
      selectedId,
      overlays = [],
      basemapUrl = DEFAULT_BASEMAP_URL,
      focusRequest = null,
      reducedMotion = false,
      className = "h-[38rem] min-h-[24rem] w-full",
      startAtWorld = false,
      featureColors = false,
      ariaLabel,
      fallbackDetails,
      onSelect,
      onRendererStatusChange,
      onOverlayError,
      onViewportChange,
      initialCamera,
    },
    forwardedRef,
  ) {
    const { t, text: localText } = useLocale();
    const containerRef = useRef<HTMLDivElement>(null);
    const mapRef = useRef<MapLibreMap | null>(null);
    const readyRef = useRef(false);
    const footprintsRef = useRef(footprints);
    const selectedIdRef = useRef(selectedId);
    const overlaysRef = useRef(overlays);
    const onSelectRef = useRef(onSelect);
    const onStatusRef = useRef(onRendererStatusChange);
    const onOverlayErrorRef = useRef(onOverlayError);
    const onViewportRef = useRef(onViewportChange);
    const activeRef = useRef(active);
    const reducedMotionRef = useRef(reducedMotion);
    const overlayIdsRef = useRef<string[]>([]);
    const didAutoFitRef = useRef(false);
    const [failure, setFailure] = useState<string | LocalMessage | null>(null);

    useEffect(() => {
      const map = mapRef.current;
      if (!map) return;
      map.stop();
      if (active) { map.resize(); map.triggerRepaint(); emitViewport(); }
    }, [active]);

    footprintsRef.current = footprints;
    selectedIdRef.current = selectedId;
    overlaysRef.current = overlays;
    onSelectRef.current = onSelect;
    onStatusRef.current = onRendererStatusChange;
    onOverlayErrorRef.current = onOverlayError;
    onViewportRef.current = onViewportChange;
    activeRef.current = active;
    reducedMotionRef.current = reducedMotion;

    const emitViewport = () => {
      const map = mapRef.current;
      if (!map || !readyRef.current || !activeRef.current || !onViewportRef.current) return;
      const bounds = map.getBounds();
      onViewportRef.current?.([bounds.getWest(), bounds.getSouth(), bounds.getEast(), bounds.getNorth()],
        {center:[map.getCenter().lng,map.getCenter().lat],zoom:map.getZoom(),bearing:map.getBearing(),pitch:map.getPitch()});
    };
    const applyFootprints = () => {
      if (!readyRef.current) return;
      const source = mapRef.current?.getSource(FOOTPRINT_SOURCE_ID) as GeoJSONSource | undefined;
      source?.setData(footprintsRef.current as never);
      if (!startAtWorld && !didAutoFitRef.current && footprintsRef.current.features.length > 0 && mapRef.current) {
        const bounds = footprintBounds(footprintsRef.current);
        if (bounds) {
          didAutoFitRef.current = true;
          focusMap(mapRef.current, bounds, reducedMotionRef.current);
        }
      }
    };

    const applySelection = () => {
      if (!readyRef.current) return;
      mapRef.current?.setFilter(SELECTED_LAYER_ID, [
        "==",
        ["get", "recordId"],
        selectedIdRef.current ?? EMPTY_SELECTION,
      ]);
    };

    const applyOverlays = () => {
      const map = mapRef.current;
      if (!map || !readyRef.current) return;
      overlayIdsRef.current.forEach((id) => {
        const layerId = overlayLayerId(id);
        const sourceId = overlaySourceId(id);
        if (map.getLayer(layerId)) map.removeLayer(layerId);
        if (map.getSource(sourceId)) map.removeSource(sourceId);
      });
      overlayIdsRef.current = [];
      const seen = new Set<string>();
      overlaysRef.current.slice(0, MAX_OVERLAYS).forEach((overlay) => {
        if (seen.has(overlay.id)) return;
        seen.add(overlay.id);
        try {
          const sourceId = overlaySourceId(overlay.id);
          const layerId = overlayLayerId(overlay.id);
          map.addSource(sourceId, {
            type: "image",
            url: overlay.url,
            coordinates: overlay.coordinates,
          });
          map.addLayer(
            {
              id: layerId,
              type: "raster",
              source: sourceId,
              layout: { visibility: overlay.visible === false ? "none" : "visible" },
              paint: { "raster-opacity": Math.max(0, Math.min(1, overlay.opacity ?? 0.75)) },
            },
            FOOTPRINT_LAYER_ID,
          );
          overlayIdsRef.current.push(overlay.id);
        } catch (caught) {
          onOverlayErrorRef.current?.(
            overlay.id,
            asError(caught, message("Unable to add image overlay {p1}.", { p1: overlay.id })),
          );
        }
      });
    };

    const worldOverview = () => {
      const map = mapRef.current;
      const container = containerRef.current;
      if (!map || !container || !readyRef.current) return;
      // Keep the whole sphere in view even in narrow or short map panels.
      const size = Math.max(1, Math.min(container.clientWidth, container.clientHeight));
      const cameraDistance = Math.max(1, container.clientHeight) /
        (2 * Math.tan(map.getVerticalFieldOfView() * Math.PI / 360));
      const screenRadius = size * 0.44;
      // Invert the perspective silhouette radius to leave space around the globe.
      const radius = screenRadius * (screenRadius / cameraDistance +
        Math.sqrt(1 + (screenRadius / cameraDistance) ** 2));
      const zoom = Math.log2(radius * 2 * Math.PI * Math.cos(12 * Math.PI / 180) / 512);
      map.easeTo({
        center: [0, 12], zoom: Math.max(-2, zoom),
        bearing: 0, pitch: 0, duration: reducedMotionRef.current ? 0 : 500,
      });
    };

    useImperativeHandle(controlsRef ?? forwardedRef, () => ({
      fitFootprints() {
        const map = mapRef.current;
        const bounds = footprintBounds(footprintsRef.current);
        if (map && bounds && readyRef.current) focusMap(map, bounds, reducedMotionRef.current);
      },
      focusBounds(bounds) {
        const map = mapRef.current;
        if (map && readyRef.current) focusMap(map, bounds, reducedMotionRef.current);
      },
      worldOverview,
      zoomIn() {
        if (readyRef.current) mapRef.current?.zoomIn({ duration: reducedMotionRef.current ? 0 : 300 });
      },
      zoomOut() {
        if (readyRef.current) mapRef.current?.zoomOut({ duration: reducedMotionRef.current ? 0 : 300 });
      },
    }), []);

    useEffect(applyFootprints, [footprints]);
    useEffect(applySelection, [selectedId]);
    useEffect(applyOverlays, [overlays]);

    useEffect(() => {
      if (!focusRequest || !readyRef.current || !mapRef.current) return;
      focusMap(mapRef.current, focusRequest.bounds, reducedMotionRef.current);
    }, [focusRequest]);

    useEffect(() => {
      const container = containerRef.current;
      if (!container) return;
      let map: MapLibreMap | null = null;
      let resizeObserver: ResizeObserver | null = null;
      let failed = false;

      const finishWithError = (error: Error) => {
        if (failed) return;
        failed = true;
        readyRef.current = false;
        resizeObserver?.disconnect();
        const failedMap = map;
        map = null;
        if (mapRef.current === failedMap) mapRef.current = null;
        failedMap?.remove();
        container.replaceChildren();
        setFailure(issue(error));
        onStatusRef.current?.("error", error);
      };
      const onContextLost = (event: Event) => {
        event.preventDefault();
        finishWithError(new LocalError(message("The globe's WebGL rendering context was lost.")));
      };
      const onMapError = (event: MapLibreErrorEvent) => {
        const sourceId = (event as MapLibreErrorEvent & { sourceId?: string }).sourceId;
        const overlayId = overlayIdsRef.current.find((id) => overlaySourceId(id) === sourceId);
        if (overlayId && map) {
          const layerId = overlayLayerId(overlayId);
          if (map.getLayer(layerId)) map.removeLayer(layerId);
          if (map.getSource(sourceId!)) map.removeSource(sourceId!);
          overlayIdsRef.current = overlayIdsRef.current.filter((id) => id !== overlayId);
          onOverlayErrorRef.current?.(
            overlayId,
            asError(event.error, message("Unable to load image overlay {p1}.", { p1: overlayId })),
          );
          return;
        }
        finishWithError(asError(event.error, message("The globe renderer failed.")));
      };
      const onFootprintClick = (event: MapLayerMouseEvent) => {
        const recordId = event.features?.[0]?.properties?.recordId;
        if (typeof recordId === "string") onSelectRef.current(recordId);
      };

      setFailure(null);
      didAutoFitRef.current = false;
      onStatusRef.current?.("initializing");
      if (!browserSupportsWebGl()) {
        finishWithError(new LocalError(message("WebGL is unavailable in this browser.")));
        return;
      }

      try {
        // Turbopack cannot currently resolve MapLibre's import.meta.url worker
        // correctly in this client chunk, so point MapLibre at its same-origin,
        // version-matched module worker explicitly.
        maplibregl.setWorkerUrl(DEFAULT_WORKER_URL);
        const createdMap = new maplibregl.Map({
          container,
          style: styleForBasemap(basemapUrl, footprintsRef.current, featureColors),
          center: [0, 12],
          // MapLibre's globe culling can omit GeoJSON layers around zoom 1–1.6.
          // Keep the Catalog camera above that range; GKB also needs a full
          // world overview and unrestricted navigation.
          zoom: startAtWorld ? 0 : 2.2,
          minZoom: startAtWorld ? -2 : 2,
          maxZoom: 12,
          attributionControl: false,
        });
        map = createdMap;
        mapRef.current = createdMap;
        createdMap.on("error", onMapError);
        createdMap.once("style.load", () => {
          if (!map || failed) return;
          try {
            // MapLibre requires style.load before changing projection. Keeping
            // the initial style in Mercator also lets its GeoJSON sources build
            // their tile indexes before the globe renderer starts consuming them.
            createdMap.setProjection({ type: "vertical-perspective" });
          } catch (caught) {
            finishWithError(asError(caught, message("The globe projection could not be initialized.")));
          }
        });
        createdMap.on("moveend", emitViewport);
        createdMap.on("resize", emitViewport);
        createdMap.on("click", HIT_LAYER_ID, onFootprintClick);
        createdMap.on("mouseenter", HIT_LAYER_ID, () => {
          if (map) map.getCanvas().style.cursor = "pointer";
        });
        createdMap.on("mouseleave", HIT_LAYER_ID, () => {
          if (map) map.getCanvas().style.cursor = "";
        });
        createdMap.once("load", () => {
          if (!map || failed) return;
          readyRef.current = true;
          if (initialCamera) map.jumpTo(initialCamera);
          else if (startAtWorld) worldOverview();
          applyFootprints();
          applySelection();
          applyOverlays();
          map.getCanvas().addEventListener("webglcontextlost", onContextLost);
          onStatusRef.current?.("ready");
          if (!startAtWorld && !initialCamera) emitViewport();
        });
        resizeObserver = new ResizeObserver(() => map?.resize());
        resizeObserver.observe(container);
      } catch (caught) {
        finishWithError(asError(caught, message("The globe renderer could not be initialized.")));
      }

      return () => {
        resizeObserver?.disconnect();
        readyRef.current = false;
        const oldMap = map;
        map = null;
        oldMap?.getCanvas().removeEventListener("webglcontextlost", onContextLost);
        if (!failed) oldMap?.remove();
        if (mapRef.current === oldMap) mapRef.current = null;
        overlayIdsRef.current = [];
      };
    }, [basemapUrl, startAtWorld, featureColors]);

    return (
      <div className="relative h-full w-full">
        <div
          ref={containerRef}
          className={className}
          data-testid="catalog-globe-canvas"
          role="application"
          aria-label={ariaLabel ?? t("Interactive catalog footprint globe")}
        />
        {failure && (
          <div
            className="absolute inset-0 flex items-center justify-center bg-muted p-6 text-center text-sm text-muted-foreground"
            role="alert"
          >
            {t("The interactive globe is unavailable.")} {localText(failure)} {fallbackDetails ?? t("Footprint details remain available in the catalog list.")}
          </div>
        )}
      </div>
    );
  },
);

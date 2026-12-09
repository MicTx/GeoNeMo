// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import { useLocale } from "@/components/locale-provider";
import { useMemo, useState } from "react";
import {
  ExternalLink,
  Layers,
  Minus,
  Plus,
  RotateCcw,
} from "lucide-react";
import {
  createGeoMapViewport,
  GEO_MAP_TILE_SIZE,
  paddedGeoBounds,
  type GeoPosition,
} from "@/lib/geo-map";

type Position = GeoPosition;
type GeoJsonGeometry = {
  type:
    | "Point"
    | "MultiPoint"
    | "LineString"
    | "MultiLineString"
    | "Polygon"
    | "MultiPolygon";
  coordinates: unknown;
  crs?: unknown;
};

const WIDTH = 900;
const HEIGHT = 500;

function positions(value: unknown): Position[] {
  if (
    Array.isArray(value) &&
    value.length >= 2 &&
    typeof value[0] === "number" &&
    typeof value[1] === "number" &&
    Number.isFinite(value[0]) &&
    Number.isFinite(value[1])
  ) {
    return [[value[0], value[1]]];
  }
  return Array.isArray(value) ? value.flatMap(positions) : [];
}

function geometryParts(geometry: GeoJsonGeometry): {
  points: Position[];
  lines: Position[][];
  polygons: Position[][][];
} {
  const coordinates = geometry.coordinates;
  switch (geometry.type) {
    case "Point":
      return { points: positions(coordinates), lines: [], polygons: [] };
    case "MultiPoint":
      return { points: positions(coordinates), lines: [], polygons: [] };
    case "LineString":
      return { points: [], lines: [positions(coordinates)], polygons: [] };
    case "MultiLineString":
      return {
        points: [],
        lines: Array.isArray(coordinates) ? coordinates.map(positions) : [],
        polygons: [],
      };
    case "Polygon":
      return {
        points: [],
        lines: [],
        polygons: [Array.isArray(coordinates) ? coordinates.map(positions) : []],
      };
    case "MultiPolygon":
      return {
        points: [],
        lines: [],
        polygons: Array.isArray(coordinates)
          ? coordinates.map((polygon) =>
              Array.isArray(polygon) ? polygon.map(positions) : [],
            )
          : [],
      };
  }
}

function isGeometry(value: unknown): value is GeoJsonGeometry {
  if (!value || typeof value !== "object") return false;
  const geometry = value as Partial<GeoJsonGeometry>;
  return (
    [
      "Point",
      "MultiPoint",
      "LineString",
      "MultiLineString",
      "Polygon",
      "MultiPolygon",
    ].includes(geometry.type ?? "") && Array.isArray(geometry.coordinates)
  );
}

function crsName(crs: unknown) {
  if (typeof crs === "string") return crs;
  if (!crs || typeof crs !== "object" || Array.isArray(crs)) return null;
  const properties = (crs as Record<string, unknown>).properties;
  if (!properties || typeof properties !== "object" || Array.isArray(properties)) {
    return null;
  }
  const name = (properties as Record<string, unknown>).name;
  return typeof name === "string" ? name : null;
}

function isWgs84(geometry: GeoJsonGeometry) {
  if (geometry.crs === undefined || geometry.crs === null) return true;
  const normalized = crsName(geometry.crs)?.trim().toUpperCase();
  return normalized === "EPSG:4326" || normalized === "OGC:CRS84";
}

export function GeoJsonMap({
  geometry,
  label = "Artifact geometry",
}: {
  geometry: unknown;
  label?: string;
}) {
  const { t } = useLocale();
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState<Position>([0, 0]);
  const [showBasemap, setShowBasemap] = useState(true);
  const candidate = isGeometry(geometry) ? geometry : null;
  const unsupportedCrs = candidate !== null && !isWgs84(candidate);
  const model = useMemo(() => {
    if (!candidate || unsupportedCrs) return null;
    const parts = geometryParts(candidate);
    const all = [
      ...parts.points,
      ...parts.lines.flat(),
      ...parts.polygons.flat(2),
    ];
    if (
      !all.length ||
      all.some(
        ([longitude, latitude]) =>
          longitude < -180 ||
          longitude > 180 ||
          latitude < -90 ||
          latitude > 90,
      )
    ) {
      return null;
    }
    const longitudes = all.map(([longitude]) => longitude);
    const latitudes = all.map(([, latitude]) => latitude);
    const bounds = [
      Math.min(...longitudes),
      Math.min(...latitudes),
      Math.max(...longitudes),
      Math.max(...latitudes),
    ] as const;
    const map = createGeoMapViewport(
      paddedGeoBounds(bounds),
      WIDTH,
      HEIGHT,
    );
    return { geometry: candidate, parts, bounds, map };
  }, [candidate, unsupportedCrs]);

  if (unsupportedCrs) {
    return (
      <div role="status" className="space-y-1 text-sm text-muted-foreground">
        <p>
          {t("Geographic preview is unavailable because this artifact declares") + " "}
          <code>{crsName(candidate?.crs) ?? t("an unsupported CRS")}</code>.
        </p>
        <p className="text-xs">
          {t("Inspect or download the canonical metadata for the exact geometry.")}
        </p>
      </div>
    );
  }
  if (!model) {
    return (
      <p role="status" className="text-sm text-muted-foreground">
        {t("No supported artifact geometry is available.")}
      </p>
    );
  }

  const pointString = (line: Position[]) =>
    line
      .map(model.map.project)
      .map(([x, y]) => `${x},${y}`)
      .join(" ");
  const polygonPath = (polygon: Position[][]) =>
    polygon
      .map((ring) => {
        const projected = pointString(ring);
        return projected ? `M ${projected} Z` : "";
      })
      .filter(Boolean)
      .join(" ");
  const openStreetMapHref = `https://www.openstreetmap.org/#map=${
    model.map.zoom
  }/${model.map.center[1].toFixed(5)}/${model.map.center[0].toFixed(5)}`;
  const centeredTransform = [
    `translate(${pan[0]} ${pan[1]})`,
    `translate(${WIDTH / 2} ${HEIGHT / 2})`,
    `scale(${zoom})`,
    `translate(${-WIDTH / 2} ${-HEIGHT / 2})`,
  ].join(" ");
  const gridColumns = Array.from({ length: 5 }, (_, index) => {
    const x = ((index + 1) * WIDTH) / 6;
    return { x, longitude: model.map.unproject([x, HEIGHT / 2])[0] };
  });
  const gridRows = Array.from({ length: 4 }, (_, index) => {
    const y = ((index + 1) * HEIGHT) / 5;
    return { y, latitude: model.map.unproject([WIDTH / 2, y])[1] };
  });

  return (
    <figure className="overflow-hidden rounded-lg border border-border bg-slate-950">
      <div className="flex flex-wrap items-center gap-2 border-b border-slate-700 px-3 py-2 text-xs text-slate-200">
        <span className="font-medium">{label}</span>
        <span className="text-slate-400">{model.geometry.type}</span>
        <button
          type="button"
          className="ml-auto inline-flex items-center gap-1 text-[10px] text-slate-300"
          aria-label={t("Toggle geographic basemap")}
          onClick={() => setShowBasemap((value) => !value)}
        >
          <Layers className="h-3.5 w-3.5" />
          {showBasemap ? t("Hide basemap") : t("Show basemap")}
        </button>
        <button
          type="button"
          aria-label={t("Zoom geometry in")}
          onClick={() => setZoom((value) => Math.min(8, value * 1.4))}
        >
          <Plus className="h-4 w-4" />
        </button>
        <button
          type="button"
          aria-label={t("Zoom geometry out")}
          onClick={() => setZoom((value) => Math.max(1, value / 1.4))}
        >
          <Minus className="h-4 w-4" />
        </button>
        <button
          type="button"
          aria-label={t("Reset geometry map")}
          onClick={() => {
            setZoom(1);
            setPan([0, 0]);
          }}
        >
          <RotateCcw className="h-4 w-4" />
        </button>
      </div>
      <svg
        role="img"
        aria-label={`${label}: ${model.geometry.type}`}
        viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
        className="mx-auto aspect-[9/5] w-full max-w-6xl touch-none bg-slate-900"
        onWheel={(event) => {
          event.preventDefault();
          setZoom((value) =>
            Math.max(1, Math.min(8, value * (event.deltaY < 0 ? 1.15 : 0.87))),
          );
        }}
        onPointerMove={(event) => {
          if (event.buttons === 1 && zoom > 1) {
            setPan(([x, y]) => [x + event.movementX, y + event.movementY]);
          }
        }}
      >
        <rect width={WIDTH} height={HEIGHT} fill="#0f172a" />
        <g transform={centeredTransform}>
          <g aria-label={t("Geographic coordinate grid")}>
            {gridColumns.map(({ x, longitude }) => (
              <g key={`longitude-${x}`}>
                <line
                  x1={x}
                  y1={0}
                  x2={x}
                  y2={HEIGHT}
                  stroke="#64748b"
                  strokeWidth={1 / zoom}
                  strokeDasharray={`${4 / zoom} ${4 / zoom}`}
                />
                <text
                  x={x + 4 / zoom}
                  y={18 / zoom}
                  fill="#cbd5e1"
                  fontSize={11 / zoom}
                >
                  {longitude.toFixed(3)}°
                </text>
              </g>
            ))}
            {gridRows.map(({ y, latitude }) => (
              <g key={`latitude-${y}`}>
                <line
                  x1={0}
                  y1={y}
                  x2={WIDTH}
                  y2={y}
                  stroke="#64748b"
                  strokeWidth={1 / zoom}
                  strokeDasharray={`${4 / zoom} ${4 / zoom}`}
                />
                <text
                  x={5 / zoom}
                  y={y - 4 / zoom}
                  fill="#cbd5e1"
                  fontSize={11 / zoom}
                >
                  {latitude.toFixed(3)}°
                </text>
              </g>
            ))}
          </g>
          {showBasemap
            ? model.map.tiles.map((tile) => (
                <image
                  key={tile.key}
                  href={tile.href}
                  x={tile.x}
                  y={tile.y}
                  width={GEO_MAP_TILE_SIZE}
                  height={GEO_MAP_TILE_SIZE}
                  opacity={0.9}
                />
              ))
            : null}
          {model.parts.polygons.map((polygon, index) => (
            <path
              key={`polygon-${index}`}
              data-geometry-kind="polygon"
              d={polygonPath(polygon)}
              fill="#0ea5e9"
              fillOpacity={0.32}
              fillRule="evenodd"
              stroke="#e0f2fe"
              strokeWidth={4 / zoom}
            />
          ))}
          {model.parts.lines.map((line, index) => (
            <polyline
              key={`line-${index}`}
              data-geometry-kind="line"
              points={pointString(line)}
              fill="none"
              stroke="#a7f3d0"
              strokeWidth={5 / zoom}
            />
          ))}
          {model.parts.points.map((point, index) => {
            const [x, y] = model.map.project(point);
            return (
              <circle
                key={`point-${index}`}
                data-geometry-kind="point"
                cx={x}
                cy={y}
                r={9 / zoom}
                fill="#fbbf24"
                stroke="#fef3c7"
                strokeWidth={3 / zoom}
              />
            );
          })}
        </g>
        <g transform={`translate(18 ${HEIGHT - 28})`}>
          <rect
            x={-8}
            y={-24}
            width={model.map.scaleWidth + 66}
            height={34}
            rx={4}
            fill="#0f172a"
            opacity={0.86}
          />
          <line
            x1={0}
            y1={0}
            x2={model.map.scaleWidth}
            y2={0}
            stroke="#f8fafc"
            strokeWidth={4}
          />
          <line
            x1={0}
            y1={-5}
            x2={0}
            y2={5}
            stroke="#f8fafc"
            strokeWidth={2}
          />
          <line
            x1={model.map.scaleWidth}
            y1={-5}
            x2={model.map.scaleWidth}
            y2={5}
            stroke="#f8fafc"
            strokeWidth={2}
          />
          <text x={0} y={-9} fill="#f8fafc" fontSize={14}>
            {model.map.scaleLabel}
          </text>
        </g>
      </svg>
      <figcaption className="space-y-1 border-t border-slate-700 px-3 py-2 text-[11px] text-slate-300">
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
          <span>
            {t("Center: {p1}°, {p2}°", { p1: model.map.center[1].toFixed(5), p2: model.map.center[0].toFixed(5) })}
          </span>
          <span>
            {t("WGS84 bounds:") + " "}
            {model.bounds.map((value) => value.toFixed(5)).join(", ")}
          </span>
          <a
            href={openStreetMapHref}
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-1 text-sky-300 hover:underline"
          >
            {t("Open in OpenStreetMap")}
            <ExternalLink className="h-3 w-3" />
          </a>
        </div>
        <div className="text-[10px] text-slate-400">
          {t("Basemap") + "  "}
          <a
            href="https://www.openstreetmap.org/copyright"
            target="_blank"
            rel="noopener noreferrer"
            className="text-sky-300 hover:underline"
          >
            © OpenStreetMap contributors
          </a>
          {t(". The labelled geographic grid and geometry remain available when external map tiles are hidden or unavailable.")}
        </div>
      </figcaption>
    </figure>
  );
}

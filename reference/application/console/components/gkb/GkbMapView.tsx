// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import { useLocale } from "@/components/locale-provider";
import dynamic from "next/dynamic";
import { useEffect, useMemo, useRef, useState } from "react";
import { ExternalLink, Maximize2, RotateCcw, ZoomIn, ZoomOut } from "lucide-react";
import type { GkbVisualizationArtifact, GkbVisualizationResponse } from "@/lib/types";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Select } from "@/components/ui/select";
import { artifactHref, artifactLabel, stableHash } from "./visualization-utils";
import type {
  CatalogGlobeBounds,
  CatalogGlobeCamera,
  CatalogGlobeCanvasHandle,
  CatalogGlobeFootprints,
  CatalogGlobeRendererStatus,
} from "@/components/catalog/CatalogGlobeCanvas";

const GlobeCanvas = dynamic(
  () => import("@/components/catalog/CatalogGlobeCanvas").then((module) => module.CatalogGlobeCanvas),
  { ssr: false },
);

const colorLabels = { project: "Project", kind: "Kind", producer: "Producer" } as const;
type ColorBy = keyof typeof colorLabels;

function category(artifact: GkbVisualizationArtifact, colorBy: ColorBy) {
  if (colorBy === "project") return artifact.project_id || "Project not recorded";
  if (colorBy === "producer") return artifact.producer || "Producer not recorded";
  return artifact.kind || "Kind not recorded";
}

function color(value: string) {
  return `hsl(${stableHash(value) % 360}, 65%, 48%)`;
}

function boundsLabel(boxes: Array<[number, number, number, number]>) {
  return boxes
    .map(([west, south, east, north]) => `${west.toFixed(3)}, ${south.toFixed(3)} → ${east.toFixed(3)}, ${north.toFixed(3)}`)
    .join(" and ");
}

export function tightLongitudeDomain(
  boxes: Array<[number, number, number, number]>,
): { start: number; span: number } {
  const intervals = boxes
    .map(([west, , east]) => [Math.max(-180, west), Math.min(180, east)] as const)
    .filter(([west, east]) => east >= west)
    .sort((left, right) => left[0] - right[0]);
  if (!intervals.length) return { start: -180, span: 360 };
  const merged: Array<[number, number]> = [];
  intervals.forEach(([west, east]) => {
    const previous = merged.at(-1);
    if (previous && west <= previous[1]) previous[1] = Math.max(previous[1], east);
    else merged.push([west, east]);
  });
  let largestGap = -1;
  let start = merged[0][0];
  merged.forEach((interval, index) => {
    const next = merged[(index + 1) % merged.length];
    const nextStart = next[0] + (index === merged.length - 1 ? 360 : 0);
    const gap = nextStart - interval[1];
    if (gap > largestGap) {
      largestGap = gap;
      start = next[0];
    }
  });
  return { start, span: Math.max(0, 360 - largestGap) };
}

export function globeBounds(
  boxes: Array<[number, number, number, number]>,
): CatalogGlobeBounds | null {
  if (!boxes.length) return null;
  const { start, span } = tightLongitudeDomain(boxes);
  return [
    start,
    Math.min(...boxes.map((box) => box[1])),
    start + span,
    Math.max(...boxes.map((box) => box[3])),
  ];
}

export function GkbMapView({ data, active = true, onViewportChange, initialCamera }: { data: GkbVisualizationResponse; active?: boolean; onViewportChange?: (bounds: CatalogGlobeBounds, camera: CatalogGlobeCamera) => void; initialCamera?: CatalogGlobeCamera | null }) {
  const { t } = useLocale();
  const [colorBy, setColorBy] = useState<ColorBy>("project");
  const [selected, setSelected] = useState<string | null>(null);
  const globeRef = useRef<CatalogGlobeCanvasHandle>(null);
  const [rendererStatus, setRendererStatus] = useState<CatalogGlobeRendererStatus>("initializing");
  const [reducedMotion, setReducedMotion] = useState(false);
  useEffect(() => {
    const preference = window.matchMedia("(prefers-reduced-motion: reduce)");
    const update = () => setReducedMotion(preference.matches);
    update();
    preference.addEventListener("change", update);
    return () => preference.removeEventListener("change", update);
  }, []);
  useEffect(() => {
    if (
      selected &&
      !data.artifacts.some((artifact) => artifact.artifact_id === selected)
    ) {
      setSelected(null);
    }
  }, [data.artifacts, selected]);
  const located = useMemo(
    () =>
      data.artifacts.filter(
        (artifact) => artifact.geometry_bounds && artifact.geometry_bounds.boxes.length > 0,
      ),
    [data.artifacts],
  );
  const categories = useMemo(
    () => [...new Set(located.map((artifact) => category(artifact, colorBy)))].sort(),
    [colorBy, located],
  );
  const boxes = useMemo(
    () => located.flatMap((artifact) => artifact.geometry_bounds!.boxes), [located],
  );
  const footprints = useMemo<CatalogGlobeFootprints>(() => ({
    type: "FeatureCollection",
    features: located.flatMap((artifact) => artifact.geometry_bounds!.boxes.map(
      ([west, south, east, north]) => ({
        type: "Feature" as const,
        properties: { recordId: artifact.artifact_id, color: color(category(artifact, colorBy)) },
        geometry: {
          type: "Polygon" as const,
          coordinates: [[[west, south], [east, south], [east, north], [west, north], [west, south]]],
        },
      }),
    )),
  }), [located, colorBy]);
  const ready = rendererStatus === "ready" && data.capabilities.map;
  const fit = (targetBoxes: Array<[number, number, number, number]>) => {
    const bounds = globeBounds(targetBoxes);
    if (bounds) globeRef.current?.focusBounds(bounds);
  };

  return (
    <section aria-labelledby="map-heading" className="space-y-4">
      <div>
        <h2 id="map-heading" className="text-lg font-semibold">{t("Geographic extent map")}</h2>
        <p className="text-sm text-muted-foreground">
          {t("Only canonical WGS84 geometry bounds are shown. No location or coordinate system is inferred from names or other metadata.")}
        </p>
      </div>
      <div className="flex flex-wrap items-end gap-3 rounded-lg border border-border p-3">
        <label className="space-y-1 text-xs">
          <span>{t("Color by")}</span>
          <Select value={colorBy} onChange={(event) => setColorBy(event.target.value as ColorBy)}>
            <option value="project">{t("Project")}</option>
            <option value="kind">{t("Kind")}</option>
            <option value="producer">{t("Producer")}</option>
          </Select>
        </label>
        <Button variant="outline" size="sm" disabled={!ready || !located.length} onClick={() => { setSelected(null); fit(boxes); }}>
          <Maximize2 className="mr-1 h-4 w-4" />{" " + t("Fit loaded extents")}
        </Button>
        <Button variant="outline" size="sm" disabled={!ready} onClick={() => globeRef.current?.worldOverview()}>
          <RotateCcw className="mr-1 h-4 w-4" />{" " + t("World overview")}
        </Button>
        <Button variant="outline" size="sm" disabled={!ready} onClick={() => globeRef.current?.zoomIn()}>
          <ZoomIn className="mr-1 h-4 w-4" />{" " + t("Zoom in")}
        </Button>
        <Button variant="outline" size="sm" disabled={!ready} onClick={() => globeRef.current?.zoomOut()}>
          <ZoomOut className="mr-1 h-4 w-4" />{" " + t("Zoom out")}
        </Button>
        <Badge>{t("{p1} with usable geometry", { p1: located.length })}</Badge>
        <Badge>{data.artifacts.length - located.length}{" " + t("without usable geometry")}</Badge>
      </div>
      {!data.capabilities.map ? (
        <p className="rounded-lg border border-border p-8 text-center text-sm text-muted-foreground">
          {t("Geometry bounds are unavailable for the current access path.")}
        </p>
      ) : (
        <>
          <div className="grid gap-4 xl:grid-cols-[minmax(0,3fr)_minmax(14rem,1fr)]">
            <div className="overflow-hidden rounded-lg border border-border bg-muted/30">
              <GlobeCanvas active={active}
                controlsRef={globeRef}
                footprints={footprints}
                selectedId={selected}
                onSelect={setSelected}
                onRendererStatusChange={setRendererStatus}
                onViewportChange={onViewportChange}
                initialCamera={initialCamera}
                startAtWorld
                featureColors
                reducedMotion={reducedMotion}
                className="h-[32rem] min-h-[24rem] w-full"
                ariaLabel={t("Interactive GKB artifact globe")}
                fallbackDetails={t("Artifact details and numeric bounds remain available in the list below.")}
              />
            </div>
            <div className="rounded-lg border border-border p-3">
              <h3 className="font-medium">{t("Legend:") + " "}{t(colorLabels[colorBy])}</h3>
              <ul className="mt-2 space-y-2 text-xs">
                {categories.map((value) => (
                  <li key={value} className="flex items-center gap-2">
                    <span className="h-3 w-3 shrink-0 rounded-sm border border-foreground/30" style={{ backgroundColor: color(value) }} aria-hidden="true" />
                    <span>{value}</span>
                  </li>
                ))}
              </ul>
              <p className="mt-4 text-xs text-muted-foreground">
                {t("Rectangles encode canonical bounds; labels and the list do not rely on color.")}
              </p>
            </div>
          </div>
          <p className="text-xs text-muted-foreground">
            {t("Drag to rotate the globe; scroll or use the zoom buttons to zoom. Select an artifact in the list to focus its bounds.")}
          </p>
          {!located.length && <p className="text-sm text-muted-foreground">{t("None of the loaded artifacts has usable canonical WGS84 geometry.")}</p>}
          <div>
            <h3 className="font-medium">{t("Artifacts with canonical WGS84 bounds")}</h3>
            <ul className="mt-2 grid gap-2 md:grid-cols-2" aria-label={t("Selectable mapped artifacts")}>
              {located.map((artifact) => (
                <li key={artifact.artifact_id} className={`rounded-lg border p-3 text-sm ${selected === artifact.artifact_id ? "border-primary" : "border-border"}`}>
                  <button
                    type="button"
                    className="w-full break-all text-left focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                    aria-pressed={selected === artifact.artifact_id}
                    onClick={() => { setSelected(artifact.artifact_id); fit(artifact.geometry_bounds!.boxes); }}
                  >
                    <span className="font-medium">{artifactLabel(artifact)}</span>
                    <span className="mt-1 block break-words text-xs text-muted-foreground">
                      {boundsLabel(artifact.geometry_bounds!.boxes)}
                    </span>
                  </button>
                  <a href={artifactHref(artifact.artifact_id)} target="_blank" rel="noopener noreferrer" className="mt-2 inline-flex items-center gap-1 text-xs text-primary hover:underline">
                    {t("Open artifact") + " "}<ExternalLink className="h-3 w-3" />
                  </a>
                  {artifact.geometry_bounds!.crosses_antimeridian && <Badge className="mt-2">{t("Crosses antimeridian")}</Badge>}
                </li>
              ))}
            </ul>
          </div>
          {located.length < data.artifacts.length && (
            <details className="rounded-lg border border-border p-3">
              <summary className="cursor-pointer text-sm font-medium">
                {data.artifacts.length - located.length}{" " + t("loaded artifacts without usable geometry")}
              </summary>
              <ul className="mt-2 space-y-1 text-xs">
                {data.artifacts.filter((artifact) => !artifact.geometry_bounds?.boxes.length).map((artifact) => (
                  <li key={artifact.artifact_id}>
                    <a href={artifactHref(artifact.artifact_id)} target="_blank" rel="noopener noreferrer" className="text-primary hover:underline">
                      {artifactLabel(artifact)}
                    </a>
                  </li>
                ))}
              </ul>
            </details>
          )}
        </>
      )}
    </section>
  );
}

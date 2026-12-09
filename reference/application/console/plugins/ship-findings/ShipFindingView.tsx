// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import { issue, LocalError, message, type LocalMessage, type MessageKey } from "@/lib/i18n/messages";
import { stateLabel } from "@/lib/i18n/states";
import { useLocale } from "@/components/locale-provider";
import { useEffect, useMemo, useRef, useState } from "react";
import { api } from "@/lib/api";
import type { components } from "@/lib/generated/schema";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import type { GkbArtifactViewProps } from "@/plugins/registry";

import { SHIP_DETECTION_EXTENSION } from "./plugin";
import { ShipImageViewer } from "./ShipImageViewer";

type Job = components["schemas"]["GkbShipVisualization"];
type TileSource = components["schemas"]["GkbShipTileSource"];
export type Candidate = { id: string; classification: string; confidence: number; score_type: string; calibrated: false; geometry: { type: "Point"; coordinates: [number, number] }; objectness?: number | null; vessel_probability?: number | null; fishing_probability?: number | null; estimated_length_m?: number | null };
type Detection = { total: number; detections: Candidate[] };

export function findingExport(detections: Candidate[], format: "csv" | "geojson") {
  if (format === "geojson") return JSON.stringify({ type: "FeatureCollection", features: detections.map(({ geometry, ...properties }) => ({ type: "Feature", geometry, properties })) }, null, 2);
  const quote = (value: unknown) => `"${String(value).replaceAll('"', '""')}"`;
  return "id,classification,longitude,latitude,score,score_type,calibrated,objectness,vessel_probability,fishing_probability,estimated_length_m\n" + detections.map(item => [item.id, item.classification, ...item.geometry.coordinates, item.confidence, item.score_type, false, item.objectness ?? "", item.vessel_probability ?? "", item.fishing_probability ?? "", item.estimated_length_m ?? ""].map(quote).join(",")).join("\n") + "\n";
}

function save(id: string, candidates: Candidate[], format: "csv" | "geojson") {
  const url = URL.createObjectURL(new Blob([findingExport(candidates, format)], { type: format === "csv" ? "text/csv" : "application/geo+json" }));
  const link = document.createElement("a"); link.href = url; link.download = `${id}.${format}`; link.click(); URL.revokeObjectURL(url);
}

function validTileSource(source: TileSource, artifactId: string, contentHash: string, revision: string, base: string, detection: Detection) {
  if (source.artifact_id !== artifactId || source.content_hash !== contentHash || source.renderer_revision !== revision ||
      !/^[a-f0-9]{64}$/.test(source.revision) || source.tile_endpoint !== `${base}/tiles/${source.revision}` ||
      !Number.isInteger(source.width) || source.width <= 0 || !Number.isInteger(source.height) || source.height <= 0 ||
      source.tile_size !== 256 || source.max_level !== Math.max(0, Math.ceil(Math.log2(Math.max(source.width, source.height) / 256))) ||
      Object.keys(source.candidate_pixels).length !== detection.total) return false;
  return detection.detections.every(item => {
    if (!Object.hasOwn(source.candidate_pixels, item.id)) return false;
    const point = source.candidate_pixels[item.id];
    return point === null || (Array.isArray(point) && point.length === 2 && point.every(Number.isFinite) &&
      point[0] >= 0 && point[0] < source.width && point[1] >= 0 && point[1] < source.height);
  });
}

export function ShipFindingView({ artifactId, contentHash, metadata }: GkbArtifactViewProps) {
  const { t, text: localText } = useLocale();
  const extension = (metadata.extensions as Record<string, unknown> | undefined)?.[SHIP_DETECTION_EXTENSION] as Detection | undefined;
  const [job, setJob] = useState<Job | null>(null);
  const [tileSource, setTileSource] = useState<TileSource | null>(null);
  const [error, setError] = useState<string | null | LocalMessage>(null);
  const [verified, setVerified] = useState(false);
  const [filter, setFilter] = useState("");
  const [scrollTop, setScrollTop] = useState(0);
  const candidateScroll = useRef<HTMLDivElement>(null);
  const [sort, setSort] = useState(false);
  const [attempt, setAttempt] = useState(0);
  const [pixel, setPixel] = useState<number[] | null>(null);
  const candidates = extension?.detections;
  const base = `/v1/gkb/artifacts/${encodeURIComponent(artifactId)}/ship-visualization`;

  useEffect(() => {
    if (!extension) return;
    let active = true;
    let timer: ReturnType<typeof setTimeout>;
    const controller = new AbortController();
    setJob(null); setTileSource(null); setPixel(null); setError(null); setVerified(false);
    async function poll(queue = false) {
      try {
        const result = await api<Job>(base, { method: queue ? "POST" : "GET", signal: controller.signal }, String(metadata.project_id));
        if (!active) return;
        if (result.artifact_id !== artifactId || result.content_hash !== contentHash) throw new LocalError(message("Saved finding identity mismatch"));
        if (result.status === "ready") {
          const source = await api<TileSource>(`${base}/tile-source`, {signal: controller.signal}, String(metadata.project_id));
          if (!active) return;
          if (!validTileSource(source, artifactId, contentHash, result.renderer_revision, base, extension!)) throw new LocalError(message("Verified image tiles are unavailable or do not match the saved finding"));
          setTileSource(source);
        }
        setJob(result);
        if (result.status === "queued" || result.status === "running") timer = setTimeout(() => poll(), 2000);
      } catch (cause) { if (active) setError(cause instanceof Error ? issue(cause) : message("Visualization failed")); }
    }
    void poll(true);
    return () => { active = false; clearTimeout(timer); controller.abort(); };
  }, [artifactId, contentHash, base, extension, metadata.project_id, attempt]);

  const searchable = useMemo(() => (candidates ?? []).map(item => ({item,
    text: JSON.stringify(item).toLowerCase()})), [candidates]);
  const rows = useMemo(() => {
    const needle = filter.toLowerCase();
    const selected = searchable.filter(row => !needle || row.text.includes(needle)).map(row => row.item);
    return sort ? selected.toSorted((a, b) => b.confidence - a.confidence) : selected;
  }, [searchable, filter, sort]);
  const scores = useMemo(() => (candidates ?? []).map(item => item.confidence).sort((a, b) => a-b), [candidates]);
  useEffect(() => { setScrollTop(0); if (candidateScroll.current) candidateScroll.current.scrollTop = 0; }, [filter, sort]);
  const first = Math.min(Math.max(0, Math.floor(scrollTop / 32) - 5), Math.max(0, rows.length - 22));
  const visible = rows.slice(first, first + 22);
  if (!extension || !Array.isArray(candidates)) return null;
  const measures = metadata.measures as Record<string, { value: unknown }> | undefined;
  const metrics: [MessageKey, unknown][] = [
    ["Retained candidates", extension.total], ["Result completeness", t("Verified")],
    ["Score minimum", scores[0]], ["Score median", scores.length ? (scores[Math.floor((scores.length-1)/2)] + scores[Math.floor(scores.length/2)]) / 2 : undefined],
    ["Score mean", scores.length ? scores.reduce((a,b) => a+b, 0)/scores.length : undefined], ["Score maximum", scores.at(-1)],
    ["Catalog cloud cover (%)", measures?.catalog_cloud_cover?.value], ["Accuracy", undefined], ["Calibrated probabilities", undefined], ["Vessel lengths", undefined], ["Observable coverage", undefined],
  ];
  return <Card>
    <CardHeader><CardTitle>{t("Ship findings")}</CardTitle></CardHeader>
    <CardContent className="space-y-4">
      <p>{t("Scores are uncalibrated detector scores. Geometry describes the source footprint.")}</p>
      <dl className="grid grid-cols-2 gap-2 text-sm">{metrics.map(([label,value]) => <div key={label}><dt className="text-muted-foreground">{t(label)}</dt><dd>{typeof value === "number" ? Number(value.toFixed(6)) : value == null ? t("Unavailable") : String(value)}</dd></div>)}</dl>
      <p role="status">{t("Visualization") + " "}{verified ? t("complete") : t("incomplete")}{!verified && job ? ` · ${stateLabel(job.status, t)}` : ""}</p>
      {error || job?.error ? <p role="alert">{localText(error) ?? job?.error?.message}</p> : null}
      {(error || job?.status === "failed") && <Button onClick={() => setAttempt(value => value+1)}>{t("Retry visualization")}</Button>}
      {job?.status === "ready" && tileSource && <ShipImageViewer source={tileSource} pixel={pixel} onReady={setVerified} />}
      {job?.status === "ready" && <a href={`/api/services${base}/artifacts/overview.png`} download>{t("Download full-resolution PNG")}</a>}
      <div className="flex flex-wrap gap-2">
        <Button onClick={() => save(artifactId, candidates, "csv")}>{t("Export all CSV")}</Button><Button onClick={() => save(artifactId, candidates, "geojson")}>{t("Export all GeoJSON")}</Button>
        <input aria-label={t("Search ship findings")} placeholder={t("Search candidates")} value={filter} onChange={event => setFilter(event.target.value)} className="border p-2" />
        <Button onClick={() => setSort(value => !value)}>{sort ? t("Restore result order") : t("Sort scores descending")}</Button>
      </div>
      <p>{t("{p1} of {p2} candidates", { p1: rows.length, p2: candidates.length })}</p>
      <div ref={candidateScroll} className="max-h-96 overflow-auto" onScroll={event => setScrollTop(event.currentTarget.scrollTop)}><table className="w-full whitespace-nowrap text-sm"><thead><tr><th>{t("Candidate ID")}</th><th>{t("Longitude")}</th><th>{t("Latitude")}</th><th>{t("Score")}</th><th>{t("Score type")}</th></tr></thead><tbody>{first > 0 && <tr aria-hidden="true"><td colSpan={5} style={{height: first * 32}} /></tr>}{visible.map(item => <tr key={item.id} style={{height: 32}}><td><button className="underline" disabled={!tileSource?.candidate_pixels[item.id]} onClick={() => setPixel(tileSource?.candidate_pixels[item.id] ?? null)}>{item.id}</button></td><td>{item.geometry.coordinates[0]}</td><td>{item.geometry.coordinates[1]}</td><td>{item.confidence}</td><td>{item.score_type}</td></tr>)}{first + visible.length < rows.length && <tr aria-hidden="true"><td colSpan={5} style={{height: (rows.length - first - visible.length) * 32}} /></tr>}</tbody></table></div>
    </CardContent>
  </Card>;
}

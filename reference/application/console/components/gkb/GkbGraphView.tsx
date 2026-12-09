// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import type { MessageKey } from "@/lib/i18n/messages";
import { useLocale } from "@/components/locale-provider";
import dynamic from "next/dynamic";
import {
  Component,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import {
  Crosshair,
  ExternalLink,
  Focus,
  Maximize2,
  RotateCcw,
  Search,
  X,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import type {
  GkbVisualizationArtifact,
  GkbVisualizationRelation,
  GkbVisualizationResponse,
} from "@/lib/types";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Select } from "@/components/ui/select";
import { artifactHref, artifactLabel } from "./visualization-utils";
import {
  applyGraphColors,
  cachedGkbGraphModel,
  DEFAULT_GRAPH_NODE_PALETTE,
  graphNodePaletteFromTheme,
  persistedDegree,
  type GraphColorMode,
  type GraphLegendEntry,
} from "./gkb-graph-model";
import type {
  GkbGraphVisibility,
  GkbSigmaCanvasHandle,
  RendererStatus,
} from "./GkbSigmaCanvas";

const GkbSigmaCanvas = dynamic(
  () => import("./GkbSigmaCanvas").then((module) => module.GkbSigmaCanvas),
  { ssr: false },
);

class GraphRendererBoundary extends Component<
  { children: React.ReactNode; onError(error: Error): void },
  { failed: boolean }
> {
  state = { failed: false };

  static getDerivedStateFromError() {
    return { failed: true };
  }

  componentDidCatch(error: Error) {
    this.props.onError(error);
  }

  render() {
    return this.state.failed ? null : this.props.children;
  }
}

const COLOR_MODES: Array<{ value: GraphColorMode; label: MessageKey }> = [
  { value: "document_type", label: "Document type" },
  { value: "producer", label: "Producer" },
  { value: "agent", label: "Agent" },
  { value: "review_state", label: "Review state" },
  { value: "lifecycle_state", label: "Lifecycle" },
];

export type GkbGraphViewProps = {
  active?: boolean;
  data: GkbVisualizationResponse;
  selectedNodeId: string | null;
  onSelectedNodeChange(nodeId: string | null): void;
};

function useReducedMotion() {
  const [reduced, setReduced] = useState(false);
  useEffect(() => {
    if (typeof window.matchMedia !== "function") return;
    const query = window.matchMedia("(prefers-reduced-motion: reduce)");
    const update = () => setReduced(query.matches);
    update();
    query.addEventListener?.("change", update);
    return () => query.removeEventListener?.("change", update);
  }, []);
  return reduced;
}

function useGraphNodePalette() {
  const [palette, setPalette] = useState(DEFAULT_GRAPH_NODE_PALETTE);
  useEffect(() => {
    const root = document.documentElement;
    const update = () => {
      const styles = getComputedStyle(root);
      setPalette(graphNodePaletteFromTheme(
        styles.getPropertyValue("--primary"),
        styles.getPropertyValue("--muted-foreground"),
        styles.getPropertyValue("--accent-foreground"),
        root.classList.contains("dark"),
      ));
    };
    update();
    const observer = new MutationObserver(update);
    observer.observe(root, { attributes: true, attributeFilter: ["class", "style"] });
    return () => observer.disconnect();
  }, []);
  return palette;
}

function Legend({ title, entries }: { title: string; entries: GraphLegendEntry[] }) {
  return (
    <div>
      <h4 className="text-xs font-medium">{title}</h4>
      <ul className="mt-1 flex flex-wrap gap-x-3 gap-y-1 text-xs text-muted-foreground">
        {entries.map((entry) => (
          <li className="inline-flex items-center gap-1" key={entry.key}>
            <span className="h-2.5 w-2.5 rounded-sm" style={{ backgroundColor: entry.color }} />
            {entry.label} ({entry.count})
          </li>
        ))}
      </ul>
    </div>
  );
}

export function GkbGraphView({
  active = true,
  data,
  selectedNodeId,
  onSelectedNodeChange,
}: GkbGraphViewProps) {
  const { t } = useLocale();
  const [relationType, setRelationType] = useState("all");
  const [minimumDegree, setMinimumDegree] = useState(0);
  const [showMissing, setShowMissing] = useState(true);
  const [colorMode, setColorMode] = useState<GraphColorMode>("document_type");
  const [layoutRevision, setLayoutRevision] = useState(0);
  const [rendererRevision, setRendererRevision] = useState(0);
  const [rendererStatus, setRendererStatus] = useState<RendererStatus>("initializing");
  const [rendererError, setRendererError] = useState<Error | null>(null);
  const [hoveredNodeId, setHoveredNodeId] = useState<string | null>(null);
  const [selectedEdgeId, setSelectedEdgeId] = useState<string | null>(null);
  const [hoveredEdgeId, setHoveredEdgeId] = useState<string | null>(null);
  const [selectedRelation, setSelectedRelation] = useState<GkbVisualizationRelation | null>(null);
  const [hoveredRelation, setHoveredRelation] = useState<GkbVisualizationRelation | null>(null);
  const [searchValue, setSearchValue] = useState("");
  const canvasRef = useRef<GkbSigmaCanvasHandle>(null);
  const reducedMotion = useReducedMotion();
  const nodePalette = useGraphNodePalette();
  const canRankByTotalDegree = data.capabilities.incoming_counts && data.capabilities.complete_hub_ranking;

  const model = useMemo(
    () => cachedGkbGraphModel(data, layoutRevision > 0),
    // layoutRevision is intentionally a rebuild trigger for the explicit Reset layout action.
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [data, layoutRevision],
  );
  const nodeLegend = useMemo(
    () => applyGraphColors(model, data, colorMode, nodePalette),
    [colorMode, data, model, nodePalette],
  );
  const loadedById = useMemo(
    () => new Map(data.artifacts.map((artifact) => [artifact.artifact_id, artifact])),
    [data.artifacts],
  );
  const relationTypes = useMemo(
    () => [...new Set(data.relations.map((relation) => relation.relation_type))].sort(),
    [data.relations],
  );
  const ranked = useMemo(() => [...data.artifacts].sort((left, right) =>
    persistedDegree(right) - persistedDegree(left) || left.artifact_id.localeCompare(right.artifact_id)),
  [data.artifacts]);

  const visibleLoadedIds = useMemo(() => new Set(data.artifacts
    .filter((artifact) => !canRankByTotalDegree || persistedDegree(artifact) >= minimumDegree)
    .map((artifact) => artifact.artifact_id)),
  [canRankByTotalDegree, data.artifacts, minimumDegree]);
  const visibleRelations = useMemo(() => data.relations.filter((relation) =>
    visibleLoadedIds.has(relation.source_artifact_id) &&
    (relationType === "all" || relation.relation_type === relationType) &&
    (relation.target_loaded ? visibleLoadedIds.has(relation.target_artifact_id) : showMissing)),
  [data.relations, relationType, showMissing, visibleLoadedIds]);
  const visibleStubIds = useMemo(() => new Set(visibleRelations
    .filter((relation) => !relation.target_loaded)
    .map((relation) => relation.target_artifact_id)),
  [visibleRelations]);
  const visibleNodeIds = useMemo(
    () => new Set([...visibleLoadedIds, ...visibleStubIds]),
    [visibleLoadedIds, visibleStubIds],
  );
  const neighborIds = useMemo(() => {
    const result = new Set<string>();
    if (!selectedNodeId) return result;
    visibleRelations.forEach((relation) => {
      if (relation.source_artifact_id === selectedNodeId) result.add(relation.target_artifact_id);
      if (relation.target_artifact_id === selectedNodeId) result.add(relation.source_artifact_id);
    });
    return result;
  }, [selectedNodeId, visibleRelations]);
  const selectedArtifact = selectedNodeId ? loadedById.get(selectedNodeId) ?? null : null;
  const selectedStub = selectedNodeId && !selectedArtifact && visibleStubIds.has(selectedNodeId)
    ? selectedNodeId
    : null;

  useEffect(() => {
    if (!canRankByTotalDegree) setMinimumDegree(0);
  }, [canRankByTotalDegree]);
  useEffect(() => {
    if (relationType !== "all" && !relationTypes.includes(relationType)) setRelationType("all");
  }, [relationType, relationTypes]);
  useEffect(() => {
    if (selectedNodeId && !visibleNodeIds.has(selectedNodeId)) onSelectedNodeChange(null);
  }, [onSelectedNodeChange, selectedNodeId, visibleNodeIds]);
  useEffect(() => {
    if (selectedRelation && !visibleRelations.includes(selectedRelation)) {
      setSelectedEdgeId(null);
      setSelectedRelation(null);
    }
    if (hoveredRelation && !visibleRelations.includes(hoveredRelation)) {
      setHoveredEdgeId(null);
      setHoveredRelation(null);
    }
  }, [hoveredRelation, selectedRelation, visibleRelations]);

  const focusSelection = useCallback((nodeId: string | null) => {
    onSelectedNodeChange(nodeId);
    setSelectedEdgeId(null);
    setSelectedRelation(null);
    if (nodeId) window.requestAnimationFrame(() => canvasRef.current?.focusNode(nodeId));
  }, [onSelectedNodeChange]);

  const handleNodeDoubleClick = useCallback((nodeId: string) => {
    if (!loadedById.has(nodeId)) return;
    const opened = window.open(artifactHref(nodeId), "_blank", "noopener,noreferrer");
    if (opened) opened.opener = null;
  }, [loadedById]);
  const handleRendererStatus = useCallback((status: RendererStatus, error?: Error) => {
    setRendererStatus(status);
    setRendererError(error ?? null);
  }, []);
  const handleEdgeClick = useCallback((edgeId: string | null, relation: GkbVisualizationRelation | null) => {
    setSelectedEdgeId(edgeId);
    setSelectedRelation(relation);
  }, []);
  const handleEdgeHover = useCallback((edgeId: string | null, relation: GkbVisualizationRelation | null) => {
    setHoveredEdgeId(edgeId);
    setHoveredRelation(relation);
  }, []);
  const handleNodeHover = useCallback((nodeId: string | null) => setHoveredNodeId(nodeId), []);
  const handleNodeClick = useCallback((nodeId: string) => focusSelection(nodeId || null), [focusSelection]);

  const visibility: GkbGraphVisibility = useMemo(() => ({
    relationType,
    minimumDegree: canRankByTotalDegree ? minimumDegree : 0,
    showMissing,
    selectedNodeId,
    hoveredNodeId,
    selectedEdgeId,
    hoveredEdgeId,
  }), [canRankByTotalDegree, hoveredEdgeId, hoveredNodeId, minimumDegree, relationType, selectedEdgeId, selectedNodeId, showMissing]);

  if (rendererStatus === "error") {
    return (
      <section aria-labelledby="graph-heading" aria-label={t("Relationship graph")} className="space-y-4">
        <div>
          <h2 id="graph-heading" className="text-lg font-semibold">{t("Relationship graph")}</h2>
          <p className="text-sm text-muted-foreground">{t("Interactive WebGL relationship explorer.")}</p>
        </div>
        <div role="alert" className="rounded-lg border border-destructive bg-destructive/5 p-5">
          <h3 className="font-semibold">{t("Interactive graph unavailable")}</h3>
          <p className="mt-2 text-sm">
            {t("WebGL or hardware acceleration is unavailable, so this graph cannot be initialized safely. Enable browser hardware acceleration, update your browser or graphics driver, or check whether an administrator policy blocks WebGL, then try again.")}
          </p>
          {rendererError?.message && <p className="mt-2 text-xs text-muted-foreground">{rendererError.message}</p>}
          <Button className="mt-4" onClick={() => {
            setRendererError(null);
            setRendererStatus("initializing");
            setRendererRevision((current) => current + 1);
          }}>{t("Retry initialization")}</Button>
        </div>
      </section>
    );
  }

  return (
    <section aria-labelledby="graph-heading" aria-label={t("Relationship graph")} className="space-y-4">
      <div>
        <h2 id="graph-heading" className="text-lg font-semibold">{t("Relationship graph")}</h2>
        <p className="text-sm text-muted-foreground">
          {canRankByTotalDegree
            ? t("Node size uses persisted incoming plus outgoing degree. Ranking is among loaded primary artifacts, not the whole corpus.")
            : t("Complete incoming counts and loaded-set hub ranking are unavailable for this partial result.")}
          {" " + t("Pan, zoom, drag nodes, or use the equivalent controls and lists.")}
        </p>
      </div>
      <div className="flex flex-wrap items-end gap-3 rounded-lg border border-border p-3">
        <label className="space-y-1 text-xs">
          <span>{t("Relation type")}</span>
          <Select value={relationType} onChange={(event) => setRelationType(event.target.value)}>
            <option value="all">{t("All persisted types")}</option>
            {relationTypes.map((type) => <option key={type} value={type}>{type}</option>)}
          </Select>
        </label>
        <label className="space-y-1 text-xs">
          <span>{t("Minimum total degree")}</span>
          <Input className="w-32" type="number" min={0} max={9999}
            disabled={!canRankByTotalDegree} value={canRankByTotalDegree ? minimumDegree : 0}
            onChange={(event) => setMinimumDegree(Math.max(0, Number(event.target.value) || 0))} />
        </label>
        <label className="space-y-1 text-xs">
          <span>{t("Color by")}</span>
          <Select value={colorMode} onChange={(event) => setColorMode(event.target.value as GraphColorMode)}>
            {COLOR_MODES.map((mode) => <option key={mode.value} value={mode.value}>{t(mode.label)}</option>)}
          </Select>
        </label>
        <label className="flex h-9 items-center gap-2 text-xs">
          <input type="checkbox" checked={showMissing} onChange={(event) => setShowMissing(event.target.checked)} />
          {t("Show missing-target stubs")}
        </label>
        <div className="w-full min-w-0 space-y-1 text-xs sm:w-auto">
          <label htmlFor="gkb-graph-node-search">{t("Search loaded artifacts")}</label>
          <div className="flex min-w-0 flex-col gap-1 sm:flex-row">
            <div className="relative min-w-0 flex-1">
              <Search className="absolute left-2 top-2 h-4 w-4 text-muted-foreground" />
              <Input id="gkb-graph-node-search" className="w-full min-w-0 pl-8 sm:w-64" list="gkb-graph-node-options" value={searchValue}
                onChange={(event) => setSearchValue(event.target.value)}
                onKeyDown={(event) => {
                  if (event.key !== "Enter") return;
                  const match = data.artifacts.find((artifact) =>
                    artifact.artifact_id === searchValue || artifactLabel(artifact) === searchValue);
                  if (match && visibleLoadedIds.has(match.artifact_id)) focusSelection(match.artifact_id);
                }} />
              <datalist id="gkb-graph-node-options">
                {data.artifacts.filter((artifact) => visibleLoadedIds.has(artifact.artifact_id)).map((artifact) =>
                  <option key={artifact.artifact_id} value={artifact.artifact_id}>{artifactLabel(artifact)}</option>)}
              </datalist>
            </div>
            <Button size="sm" variant="outline" onClick={() => {
              const value = searchValue.toLocaleLowerCase();
              const match = data.artifacts.find((artifact) => visibleLoadedIds.has(artifact.artifact_id) &&
                (artifact.artifact_id.toLocaleLowerCase() === value || artifactLabel(artifact).toLocaleLowerCase().includes(value)));
              if (match) focusSelection(match.artifact_id);
            }}>{t("Select")}</Button>
          </div>
        </div>
      </div>

      <div className="flex flex-wrap gap-2" aria-label={t("Graph camera controls")}>
        <Button size="sm" variant="outline" aria-label={t("Zoom in")} onClick={() => canvasRef.current?.zoomIn()}><ZoomIn className="h-4 w-4" /></Button>
        <Button size="sm" variant="outline" aria-label={t("Zoom out")} onClick={() => canvasRef.current?.zoomOut()}><ZoomOut className="h-4 w-4" /></Button>
        <Button size="sm" variant="outline" onClick={() => canvasRef.current?.fit()}><Maximize2 className="mr-1 h-4 w-4" />{" " + t("Fit graph")}</Button>
        <Button size="sm" variant="outline" onClick={() => canvasRef.current?.resetCamera()}><Crosshair className="mr-1 h-4 w-4" />{" " + t("Reset camera")}</Button>
        <Button size="sm" variant="outline" onClick={() => setLayoutRevision((current) => current + 1)}><RotateCcw className="mr-1 h-4 w-4" />{" " + t("Reset layout")}</Button>
        <Button size="sm" variant="outline" disabled={!selectedNodeId} onClick={() => focusSelection(null)}><X className="mr-1 h-4 w-4" />{" " + t("Clear selection")}</Button>
        <Button size="sm" variant="outline" disabled={!canRankByTotalDegree || !ranked.length}
          onClick={() => focusSelection(ranked[0]?.artifact_id ?? null)}><Focus className="mr-1 h-4 w-4" />{" " + t("Focus top loaded hub")}</Button>
      </div>

      <div className="rounded-lg border border-border p-3 space-y-2">
        <Legend title={COLOR_MODES.find((mode) => mode.value === colorMode)?.label ?? t("Nodes")} entries={nodeLegend} />
        <Legend title={t("Persisted relation type")} entries={model.edgeLegend} />
        <p className="text-xs text-muted-foreground">{t("Circles are loaded artifacts; squares are explicit targets outside the loaded set. Arrows show direction. Parallel relations curve independently.")}</p>
      </div>

      <div className="grid gap-4 xl:grid-cols-[minmax(0,2fr)_minmax(18rem,1fr)]">
        <div className="relative min-w-0 overflow-hidden rounded-lg border border-border bg-muted/20">
          {!visibleLoadedIds.size && <p className="absolute inset-0 z-10 grid place-items-center text-sm text-muted-foreground">{t("No loaded artifacts meet the current graph controls.")}</p>}
          <GraphRendererBoundary key={`${layoutRevision}:${rendererRevision}`} onError={(error) => handleRendererStatus("error", error)}>
            <GkbSigmaCanvas ref={canvasRef} model={model} active={active}
              colorVersion={`${colorMode}:${nodePalette.categories.join(":")}`}
              visibility={visibility} reducedMotion={reducedMotion}
              onNodeClick={handleNodeClick} onNodeDoubleClick={handleNodeDoubleClick}
              onNodeHover={handleNodeHover} onEdgeClick={handleEdgeClick} onEdgeHover={handleEdgeHover}
              onRendererStatusChange={handleRendererStatus} />
          </GraphRendererBoundary>
          {hoveredRelation && (
            <div
              aria-hidden="true"
              data-testid="gkb-edge-hover-popup"
              className="pointer-events-none absolute right-3 top-3 z-20 max-w-[min(24rem,calc(100%-1.5rem))] rounded-lg border border-primary/70 bg-background/95 p-3 shadow-xl backdrop-blur"
            >
              <Badge>{t("Hovered relation")}</Badge>
              <h3 className="mt-2 font-medium">{hoveredRelation.relation_type}</h3>
              <p className="mt-1 break-all text-xs">
                {hoveredRelation.source_artifact_id} → {hoveredRelation.target_artifact_id}
              </p>
              <p className="mt-1 text-xs text-muted-foreground">
                {t("Confidence") + " "}{Math.round(hoveredRelation.confidence * 100)}%
              </p>
            </div>
          )}
        </div>

        <div className="space-y-4">
          {(selectedArtifact || selectedStub) && (
            <div data-testid="gkb-graph-inspector" className="rounded-lg border border-primary p-3">
              <Badge>{selectedArtifact ? t("Selected") : t("Selected missing target")}</Badge>
              <h3 className="mt-2 break-all font-medium">{selectedArtifact ? artifactLabel(selectedArtifact) : selectedStub}</h3>
              {selectedArtifact ? (
                <>
                  <p className="mt-1 text-xs text-muted-foreground">{selectedArtifact.summary}</p>
                  <p className="mt-2 text-xs">{canRankByTotalDegree ? t("{p1} incoming", { p1: selectedArtifact.incoming_relation_count ?? "Unknown" }) : t("Incoming unavailable")} · {selectedArtifact.outgoing_relation_count ?? t("Unknown")}{" " + t("outgoing · {p1} visible neighbors", { p1: neighborIds.size })}</p>
                  <a className="mt-2 inline-flex items-center gap-1 text-sm text-primary hover:underline"
                    href={artifactHref(selectedArtifact.artifact_id)} target="_blank" rel="noopener noreferrer">{t("Open artifact") + " "}<ExternalLink className="h-3.5 w-3.5" /></a>
                </>
              ) : <p className="mt-1 text-xs text-muted-foreground">{t("This explicit relation target is outside the bounded loaded set and is not navigable.")}</p>}
            </div>
          )}
          {selectedRelation && (
            <div data-testid="gkb-edge-inspector" className="rounded-lg border border-primary p-3">
              <Badge>{t("Selected relation")}</Badge>
              <h3 className="mt-2 font-medium">{selectedRelation.relation_type}</h3>
              <p className="mt-1 break-all text-xs">{selectedRelation.source_artifact_id} → {selectedRelation.target_artifact_id}</p>
              <p className="mt-1 text-xs text-muted-foreground">{t("Confidence") + " "}{Math.round(selectedRelation.confidence * 100)}%</p>
            </div>
          )}
          <div>
            <h3 className="font-medium">{t("Loaded artifact ranking")}</h3>
            <p className="text-xs text-muted-foreground">{canRankByTotalDegree ? t("Ranked only among loaded primary artifacts by total persisted degree.") : t("Unranked because complete incoming counts are unavailable.")}</p>
            <ol className="mt-2 max-h-[22rem] space-y-1 overflow-auto">
              {(canRankByTotalDegree ? ranked.filter((artifact) => visibleLoadedIds.has(artifact.artifact_id)) : data.artifacts.filter((artifact) => visibleLoadedIds.has(artifact.artifact_id))).map((artifact, index) => (
                <li key={artifact.artifact_id}><button type="button"
                  className="w-full rounded border border-border p-2 text-left text-xs hover:bg-muted focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                  onClick={() => focusSelection(artifact.artifact_id)} aria-pressed={selectedNodeId === artifact.artifact_id}>
                  <span className="font-medium">{canRankByTotalDegree ? `${index + 1}. ` : ""}{artifactLabel(artifact)}</span>
                  <span className="block text-muted-foreground">{canRankByTotalDegree ? artifact.incoming_relation_count ?? t("Unknown") : t("Incoming unavailable")}{" " + t("in /") + " "}{artifact.outgoing_relation_count ?? t("Unknown")}{" " + t("out")}</span>
                </button></li>
              ))}
            </ol>
          </div>
          <div>
            <h3 className="font-medium">{t("Visible persisted relations")}</h3>
            {visibleRelations.length ? <ul className="mt-2 max-h-[18rem] space-y-1 overflow-auto text-xs">
              {visibleRelations.map((relation, index) => <li key={`${relation.source_artifact_id}:${relation.relation_type}:${relation.target_artifact_id}:${index}`}>
                <button type="button" className="w-full rounded border border-border p-2 text-left focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                  onClick={() => { focusSelection(relation.target_artifact_id); setSelectedRelation(relation); }}
                  aria-pressed={selectedRelation === relation}>
                  <span className="break-all">{relation.source_artifact_id}</span><span className="mx-1 font-medium text-primary">—{relation.relation_type}→</span><span className="break-all">{relation.target_artifact_id}</span>
                  <span className="mt-1 block text-muted-foreground">{t("Confidence") + " "}{Math.round(relation.confidence * 100)}%{!relation.target_loaded ? t("· Missing target outside loaded set") : ""}</span>
                </button>
              </li>)}
            </ul> : <p className="mt-2 text-xs text-muted-foreground">{t("No persisted relations match the current controls.")}</p>}
          </div>
        </div>
      </div>
    </section>
  );
}

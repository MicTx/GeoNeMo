// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import { message, type LocalMessage, type LocaleFormat, type MessageKey } from "@/lib/i18n/messages";
import { useLocale } from "@/components/locale-provider";
import { useEffect, useMemo, useRef, useState } from "react";
import {
  ArrowDown,
  ArrowUp,
  ExternalLink,
  GitBranch,
  List,
  Loader2,
  Map,
  Network,
  Search,
  Settings2,
  Timer,
  X,
} from "lucide-react";
import { useQuery, keepPreviousData } from "@tanstack/react-query";
import { api, catalogVisualization } from "@/lib/api";
import { useGkbSession } from "@/components/query-provider";
import type {
  GkbArtifactSummary,
  GkbCatalogCapabilities,
  GkbCatalogQuery,
  GkbCatalogResponse,
  GkbCatalogSort,
} from "@/lib/types";
import { PageShell } from "@/components/PageShell";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Select } from "@/components/ui/select";
import { cn } from "@/lib/utils";
import { GkbGraphView } from "./GkbGraphView";
import { GkbHierarchyView } from "./GkbHierarchyView";
import { GkbMapExplorer } from "./GkbMapExplorer";
import { GkbTimelineView } from "./GkbTimelineView";
import { GkbVisualizationStatus } from "./GkbVisualizationStatus";

import { loadViewerPage, pageSize, type PageSize } from "./paging";
import { GkbPageControls } from "./GkbPageControls";

const PREFERENCES_KEY = "gkb.catalog.preferences.v1";

type ColumnKey =
  | "title"
  | "project"
  | "type"
  | "state"
  | "producer"
  | "created"
  | "activity"
  | "confidence"
  | "review"
  | "visibility"
  | "artifact_id"
  | "committed"
  | "valid_time"
  | "places"
  | "tags"
  | "geometry"
  | "evidence_count"
  | "relation_count"
  | "review_count"
  | "relevance"
  | "source_version"
  | "open";

type CatalogState = {
  text: string;
  artifactId: string;
  projectId: string;
  createdFrom: string;
  createdTo: string;
  bbox: [string, string, string, string];
  whenFrom: string;
  whenTo: string;
  sort: GkbCatalogSort;
  limit: PageSize;
  cursor: string;
};

type ColumnPreferences = {
  order: ColumnKey[];
  visible: Record<ColumnKey, boolean>;
  widths: Partial<Record<ColumnKey, number>>;
  pinned: ColumnKey[];
  density: "comfortable" | "compact";
};

type GkbView = "catalog" | "graph" | "hierarchy" | "timeline" | "map";

const views: Array<{
  value: GkbView;
  label: MessageKey;
  icon: typeof List;
}> = [
  { value: "catalog", label: "Catalog", icon: List },
  { value: "graph", label: "Graph", icon: Network },
  { value: "hierarchy", label: "Hierarchy", icon: GitBranch },
  { value: "timeline", label: "Timeline", icon: Timer },
  { value: "map", label: "Map", icon: Map },
];

const columns: Array<{ key: ColumnKey; label: MessageKey; optional?: boolean }> = [
  { key: "title", label: "Title / Summary" },
  { key: "project", label: "Project" },
  { key: "type", label: "Type / Kind" },
  { key: "state", label: "State" },
  { key: "producer", label: "Producer" },
  { key: "created", label: "Created" },
  { key: "activity", label: "Latest activity" },
  { key: "confidence", label: "Confidence" },
  { key: "review", label: "Review" },
  { key: "visibility", label: "Visibility" },
  { key: "artifact_id", label: "Artifact ID", optional: true },
  { key: "committed", label: "Committed", optional: true },
  { key: "valid_time", label: "Valid time", optional: true },
  { key: "places", label: "Places", optional: true },
  { key: "tags", label: "Tags", optional: true },
  { key: "geometry", label: "Geometry", optional: true },
  { key: "evidence_count", label: "Evidence", optional: true },
  { key: "relation_count", label: "Relations", optional: true },
  { key: "review_count", label: "Reviews", optional: true },
  { key: "relevance", label: "Relevance", optional: true },
  { key: "source_version", label: "Source version", optional: true },
  { key: "open", label: "Open" },
];

const defaultPreferences: ColumnPreferences = {
  order: columns.map((column) => column.key),
  visible: Object.fromEntries(
    columns.map((column) => [column.key, !column.optional || column.key === "open"]),
  ) as Record<ColumnKey, boolean>,
  widths: { title: 340, project: 150, artifact_id: 240 },
  pinned: ["title"],
  density: "comfortable",
};

function loadPreferences(): ColumnPreferences {
  if (typeof window === "undefined") return defaultPreferences;
  try {
    const parsed = JSON.parse(localStorage.getItem(PREFERENCES_KEY) ?? "{}") as Partial<ColumnPreferences>;
    const known = new Set(columns.map((column) => column.key));
    const order = (parsed.order ?? []).filter((key) => known.has(key));
    for (const column of columns) if (!order.includes(column.key)) order.push(column.key);
    return {
      order,
      visible: { ...defaultPreferences.visible, ...(parsed.visible ?? {}) },
      widths: { ...defaultPreferences.widths, ...(parsed.widths ?? {}) },
      pinned: (parsed.pinned ?? defaultPreferences.pinned).filter((key) => known.has(key)),
      density: parsed.density === "compact" ? "compact" : "comfortable",
    };
  } catch {
    return defaultPreferences;
  }
}

function defaultState(): CatalogState {
  return {
    text: "",
    artifactId: "",
    projectId: "",
    createdFrom: "",
    createdTo: "",
    bbox: ["", "", "", ""],
    whenFrom: "",
    whenTo: "",
    sort: "auto",
    limit: 100,
    cursor: "",
  };
}

function urlState(): CatalogState {
  const params = new URLSearchParams(window.location.search);
  const bbox = (params.get("bbox") ?? "").split(",");
  return {
    text: params.get("text") ?? "",
    artifactId: params.get("artifact_id") ?? "",
    projectId: params.get("project_id") ?? "",
    createdFrom: params.get("created_from") ?? "",
    createdTo: params.get("created_to") ?? "",
    bbox: [bbox[0] ?? "", bbox[1] ?? "", bbox[2] ?? "", bbox[3] ?? ""],
    whenFrom: params.get("when_from") ?? "",
    whenTo: params.get("when_to") ?? "",
    sort: (params.get("sort") as GkbCatalogSort | null) ?? "auto",
    limit: pageSize(params.get("limit")),
    cursor: params.get("cursor") ?? "",
  };
}

function urlView(): GkbView {
  const candidate = new URLSearchParams(window.location.search).get("view");
  return views.some((view) => view.value === candidate)
    ? (candidate as GkbView)
    : "catalog";
}

function urlGraphNode(): string | null {
  const value = new URLSearchParams(window.location.search).get("graph_node");
  return value?.trim() || null;
}

function compactIso(value: string, intlLocale: string) {
  if (!value) return "—";
  const parsed = new Date(value);
  return Number.isNaN(parsed.valueOf())
    ? value
    : parsed.toLocaleString(intlLocale, { dateStyle: "medium", timeStyle: "short" });
}

function toRequest(state: CatalogState): GkbCatalogQuery {
  const bboxValues = state.bbox.map(Number);
  const bbox =
    state.bbox.every((value) => value.trim() !== "") &&
    bboxValues.every((value) => Number.isFinite(value))
      ? (bboxValues as [number, number, number, number])
      : null;
  return {
    text: state.text || null,
    artifact_id: state.artifactId || null,
    project_id: state.projectId || null,
    created_from: state.createdFrom || null,
    created_to: state.createdTo || null,
    bbox,
    when_from: state.whenFrom || null,
    when_to: state.whenTo || null,
    sort: state.sort,
    limit: state.limit,
    cursor: state.cursor || null,
  };
}

function inputError(state: CatalogState): MessageKey | null {
  if (!state.bbox.some((value) => value.trim() !== "")) return null;
  if (!state.bbox.every((value) => value.trim() !== "")) {
    return "Complete all four bounding-box coordinates before applying the filter.";
  }
  if (!state.bbox.map(Number).every((value) => Number.isFinite(value))) {
    return "Bounding-box coordinates must be finite numbers.";
  }
  return null;
}

function syncUrl(state: CatalogState, view: GkbView, graphNode: string | null) {
  const params = new URLSearchParams();
  const prior = new URLSearchParams(window.location.search);
  for (const key of ["map_window", "map_camera", "map_cursor", "timeline_from", "timeline_before", "timeline_cursor", "timeline_group"]) {
    if (prior.has(key)) params.set(key, prior.get(key)!);
  }
  const request = toRequest(state);
  Object.entries(request).forEach(([key, value]) => {
    if (
      value === null ||
      value === undefined ||
      value === "" ||
      (key === "limit" && value === 100)
    ) {
      return;
    }
    if (Array.isArray(value)) params.set(key, value.join(","));
    else if (key !== "sort" || value !== "auto") params.set(key, String(value));
  });
  if (state.bbox.some((value) => value.trim() !== "") && request.bbox === null) {
    params.set("bbox", state.bbox.join(","));
  }
  if (view !== "catalog") {
    params.set("view", view);
  }
  if (view === "graph" && graphNode) params.set("graph_node", graphNode);
  const query = params.toString();
  window.history.replaceState({}, "", query ? `/gkb?${query}` : "/gkb");
}

function columnValue(
  row: GkbArtifactSummary,
  key: ColumnKey,
  capabilities: GkbCatalogCapabilities | undefined,
  { t, intlLocale, list, number }: LocaleFormat,
) {
  switch (key) {
    case "title":
      return (
        <div className="min-w-[16rem] space-y-1">
          <a
            className="font-medium text-primary hover:underline"
            href={`/gkb/${encodeURIComponent(row.artifact_id)}`}
            target="_blank"
            rel="noopener noreferrer"
          >
            {row.title || row.artifact_id}
            {row.title_truncated && (
              <span className="ml-1 text-[10px] text-muted-foreground">
                {t("(title truncated)")}
              </span>
            )}
          </a>
          <p className="line-clamp-2 text-xs text-muted-foreground">
            {row.summary}
            {row.summary_truncated && (" " + t("(summary truncated)"))}
          </p>
        </div>
      );
    case "project":
      return row.project_id;
    case "type":
      return (
        <div className="flex flex-wrap gap-1">
          <Badge>{row.document_type}</Badge>
          <Badge className="bg-transparent">{row.kind}</Badge>
        </div>
      );
    case "state":
      return <Badge>{row.lifecycle_state}</Badge>;
    case "producer":
      return (
        <span>
          {row.source.name || t("Unknown")}
          {row.source.name_truncated && (
            <span className="block text-[10px] text-muted-foreground">
              {t("Producer truncated")}
            </span>
          )}
        </span>
      );
    case "created":
      return compactIso(row.created_at, intlLocale);
    case "activity":
      return row.latest_activity ? (
        <div>
          <div>{compactIso(row.latest_activity.at, intlLocale)}</div>
          <div className="text-xs text-muted-foreground">{row.latest_activity.kind}</div>
        </div>
      ) : t("Unavailable");
    case "confidence":
      return number(row.confidence, { style: "percent" });
    case "review":
      return <Badge>{row.review_state}</Badge>;
    case "visibility":
      return row.visibility;
    case "artifact_id":
      return <code className="text-xs">{row.artifact_id}</code>;
    case "committed":
      return compactIso(row.committed_at ?? "", intlLocale);
    case "valid_time":
      return `${row.valid_time.from ?? "…"} → ${row.valid_time.to ?? "…"}`;
    case "places":
      return row.place_count
        ? `${list(row.place_preview, { type: "unit" })}${row.place_count > 3 ? ` +${row.place_count - 3}` : ""}`
        : "—";
    case "tags":
      return row.tag_count
        ? `${list(row.tag_preview, { type: "unit" })}${row.tag_count > 3 ? ` +${row.tag_count - 3}` : ""}`
        : "—";
    case "geometry":
      return t(row.has_geometry ? "Present" : "None");
    case "evidence_count":
      return row.evidence_count;
    case "relation_count":
      return capabilities?.relations
        ? `${row.incoming_relation_count} in / ${row.outgoing_relation_count} out`
        : t("Unavailable");
    case "review_count":
      return capabilities?.reviews ? row.review_count : t("Unavailable");
    case "relevance":
      return row.relevance == null ? "—" : row.relevance.toFixed(4);
    case "source_version":
      return (
        <span>
          {row.source.version ?? "—"}
          {row.source.version_truncated && (" " + t("(truncated)"))}
        </span>
      );
    case "open":
      return (
        <a
          className="inline-flex items-center gap-1 text-xs font-medium text-primary hover:underline"
          href={`/gkb/${encodeURIComponent(row.artifact_id)}`}
          target="_blank"
          rel="noopener noreferrer"
        >
          {t("Open")} <ExternalLink className="h-3.5 w-3.5" />
        </a>
      );
  }
}

export function GkbCatalog() {
  const locale = useLocale();
  const { t, text: localText } = locale;
  const [query, setQuery] = useState<CatalogState>(defaultState);
  const [view, setView] = useState<GkbView>("catalog");
  const [graphNode, setGraphNode] = useState<string | null>(null);
  const [projects, setProjects] = useState<string[]>([]);
  const [projectCursor, setProjectCursor] = useState<string | null>(null);
  const [projectWarning, setProjectWarning] = useState<string | null | LocalMessage>(null);
  const [preferences, setPreferences] =
    useState<ColumnPreferences>(defaultPreferences);
  const [hydrated, setHydrated] = useState(false);
  const session = useGkbSession();
  const [request, setRequest] = useState(toRequest(defaultState()));
  useEffect(() => {
    const timer = window.setTimeout(() => setRequest(toRequest(query)), 150);
    return () => window.clearTimeout(timer);
  }, [query]);
  const scope = JSON.stringify(request);
  const indexing = useRef({scope: "", started: 0});
  useEffect(() => {
    const restart = () => { indexing.current = {scope: "", started: 0}; };
    window.addEventListener("geonemo-gkb-published", restart);
    return () => window.removeEventListener("geonemo-gkb-published", restart);
  }, []);
  const valid = session !== "pending" && hydrated && !inputError(query) && JSON.stringify(toRequest(query)) === scope;
  const browse = useQuery({
    queryKey: ["gkb", session, "browse-v1", request],
    queryFn: ({signal}) => loadViewerPage(request, signal, api.searchGkbArtifacts), enabled: valid && view !== "map" && view !== "timeline",
    placeholderData: keepPreviousData,
    staleTime: 30_000, gcTime: 300_000,
    refetchInterval: query => {
      if (query.state.data?.freshness?.complete !== false ||
          query.state.data.access_path !== "postgres_projection") {
        if (indexing.current.scope === scope) indexing.current.started = 0;
        return false;
      }
      if (indexing.current.scope !== scope || !indexing.current.started) {
        indexing.current = {scope, started: Date.now()};
      }
      return Date.now() - indexing.current.started < 60_000 ? 2000 : false;
    },
  });
  const suggestions = useQuery({
    queryKey: ["gkb", session, "projects-v1"],
    queryFn: ({signal}) => api.getGkbProjects(200, null, signal), enabled: session !== "pending",
    staleTime: 30_000, gcTime: 300_000,
  });
  const lastPage = useRef<{session:typeof session; data:GkbCatalogResponse} | null>(null);
  useEffect(() => {if (browse.data && !browse.isPlaceholderData) lastPage.current = {session,data:browse.data};}, [browse.data,browse.isPlaceholderData,session]);
  const result = browse.data ?? (browse.isError && lastPage.current?.session === session ? lastPage.current.data : null);
  const loading = !valid || browse.isPending;
  const invalidInput = inputError(query);
  const error = invalidInput ? new Error(t(invalidInput)) : browse.error;
  const identities = result?.rows.map(row => row.artifact_id) ?? [];
  const edges = useQuery({
    queryKey: ["gkb", session, "edges-v1", request.project_id, identities,
      result?.rows.map(row => row.content_hash)],
    queryFn: ({signal}) => api.getGkbRelationshipBatches({artifact_ids: identities,
      project_id: request.project_id}, signal),
    enabled: valid && view === "graph" && identities.length > 0,
    staleTime: 30_000, gcTime: 300_000,
  });
  const scopedVisualization = useMemo(() => result ? catalogVisualization(result, edges.data) : null,
    // Freshness and cursor expiry can change without changing renderable data.
    [result?.rows, result?.access_path, result?.capabilities.complete,
      Boolean(result?.next_cursor), result?.warnings, edges.data]);
  const visualizationLoading = loading || (view === "graph" && identities.length > 0 && edges.isPending);
  const scopedVisualizationError = error ?? (view === "graph" ? edges.error : null);
  const [visited, setVisited] = useState({scope: "", graph: false, map: false});
  useEffect(() => {
    setVisited(prior => ({scope, graph: view === "graph" || (prior.scope === scope && prior.graph),
      map: view === "map" || (prior.scope === scope && prior.map)}));
  }, [scope, view]);
  useEffect(() => {
    const timer = window.setTimeout(() => setVisited(current => ({...current,
      graph: view === "graph" && current.graph, map: view === "map" && current.map,
    })), 300_000);
    return () => window.clearTimeout(timer);
  }, [scope, view]);

  useEffect(() => {
    setQuery(urlState());
    setView(urlView());
    setGraphNode(urlGraphNode());
    setPreferences(loadPreferences());
    setHydrated(true);
  }, []);

  useEffect(() => {
    if (!hydrated) return;
    try {
      localStorage.setItem(PREFERENCES_KEY, JSON.stringify(preferences));
    } catch {
      // Preferences remain usable for this tab when durable browser storage is unavailable.
    }
  }, [hydrated, preferences]);

  useEffect(() => {
    if (suggestions.data) {
      setProjects(suggestions.data.project_ids);
      setProjectCursor(suggestions.data.next_cursor);
      setProjectWarning(suggestions.data.warnings[0] ?? null);
    } else if (suggestions.error) {
      setProjectWarning(message("Project suggestions are unavailable; enter a project ID directly."));
    }
  }, [suggestions.data, suggestions.error]);

  useEffect(() => {
    if (hydrated) syncUrl(query, view, graphNode);
  }, [graphNode, hydrated, query, view]);

  useEffect(() => {
    if (view !== "graph" || !graphNode || !scopedVisualization || visualizationLoading) return;
    const inScope = scopedVisualization.artifacts.some(artifact => artifact.artifact_id === graphNode)
      || scopedVisualization.relations.some(relation => relation.target_artifact_id === graphNode);
    if (!inScope) setGraphNode(null);
  }, [graphNode, scopedVisualization, visualizationLoading, view]);

  const displayedColumns = useMemo(
    () =>
      preferences.order
        .filter((key) => preferences.visible[key])
        .map((key) => columns.find((column) => column.key === key))
        .filter((column): column is (typeof columns)[number] => Boolean(column)),
    [preferences],
  );
  const pinnedOffsets = useMemo(() => {
    let left = 0;
    const offsets: Partial<Record<ColumnKey, number>> = {};
    for (const column of displayedColumns) {
      if (preferences.pinned.includes(column.key)) {
        offsets[column.key] = left;
        left += preferences.widths[column.key] ?? 160;
      }
    }
    return offsets;
  }, [displayedColumns, preferences.pinned, preferences.widths]);

  function change(patch: Partial<CatalogState>, keepCursor = false) {
    setQuery((current) => ({
      ...current,
      ...patch,
      cursor: keepCursor ? (patch.cursor ?? current.cursor) : "",
    }));
  }

  function setExactArtifact(value: string) {
    setQuery((current) => ({
      ...current,
      artifactId: value,
      text: value ? "" : current.text,
      projectId: value ? "" : current.projectId,
      createdFrom: value ? "" : current.createdFrom,
      createdTo: value ? "" : current.createdTo,
      bbox: value ? ["", "", "", ""] : current.bbox,
      whenFrom: value ? "" : current.whenFrom,
      whenTo: value ? "" : current.whenTo,
      sort: "auto",
      cursor: "",
    }));
  }

  function clearAll() {
    setQuery({
      text: "",
      artifactId: "",
      projectId: "",
      createdFrom: "",
      createdTo: "",
      bbox: ["", "", "", ""],
      whenFrom: "",
      whenTo: "",
      sort: "auto",
      limit: query.limit,
      cursor: "",
    });
  }

  function changeView(nextView: GkbView) {
    setView(nextView);
    if (nextView !== "graph") setGraphNode(null);
  }

  const pageControls = <GkbPageControls result={result} loading={loading || browse.isFetching}
    size={query.limit} onSize={limit => change({limit})}
    onCursor={cursor => change({cursor}, true)} onRefresh={() => { change({cursor: ""}, true); if (!query.cursor) void browse.refetch(); }} />;

  const filters = [
    query.text && ["Text", query.text, () => change({ text: "" })],
    query.artifactId && ["Artifact", query.artifactId, () => setExactArtifact("")],
    query.projectId && ["Project", query.projectId, () => change({ projectId: "", createdFrom: "", createdTo: "", sort: "auto" })],
    query.createdFrom && ["Created from", query.createdFrom, () => change({ createdFrom: "" })],
    query.createdTo && ["Created to", query.createdTo, () => change({ createdTo: "" })],
    query.bbox.some(Boolean) && ["Bounding box", query.bbox.join(", "), () => change({ bbox: ["", "", "", ""] })],
    query.whenFrom && ["Valid from", query.whenFrom, () => change({ whenFrom: "" })],
    query.whenTo && ["Valid to", query.whenTo, () => change({ whenTo: "" })],
  ].filter(Boolean) as Array<[MessageKey, string, () => void]>;

  return (
    <PageShell
      title={t("GKB knowledge explorer")}
      description={t("Explore bounded immutable artifacts as a catalog, relationship graph, hierarchy, timeline, or map.")}
      actions={
        <>
          <Badge>
            {view === "catalog"
              ? t("{p1} on this page", { p1: result?.rows.length ?? 0 })
              : view === "map" ? t("Viewport results") : view === "timeline" ? t("Timeline results") : t("{p1} loaded", { p1: scopedVisualization?.selected_count ?? 0 })}
          </Badge>
          <Badge>
            {view === "catalog"
              ? result?.access_path ?? t("loading")
              : scopedVisualization?.access_path ?? t("loading")}
          </Badge>
        </>
      }
    >
      <div className="space-y-4">
        <nav aria-label={t("GKB explorer views")} className="flex max-w-full gap-1 overflow-x-auto rounded-lg border border-border bg-muted/30 p-1">
          {views.map((item) => {
            const Icon = item.icon;
            return (
              <button
                key={item.value}
                type="button"
                aria-current={view === item.value ? "page" : undefined}
                onClick={() => changeView(item.value)}
                className={cn(
                  "inline-flex shrink-0 items-center gap-2 rounded-md px-3 py-2 text-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
                  view === item.value
                    ? "bg-background font-medium text-foreground shadow-sm"
                    : "text-muted-foreground hover:text-foreground",
                )}
              >
                <Icon className="h-4 w-4" aria-hidden="true" />
                {t(item.label)}
              </button>
            );
          })}
        </nav>
        <section aria-label={t("Catalog filters")} className="space-y-3 rounded-lg border border-border p-3">
          <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-4">
            <label className="space-y-1 text-xs">
              <span className="text-muted-foreground">{t("Full text")}</span>
              <div className="relative">
                <Search className="absolute left-2.5 top-2.5 h-4 w-4 text-muted-foreground" />
                <Input
                  className="pl-8"
                  value={query.text}
                  disabled={Boolean(query.artifactId)}
                  onChange={(event) => change({ text: event.target.value, sort: "auto", artifactId: "" })}
                  placeholder={t("Search canonical text")}
                />
              </div>
            </label>
            <label className="space-y-1 text-xs">
              <span className="text-muted-foreground">{t("Exact artifact ID")}</span>
              <Input
                value={query.artifactId}
                onChange={(event) => setExactArtifact(event.target.value)}
                placeholder="gkb_…"
              />
            </label>
            <label className="space-y-1 text-xs">
              <span className="text-muted-foreground">{t("Project")}</span>
              <Input
                list="gkb-project-options"
                value={query.projectId}
                disabled={Boolean(query.artifactId)}
                onChange={(event) =>
                  change({
                    projectId: event.target.value,
                    createdFrom: event.target.value ? query.createdFrom : "",
                    createdTo: event.target.value ? query.createdTo : "",
                    sort: "auto",
                    artifactId: "",
                  })
                }
                placeholder={t("All projects")}
              />
              <datalist id="gkb-project-options">
                {projects.map((project) => (
                  <option value={project} key={project}>{project}</option>
                ))}
              </datalist>
            </label>
            <label className="space-y-1 text-xs">
              <span className="text-muted-foreground">{t("Sort")}</span>
              <Select
                value={query.sort}
                disabled={Boolean(query.artifactId || query.text)}
                onChange={(event) => change({ sort: event.target.value as GkbCatalogSort })}
              >
                <option value="auto">{t("Automatic indexed order")}</option>
                {query.projectId ? (
                  <>
                    <option value="created_desc">{t("Created: newest first")}</option>
                    <option value="created_asc">{t("Created: oldest first")}</option>
                  </>
                ) : (
                  <option value="project_created_desc">{t("Project, then newest")}</option>
                )}
              </Select>
            </label>
          </div>

          <details>
            <summary className="cursor-pointer text-sm font-medium">{t("Spatial and temporal filters")}</summary>
            <div className="mt-3 grid gap-3 md:grid-cols-2 xl:grid-cols-4">
              <label className="space-y-1 text-xs">
                <span className="text-muted-foreground">{t("Created from (UTC)")}</span>
                <Input
                  type="datetime-local"
                  disabled={!query.projectId || Boolean(query.artifactId)}
                  value={query.createdFrom.replace("Z", "")}
                  onChange={(event) => change({ createdFrom: event.target.value ? `${event.target.value}Z` : "" })}
                />
              </label>
              <label className="space-y-1 text-xs">
                <span className="text-muted-foreground">{t("Created to (UTC)")}</span>
                <Input
                  type="datetime-local"
                  disabled={!query.projectId || Boolean(query.artifactId)}
                  value={query.createdTo.replace("Z", "")}
                  onChange={(event) => change({ createdTo: event.target.value ? `${event.target.value}Z` : "" })}
                />
              </label>
              <label className="space-y-1 text-xs">
                <span className="text-muted-foreground">{t("Valid from (UTC)")}</span>
                <Input
                  type="datetime-local"
                  disabled={Boolean(query.artifactId)}
                  value={query.whenFrom.replace("Z", "")}
                  onChange={(event) => change({ whenFrom: event.target.value ? `${event.target.value}Z` : "", artifactId: "" })}
                />
              </label>
              <label className="space-y-1 text-xs">
                <span className="text-muted-foreground">{t("Valid to (UTC)")}</span>
                <Input
                  type="datetime-local"
                  disabled={Boolean(query.artifactId)}
                  value={query.whenTo.replace("Z", "")}
                  onChange={(event) => change({ whenTo: event.target.value ? `${event.target.value}Z` : "", artifactId: "" })}
                />
              </label>
            </div>
            <fieldset className="mt-3">
              <legend className="text-xs text-muted-foreground">{t("Bounding box (WGS84)")}</legend>
              <div className="mt-1 grid grid-cols-2 gap-2 md:grid-cols-4">
                {(["Min longitude", "Min latitude", "Max longitude", "Max latitude"] as const).map((label, index) => (
                  <Input
                    key={label}
                    type="number"
                    step="any"
                    aria-label={t(label)}
                    disabled={Boolean(query.artifactId)}
                    placeholder={t(label)}
                    value={query.bbox[index]}
                    onChange={(event) => {
                      const bbox = [...query.bbox] as CatalogState["bbox"];
                      bbox[index] = event.target.value;
                      change({ bbox, artifactId: "" });
                    }}
                  />
                ))}
              </div>
            </fieldset>
          </details>

          <div className="flex flex-wrap items-center gap-2">
            {filters.map(([label, value, remove]) => (
              <Badge key={label} className="gap-1">
                {t(label)}: {value}
                <button type="button" onClick={remove} aria-label={t("Remove {p1} filter", { p1: t(label) })}>
                  <X className="h-3 w-3" />
                </button>
              </Badge>
            ))}
            {filters.length > 0 && (
              <Button variant="ghost" size="sm" onClick={clearAll}>{t("Clear all")}</Button>
            )}
            <label className="ml-auto flex items-center gap-2 text-xs">
              {t("Page size")}
              <Select
                className="w-20"
                value={query.limit}
                onChange={(event) => change({ limit: pageSize(event.target.value) })}
              >
                <option value={50}>50</option>
                <option value={100}>100</option>
                <option value={250}>250</option><option value={500}>500</option>
              </Select>
            </label>
            {view === "catalog" && <details className="relative">
              <summary className="flex h-9 cursor-pointer list-none items-center gap-2 rounded-md border border-border px-3 text-sm">
                <Settings2 className="h-4 w-4" />{" " + t("Columns")}
              </summary>
              <div className="absolute right-0 z-30 mt-2 max-h-[32rem] w-80 overflow-auto rounded-lg border border-border bg-card p-3 shadow-xl">
                <label className="mb-3 flex items-center justify-between text-xs">
                  {t("Density")}
                  <Select
                    className="w-32"
                    value={preferences.density}
                    onChange={(event) =>
                      setPreferences((current) => ({
                        ...current,
                        density: event.target.value as ColumnPreferences["density"],
                      }))
                    }
                  >
                    <option value="comfortable">{t("Comfortable")}</option>
                    <option value="compact">{t("Compact")}</option>
                  </Select>
                </label>
                <div className="space-y-1">
                  {preferences.order.map((key, index) => {
                    const column = columns.find((item) => item.key === key);
                    if (!column) return null;
                    return (
                      <div key={key} className="grid grid-cols-[1fr_auto_auto_auto] items-center gap-1 rounded border border-border p-1">
                        <label className="flex min-w-0 items-center gap-2 text-xs">
                          <input
                            type="checkbox"
                            checked={preferences.visible[key]}
                            onChange={(event) =>
                              setPreferences((current) => ({
                                ...current,
                                visible: { ...current.visible, [key]: event.target.checked },
                              }))
                            }
                          />
                          <span className="truncate">{t(column.label)}</span>
                        </label>
                        <button
                          type="button"
                          aria-label={`${
                            t(preferences.pinned.includes(key) ? "Unpin" : "Pin")
                          } ${t(column.label)}`}
                          aria-pressed={preferences.pinned.includes(key)}
                          className={cn("text-[10px]", preferences.pinned.includes(key) && "font-bold text-primary")}
                          onClick={() =>
                            setPreferences((current) => ({
                              ...current,
                              pinned: current.pinned.includes(key)
                                ? current.pinned.filter((item) => item !== key)
                                : [...current.pinned, key],
                            }))
                          }
                        >
                          {preferences.pinned.includes(key) ? t("Unpin") : t("Pin")}
                        </button>
                        <button
                          type="button"
                          aria-label={t("Move {p1} left", { p1: t(column.label) })}
                          disabled={index === 0}
                          onClick={() =>
                            setPreferences((current) => {
                              const order = [...current.order];
                              [order[index - 1], order[index]] = [order[index], order[index - 1]];
                              return { ...current, order };
                            })
                          }
                        >
                          <ArrowUp className="h-3 w-3" />
                        </button>
                        <button
                          type="button"
                          aria-label={t("Move {p1} right", { p1: t(column.label) })}
                          disabled={index === preferences.order.length - 1}
                          onClick={() =>
                            setPreferences((current) => {
                              const order = [...current.order];
                              [order[index], order[index + 1]] = [order[index + 1], order[index]];
                              return { ...current, order };
                            })
                          }
                        >
                          <ArrowDown className="h-3 w-3" />
                        </button>
                        <label className="col-span-4 flex items-center gap-2 text-[10px] text-muted-foreground">
                          {t("Width")}
                          <input
                            type="range"
                            aria-label={t("{p1} width", { p1: t(column.label) })}
                            min={100}
                            max={480}
                            step={20}
                            value={preferences.widths[key] ?? 160}
                            onChange={(event) =>
                              setPreferences((current) => ({
                                ...current,
                                widths: { ...current.widths, [key]: Number(event.target.value) },
                              }))
                            }
                          />
                        </label>
                      </div>
                    );
                  })}
                </div>
              </div>
            </details>}
          </div>
        </section>

        {view !== "map" && view !== "timeline" && pageControls}
        {scopedVisualization && scopedVisualization.artifacts.length > 0 && <>
          {edges.data && ((visited.scope === scope && visited.graph) || view === "graph") &&
            <div hidden={view !== "graph"} key={`graph:${scope}`}>
              <GkbGraphView data={scopedVisualization} active={view === "graph"}
                selectedNodeId={graphNode} onSelectedNodeChange={setGraphNode} />
            </div>}

        </>}

        {(visited.map || view === "map") && <div hidden={view !== "map"}>
          <GkbMapExplorer request={toRequest(query)} active={view === "map" && valid} onPageSize={limit => change({limit})} />
        </div>}
        {view === "timeline" && <GkbTimelineView request={toRequest(query)} active={valid} onPageSize={limit => change({limit})} />}

        {view === "map" || view === "timeline" ? null : view !== "catalog" ? (
          <>
            <GkbVisualizationStatus
              result={scopedVisualization}
              loading={visualizationLoading}
              error={scopedVisualizationError}
              showRelationStatus={view === "graph"}
              onRetry={
                inputError(query)
                  ? undefined
                  : () => { void browse.refetch(); void edges.refetch(); }
              }
            />
            {!visualizationLoading && !scopedVisualizationError && scopedVisualization?.artifacts.length === 0 && (
              <div className="rounded-lg border border-border p-12 text-center text-sm text-muted-foreground">
                {t("No artifacts match these indexed filters. Adjust the shared scope to populate this view.")}
              </div>
            )}
            {scopedVisualization && scopedVisualization.artifacts.length > 0 && (
              <>
                {view === "hierarchy" && <GkbHierarchyView data={scopedVisualization} />}

                <p className="text-center text-xs text-muted-foreground">
                  {t("Current viewer page · up to {p1} records and 500 explicit relations", { p1: query.limit })}
                </p>
              </>
            )}
          </>
        ) : (
          <>
        {browse.isPlaceholderData && <p role="status">{t("Updating scope; the previous page remains visible.")}</p>}
        {result?.warnings.map((warning) => (
          <div role="status" key={warning} className="rounded-md border border-amber-400/50 bg-amber-500/10 p-3 text-sm text-amber-800 dark:text-amber-200">
            {warning}
          </div>
        ))}
        {projectWarning && (
          <div role="status" className="rounded-md border border-amber-400/50 bg-amber-500/10 p-3 text-sm text-amber-800 dark:text-amber-200">
            {localText(projectWarning)}
          </div>
        )}
        {result && !result.capabilities.complete && (
          <div role="status" className="rounded-md border border-amber-400/50 bg-amber-500/10 p-3 text-sm text-amber-800 dark:text-amber-200">
            <strong>{t("Degraded catalog.")}</strong>{" "}
            {result.access_path === "filesystem_fallback"
              ? t("This is an incomplete filesystem sample; projection-derived counts and pagination may be unavailable.")
              : t("The PostgreSQL projection is incomplete or stale; derived values may be unavailable.")}
          </div>
        )}
        {error && (
          <div role="alert" className="rounded-md border border-destructive/40 bg-destructive/10 p-3 text-sm text-destructive">
            {(error as Error & { code?: string }).code === "gkb_catalog_projection_required" ? (
              <>
                <strong>{t("PostgreSQL catalog projection required.")}</strong>{" " + t("This indexed catalog request cannot use the filesystem fallback.")}
              </>
            ) : (
              error.message
            )}{" "}
            {result
              ? t("The last usable page remains visible.")
              : t("No catalog page has loaded yet.")}
          </div>
        )}

        <div className="relative overflow-auto rounded-lg border border-border">
          {loading && (
            <div role="status" className="absolute inset-x-0 top-0 z-20 flex items-center gap-2 bg-background/90 px-3 py-2 text-xs">
              <Loader2 className="h-3.5 w-3.5 animate-spin" />{" " + t("Loading catalog…")}
            </div>
          )}
          <table className="w-full border-collapse text-left text-sm">
            <thead className="bg-muted/80">
              <tr>
                {displayedColumns.map((column) => (
                  <th
                    key={column.key}
                    scope="col"
                    aria-sort={
                      column.key === "created" && query.projectId && !query.text
                        ? query.sort === "created_asc"
                          ? "ascending"
                          : "descending"
                        : undefined
                    }
                    style={{
                      minWidth: preferences.widths[column.key] ?? 140,
                      left: pinnedOffsets[column.key],
                    }}
                    className={cn(
                      "border-b border-border px-3 py-2 text-xs font-semibold",
                      preferences.pinned.includes(column.key) && "sticky z-10 bg-muted",
                    )}
                  >
                    {t(column.label)}
                    {column.key === "created" && query.projectId && !query.text ? (
                      <button
                        type="button"
                        className="ml-1"
                        aria-label={t("Toggle created-time sort. Currently {p1}.", { p1: query.sort === "created_asc" ? "ascending" : "descending" })}
                        onClick={() =>
                          change({
                            sort: query.sort === "created_asc" ? "created_desc" : "created_asc",
                          })
                        }
                      >
                        {query.sort === "created_asc" ? "↑" : "↓"}
                      </button>
                    ) : null}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {(result?.rows ?? []).map((row) => (
                <tr key={row.artifact_id} className="border-b border-border last:border-0 hover:bg-muted/40">
                  {displayedColumns.map((column) => (
                    <td
                      key={column.key}
                      style={{
                        minWidth: preferences.widths[column.key] ?? 140,
                        left: pinnedOffsets[column.key],
                      }}
                      className={cn(
                        "align-top",
                        preferences.density === "compact" ? "px-2 py-1.5 text-xs" : "px-3 py-3",
                        preferences.pinned.includes(column.key) && "sticky z-[5] bg-background",
                      )}
                    >
                      {columnValue(row, column.key, result?.capabilities, locale)}
                    </td>
                  ))}
                </tr>
              ))}
              {!loading && result && result.rows.length === 0 && (
                <tr>
                  <td colSpan={displayedColumns.length} className="px-4 py-12 text-center text-muted-foreground">
                    {t("No artifacts match these indexed filters.")}
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>

        {projectCursor && (
          <Button
            variant="ghost"
            size="sm"
            onClick={() =>
              api
                .getGkbProjects(200, projectCursor)
                .then((response) => {
                  setProjects((current) => [
                    ...new Set([...current, ...response.project_ids]),
                  ]);
                  setProjectCursor(response.next_cursor);
                  setProjectWarning(response.warnings[0] ?? null);
                })
                .catch(() =>
                  setProjectWarning(
                    message("More project suggestions could not be loaded; existing options remain usable."),
                  ),
                )
            }
          >
            {t("Load more project options")}
          </Button>
        )}
          </>
        )}
        {view !== "map" && view !== "timeline" && pageControls}
      </div>
    </PageShell>
  );
}

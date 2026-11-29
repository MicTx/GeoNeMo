// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { MultiDirectedGraph } from "graphology";
import forceAtlas2, { type ForceAtlas2Settings } from "graphology-layout-forceatlas2";
import type {
  GkbVisualizationArtifact,
  GkbVisualizationRelation,
  GkbVisualizationResponse,
} from "@/lib/types";
import { artifactLabel, stableHash } from "./visualization-utils";

export type GraphColorMode =
  | "document_type"
  | "producer"
  | "agent"
  | "review_state"
  | "lifecycle_state";

export type GkbGraphNodeAttributes = {
  x: number;
  y: number;
  label: string;
  size: number;
  color: string;
  type: "circle" | "square";
  artifactId: string;
  loaded: boolean;
  degree: number;
  category: string;
  forceLabel: boolean;
  hidden: boolean;
  highlighted?: boolean;
  zIndex?: number;
};

export type GkbGraphEdgeAttributes = {
  label: string;
  relationType: string;
  confidence: number;
  sourceArtifactId: string;
  targetArtifactId: string;
  color: string;
  size: number;
  type: "curve";
  hidden: boolean;
  forceLabel: boolean;
  curvature?: number;
};

export type GkbGraph = MultiDirectedGraph<
  GkbGraphNodeAttributes,
  GkbGraphEdgeAttributes
>;

export type GraphLegendEntry = {
  key: string;
  label: string;
  color: string;
  count: number;
};

export type GraphNodePalette = {
  categories: string[];
  notRecorded: string;
  other: string;
  missing: string;
};

export type GraphModel = {
  graph: GkbGraph;
  nodeLegend: GraphLegendEntry[];
  edgeLegend: GraphLegendEntry[];
  relationByEdge: Map<string, GkbVisualizationRelation>;
  topHubIds: Set<string>;
};

export const GRAPH_HUB_LABEL_COUNT = 10;
export const GRAPH_CATEGORY_LIMIT = 8;
export const GRAPH_LAYOUT_ITERATIONS = 120;
export const GRAPH_LAYOUT_SETTINGS: ForceAtlas2Settings = Object.freeze({
  linLogMode: false,
  outboundAttractionDistribution: false,
  barnesHutOptimize: false,
  barnesHutTheta: 0.5,
  gravity: 1,
  scalingRatio: 6,
  slowDown: 4,
  edgeWeightInfluence: 0,
  adjustSizes: true,
  strongGravityMode: false,
});

export const DEFAULT_GRAPH_NODE_PALETTE: GraphNodePalette = {
  categories: [
    "#76b900cc", "#8dcc18cc", "#a3df30cc", "#b7e85acc",
    "#5fa300cc", "#4a8c00cc", "#92c94acc", "#c5ee7acc",
  ],
  notRecorded: "#a1a1a1b3",
  other: "#76b900cc",
  missing: "#a1a1a1b3",
};
const EDGE_COLORS = [
  "#64748b", "#2563eb", "#dc2626", "#059669", "#7c3aed",
  "#d97706", "#0891b2", "#be185d",
];
const NOT_RECORDED = "Not recorded";
const OTHER = "Other";

export function persistedDegree(artifact: GkbVisualizationArtifact): number {
  return (artifact.incoming_relation_count ?? 0) +
    (artifact.outgoing_relation_count ?? 0);
}

function categoryValue(
  artifact: GkbVisualizationArtifact,
  mode: GraphColorMode,
): string {
  const value = artifact[mode];
  return typeof value === "string" && value.trim() ? value.trim() : NOT_RECORDED;
}

function groupCategories(
  values: string[],
  colors: string[],
  limit = GRAPH_CATEGORY_LIMIT,
  specialColors = {
    notRecorded: DEFAULT_GRAPH_NODE_PALETTE.notRecorded,
    other: DEFAULT_GRAPH_NODE_PALETTE.other,
  },
): { category: (value: string) => string; legend: GraphLegendEntry[] } {
  const counts = new Map<string, number>();
  values.forEach((value) => counts.set(value, (counts.get(value) ?? 0) + 1));
  const hasNull = counts.has(NOT_RECORDED);
  const ranked = [...counts.entries()]
    .filter(([value]) => value !== NOT_RECORDED)
    .sort((left, right) => right[1] - left[1] || left[0].localeCompare(right[0]));
  const availableNamedSlots = Math.max(0, limit - (hasNull ? 1 : 0));
  const needsOther = ranked.length > availableNamedSlots;
  const namedLimit = Math.max(0, availableNamedSlots - (needsOther ? 1 : 0));
  const kept = new Set(ranked.slice(0, namedLimit).map(([value]) => value));
  const category = (value: string) =>
    value === NOT_RECORDED ? NOT_RECORDED : kept.has(value) ? value : OTHER;
  const grouped = new Map<string, number>();
  values.forEach((value) => {
    const key = category(value);
    grouped.set(key, (grouped.get(key) ?? 0) + 1);
  });
  const ordered = [
    ...ranked.map(([value]) => value).filter((value) => kept.has(value)),
    ...(hasNull ? [NOT_RECORDED] : []),
    ...(grouped.has(OTHER) ? [OTHER] : []),
  ];
  return {
    category,
    legend: ordered.map((key, index) => ({
      key,
      label: key,
      color: key === NOT_RECORDED
        ? specialColors.notRecorded
        : key === OTHER
          ? specialColors.other
          : colors[index % colors.length],
      count: grouped.get(key) ?? 0,
    })),
  };
}

function colorMap(legend: GraphLegendEntry[]): Map<string, string> {
  return new Map(legend.map((entry) => [entry.key, entry.color]));
}

function deterministicSeed(ids: string[]): Record<string, { x: number; y: number }> {
  const sorted = [...ids].sort();
  return Object.fromEntries(sorted.map((id, index) => {
    const angle = (index / Math.max(1, sorted.length)) * Math.PI * 2;
    const hash = stableHash(id);
    const radius = 5 + ((hash >>> 8) % 1000) / 1000;
    return [id, {
      x: Math.cos(angle) * radius + ((hash % 101) - 50) / 1000,
      y: Math.sin(angle) * radius + (((hash >>> 12) % 101) - 50) / 1000,
    }];
  }));
}

function sortedRelations(relations: GkbVisualizationRelation[]) {
  return relations.map((relation, originalIndex) => ({ relation, originalIndex }))
    .sort((left, right) =>
      left.relation.source_artifact_id.localeCompare(right.relation.source_artifact_id) ||
      left.relation.target_artifact_id.localeCompare(right.relation.target_artifact_id) ||
      left.relation.relation_type.localeCompare(right.relation.relation_type) ||
      left.relation.confidence - right.relation.confidence ||
      left.originalIndex - right.originalIndex,
    );
}

export function buildGkbGraphModel(
  data: GkbVisualizationResponse,
  colorMode: GraphColorMode,
  nodePalette = DEFAULT_GRAPH_NODE_PALETTE,
): GraphModel {
  const artifacts = [...data.artifacts].sort((left, right) =>
    left.artifact_id.localeCompare(right.artifact_id));
  const loadedIds = new Set(artifacts.map((artifact) => artifact.artifact_id));
  const stubs = [...new Set(data.relations
    .filter((relation) => !relation.target_loaded && !loadedIds.has(relation.target_artifact_id))
    .map((relation) => relation.target_artifact_id))].sort();
  const positions = deterministicSeed([...loadedIds, ...stubs]);
  const rawCategories = artifacts.map((artifact) => categoryValue(artifact, colorMode));
  const nodeGroups = groupCategories(rawCategories, nodePalette.categories, GRAPH_CATEGORY_LIMIT, nodePalette);
  const nodeColors = colorMap(nodeGroups.legend);
  const edgeGroups = groupCategories(data.relations.map((relation) => relation.relation_type), EDGE_COLORS);
  const edgeColors = colorMap(edgeGroups.legend);
  const graph: GkbGraph = new MultiDirectedGraph({ allowSelfLoops: true });
  const completeDegree = data.capabilities.incoming_counts && data.capabilities.complete_hub_ranking;
  const ranked = [...artifacts].sort((left, right) =>
    persistedDegree(right) - persistedDegree(left) ||
    left.artifact_id.localeCompare(right.artifact_id));
  const topHubIds = new Set(ranked.slice(0, GRAPH_HUB_LABEL_COUNT).map((artifact) => artifact.artifact_id));

  artifacts.forEach((artifact) => {
    const rawCategory = categoryValue(artifact, colorMode);
    const category = nodeGroups.category(rawCategory);
    graph.addNode(artifact.artifact_id, {
      ...positions[artifact.artifact_id],
      label: artifactLabel(artifact),
      size: completeDegree ? 7 + Math.min(16, Math.sqrt(persistedDegree(artifact)) * 3) : 11,
      color: nodeColors.get(category) ?? nodePalette.categories[0],
      type: "circle",
      artifactId: artifact.artifact_id,
      loaded: true,
      degree: persistedDegree(artifact),
      category,
      forceLabel: topHubIds.has(artifact.artifact_id),
      hidden: false,
      zIndex: topHubIds.has(artifact.artifact_id) ? 2 : 1,
    });
  });
  stubs.forEach((id) => graph.addNode(id, {
    ...positions[id],
    label: `Missing target: ${id}`,
    size: 7,
    color: nodePalette.missing,
    type: "square",
    artifactId: id,
    loaded: false,
    degree: 0,
    category: "Missing target",
    forceLabel: false,
    hidden: false,
    zIndex: 0,
  }));

  const relationByEdge = new Map<string, GkbVisualizationRelation>();
  sortedRelations(data.relations).forEach(({ relation }, index) => {
    if (!graph.hasNode(relation.source_artifact_id) || !graph.hasNode(relation.target_artifact_id)) return;
    const key = `relation:${String(index).padStart(4, "0")}:${relation.source_artifact_id}:${relation.relation_type}:${relation.target_artifact_id}`;
    const category = edgeGroups.category(relation.relation_type);
    graph.addDirectedEdgeWithKey(key, relation.source_artifact_id, relation.target_artifact_id, {
      label: relation.relation_type,
      relationType: relation.relation_type,
      confidence: relation.confidence,
      sourceArtifactId: relation.source_artifact_id,
      targetArtifactId: relation.target_artifact_id,
      color: edgeColors.get(category) ?? EDGE_COLORS[0],
      size: 1.5,
      type: "curve",
      hidden: relation.source_artifact_id === relation.target_artifact_id,
      forceLabel: false,
    });
    relationByEdge.set(key, relation);
  });
  const pairEdges = new Map<string, string[]>();
  graph.forEachEdge((edge, _attributes, source, target) => {
    if (source === target) return;
    const pair = source < target ? `${source}\u0000${target}` : `${target}\u0000${source}`;
    const keys = pairEdges.get(pair) ?? [];
    keys.push(edge);
    pairEdges.set(pair, keys);
  });
  pairEdges.forEach((edges) => {
    const directed = new Map<string, string[]>();
    edges.sort().forEach((edge) => {
      const direction = `${graph.source(edge)}\u0000${graph.target(edge)}`;
      const group = directed.get(direction) ?? [];
      group.push(edge);
      directed.set(direction, group);
    });
    directed.forEach((group) => group.forEach((edge, index) => {
      // The curve normal reverses with edge direction. Keeping curvature positive
      // puts reciprocal arrows on opposite physical sides while separating parallel arrows.
      graph.setEdgeAttribute(edge, "curvature", 0.12 + index * 0.18);
    }));
  });
  if (graph.order > 1) {
    forceAtlas2.assign(graph, {
      iterations: GRAPH_LAYOUT_ITERATIONS,
      settings: GRAPH_LAYOUT_SETTINGS,
      getEdgeWeight: null,
    });
  }
  return { graph, nodeLegend: nodeGroups.legend, edgeLegend: edgeGroups.legend, relationByEdge, topHubIds };
}

export function applyGraphColors(
  model: GraphModel,
  data: GkbVisualizationResponse,
  colorMode: GraphColorMode,
  nodePalette = DEFAULT_GRAPH_NODE_PALETTE,
): GraphLegendEntry[] {
  const byId = new Map(data.artifacts.map((artifact) => [artifact.artifact_id, artifact]));
  const values = data.artifacts.map((artifact) => categoryValue(artifact, colorMode));
  const groups = groupCategories(values, nodePalette.categories, GRAPH_CATEGORY_LIMIT, nodePalette);
  const colors = colorMap(groups.legend);
  model.graph.forEachNode((node, attributes) => {
    if (!attributes.loaded) {
      model.graph.setNodeAttribute(node, "color", nodePalette.missing);
      return;
    }
    const artifact = byId.get(node);
    if (!artifact) return;
    const category = groups.category(categoryValue(artifact, colorMode));
    model.graph.mergeNodeAttributes(node, {
      category,
      color: colors.get(category) ?? nodePalette.categories[0],
    });
  });
  return groups.legend;
}

function themeHsl(token: string, fallback: [number, number, number]) {
  const values = token.match(/-?\d+(?:\.\d+)?/g)?.map(Number) ?? [];
  if (values.length < 3 || values.slice(0, 3).some((value) => !Number.isFinite(value))) {
    return { h: fallback[0], s: fallback[1], l: fallback[2] };
  }
  return { h: values[0], s: values[1], l: values[2] };
}

function hslHex(h: number, s: number, l: number, alpha: number) {
  const hue = ((h % 360) + 360) % 360;
  const saturation = Math.max(0, Math.min(100, s)) / 100;
  const lightness = Math.max(0, Math.min(100, l)) / 100;
  const chroma = (1 - Math.abs(2 * lightness - 1)) * saturation;
  const component = chroma * (1 - Math.abs((hue / 60) % 2 - 1));
  const offset = lightness - chroma / 2;
  const [red, green, blue] = hue < 60 ? [chroma, component, 0]
    : hue < 120 ? [component, chroma, 0]
      : hue < 180 ? [0, chroma, component]
        : hue < 240 ? [0, component, chroma]
          : hue < 300 ? [component, 0, chroma]
            : [chroma, 0, component];
  const channel = (value: number) => Math.round((value + offset) * 255)
    .toString(16).padStart(2, "0");
  const alphaHex = Math.round(Math.max(0, Math.min(1, alpha)) * 255)
    .toString(16).padStart(2, "0");
  return `#${channel(red)}${channel(green)}${channel(blue)}${alphaHex}`;
}

export function graphNodePaletteFromTheme(
  primaryToken: string,
  mutedForegroundToken: string,
  accentForegroundToken: string,
  dark: boolean,
): GraphNodePalette {
  const primary = themeHsl(primaryToken, dark ? [83, 100, 36] : [222, 47, 28]);
  const muted = themeHsl(mutedForegroundToken, dark ? [0, 0, 63] : [215, 16, 47]);
  const accent = themeHsl(accentForegroundToken, dark ? [83, 100, 45] : [222, 47, 24]);
  const hueOffsets = [-18, -11, -4, 3, 10, 17, 24, 31];
  const lightness = dark
    ? [42, 48, 54, 60, 45, 51, 57, 63]
    : [28, 34, 40, 46, 31, 37, 43, 49];
  return {
    categories: hueOffsets.map((offset, index) => hslHex(
      primary.h + offset,
      Math.max(42, Math.min(92, primary.s - (index % 3) * 8)),
      lightness[index],
      0.8,
    )),
    notRecorded: hslHex(muted.h, muted.s, muted.l, 0.7),
    other: hslHex(accent.h, accent.s, accent.l, 0.8),
    missing: hslHex(muted.h, muted.s, muted.l, 0.62),
  };
}

// Ten compact layouts at most. Account changes discard labels and mutable models.
const layouts = new Map<string, ReturnType<typeof buildGkbGraphModel>>();
if (typeof window !== "undefined") window.addEventListener("geonemo-gkb-reset", () => layouts.clear());

export function cachedGkbGraphModel(data: GkbVisualizationResponse, reset = false) {
  const key = JSON.stringify([data.artifacts, data.relations]);
  const prior = layouts.get(key);
  if (prior && !reset) { layouts.delete(key); layouts.set(key, prior); return prior; }
  const model = buildGkbGraphModel(data, "document_type");
  layouts.set(key, model);
  while (layouts.size > 10) layouts.delete(layouts.keys().next().value!);
  return model;
}

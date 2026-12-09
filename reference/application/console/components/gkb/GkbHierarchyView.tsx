// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import { useLocale } from "@/components/locale-provider";
import { useMemo, useRef, useState } from "react";
import { ChevronDown, ChevronRight, ExternalLink, File, Folder, Package } from "lucide-react";
import type { GkbVisualizationArtifact, GkbVisualizationResponse } from "@/lib/types";
import { Badge } from "@/components/ui/badge";
import { Input } from "@/components/ui/input";
import { Select } from "@/components/ui/select";
import { artifactHref, artifactLabel } from "./visualization-utils";

type HierarchyMode = "storage" | "provenance";
type TreeNode = {
  id: string;
  label: string;
  type: "root" | "group" | "artifact";
  artifact?: GkbVisualizationArtifact;
  children: TreeNode[];
};
type VisibleNode = TreeNode & {
  depth: number;
  expanded: boolean;
  count: number;
  parentId: string | null;
  posInSet: number;
  setSize: number;
};

const missing = (label: string) => `${label} not recorded`;
const nodeId = (mode: HierarchyMode, path: string[]) =>
  `${mode}:${path.map((segment) => encodeURIComponent(segment)).join("/")}`;

function artifactNode(
  mode: HierarchyMode,
  path: string[],
  artifact: GkbVisualizationArtifact,
  label = artifactLabel(artifact),
): TreeNode {
  return {
    id: nodeId(mode, [...path, `artifact:${artifact.artifact_id}`]),
    label,
    type: "artifact",
    artifact,
    children: [],
  };
}

function insert(
  root: TreeNode,
  mode: HierarchyMode,
  labels: string[],
  artifact: GkbVisualizationArtifact,
  leafLabel?: string,
) {
  let parent = root;
  const path = [root.label];
  labels.forEach((label) => {
    path.push(label);
    let child = parent.children.find((candidate) => candidate.label === label && candidate.type === "group");
    if (!child) {
      child = {
        id: nodeId(mode, [...path.slice(0, -1), `group:${label}`]),
        label,
        type: "group",
        children: [],
      };
      parent.children.push(child);
    }
    parent = child;
  });
  parent.children.push(artifactNode(mode, path, artifact, leafLabel));
}

export function buildHierarchy(
  artifacts: GkbVisualizationArtifact[],
  mode: HierarchyMode,
): TreeNode {
  const root: TreeNode = {
    id: `${mode}-root`,
    label: mode === "storage" ? "Repository-relative storage" : "Artifact provenance",
    type: "root",
    children: [],
  };
  artifacts.forEach((artifact) => {
    if (mode === "storage") {
      const segments = artifact.locator.segments;
      if (artifact.locator.kind === "loose_file" && segments.length) {
        const filename = segments.at(-1)!;
        const title = artifactLabel(artifact);
        insert(
          root,
          mode,
          segments.slice(0, -1),
          artifact,
          filename === title ? filename : `${filename} — ${title}`,
        );
      } else if (artifact.locator.kind === "pack_range" && segments.length) {
        const offset = artifact.locator.offset;
        const end =
          offset != null && artifact.locator.length != null
            ? offset + artifact.locator.length
            : null;
        const range =
          offset == null ? "Pack range" : `Range ${offset}${end == null ? "" : `–${end}`}`;
        insert(root, mode, segments, artifact, `${range} — ${artifactLabel(artifact)}`);
      } else {
        insert(root, mode, ["Unknown locator"], artifact);
      }
    } else {
      insert(
        root,
        mode,
        [
          `Producer: ${artifact.producer || missing("producer")}`,
          `Agent: ${artifact.agent || missing("agent")}`,
          `Run: ${artifact.run || missing("run")}`,
        ],
        artifact,
      );
    }
  });
  const sort = (node: TreeNode) => {
    node.children.sort(
      (left, right) =>
        Number(left.type === "artifact") - Number(right.type === "artifact") ||
        left.label.localeCompare(right.label) ||
        left.id.localeCompare(right.id),
    );
    node.children.forEach(sort);
  };
  sort(root);
  return root;
}

function descendantCount(node: TreeNode): number {
  return node.type === "artifact"
    ? 1
    : node.children.reduce((total, child) => total + descendantCount(child), 0);
}

function matchingIds(root: TreeNode, query: string) {
  const matches = new Set<string>();
  if (!query.trim()) return matches;
  const needle = query.trim().toLocaleLowerCase();
  const visit = (node: TreeNode): boolean => {
    const childMatch = node.children.map(visit).some(Boolean);
    const ownMatch =
      node.label.toLocaleLowerCase().includes(needle) ||
      Boolean(node.artifact?.artifact_id.toLocaleLowerCase().includes(needle));
    if (ownMatch || childMatch) matches.add(node.id);
    return ownMatch || childMatch;
  };
  visit(root);
  return matches;
}

function flatten(
  root: TreeNode,
  expanded: Set<string>,
  queryMatches: Set<string>,
  searching: boolean,
): VisibleNode[] {
  const visible: VisibleNode[] = [];
  const visit = (
    node: TreeNode,
    depth: number,
    parentId: string | null,
    posInSet: number,
    setSize: number,
  ) => {
    if (searching && !queryMatches.has(node.id)) return;
    const isExpanded = searching || expanded.has(node.id);
    visible.push({
      ...node,
      depth,
      expanded: isExpanded,
      count: descendantCount(node),
      parentId,
      posInSet,
      setSize,
    });
    if (isExpanded) {
      const children = searching
        ? node.children.filter((child) => queryMatches.has(child.id))
        : node.children;
      children.forEach((child, index) =>
        visit(child, depth + 1, node.id, index + 1, children.length),
      );
    }
  };
  visit(root, 1, null, 1, 1);
  return visible;
}

function expandableIds(root: TreeNode) {
  const ids = new Set<string>();
  const visit = (node: TreeNode) => {
    if (node.children.length) ids.add(node.id);
    node.children.forEach(visit);
  };
  visit(root);
  return ids;
}

export function GkbHierarchyView({ data }: { data: GkbVisualizationResponse }) {
  const { t } = useLocale();
  const [mode, setMode] = useState<HierarchyMode>("storage");
  const [query, setQuery] = useState("");
  const [expandedByMode, setExpandedByMode] = useState<Record<HierarchyMode, Set<string>>>({
    storage: new Set(["storage-root"]),
    provenance: new Set(["provenance-root"]),
  });
  const [focusedId, setFocusedId] = useState<string | null>(null);
  const treeRef = useRef<HTMLDivElement>(null);
  const root = useMemo(() => buildHierarchy(data.artifacts, mode), [data.artifacts, mode]);
  const matches = useMemo(() => matchingIds(root, query), [query, root]);
  const visible = useMemo(
    () => flatten(root, expandedByMode[mode], matches, Boolean(query.trim())),
    [expandedByMode, matches, mode, query, root],
  );
  const activeId =
    visible.some((node) => node.id === focusedId) ? focusedId : visible[0]?.id ?? null;

  const toggle = (id: string) =>
    setExpandedByMode((current) => {
      const next = new Set(current[mode]);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return { ...current, [mode]: next };
    });

  const focusNode = (index: number) => {
    const target = visible[Math.max(0, Math.min(visible.length - 1, index))];
    if (!target) return;
    setFocusedId(target.id);
    requestAnimationFrame(() => {
      treeRef.current
        ?.querySelector<HTMLElement>(`[data-tree-id="${target.id}"]`)
        ?.focus();
    });
  };

  return (
    <section aria-labelledby="hierarchy-heading" className="space-y-4">
      <div>
        <h2 id="hierarchy-heading" className="text-lg font-semibold">{t("Artifact hierarchy")}</h2>
        <p className="text-sm text-muted-foreground">
          {t("Storage is a sanitized logical repository path. Provenance keeps Producer, Agent, and Run as separate recorded identities.")}
        </p>
      </div>
      <div className="flex flex-wrap gap-3 rounded-lg border border-border p-3">
        <label className="space-y-1 text-xs">
          <span>{t("Hierarchy")}</span>
          <Select
            value={mode}
            onChange={(event) => {
              setMode(event.target.value as HierarchyMode);
              setFocusedId(null);
            }}
          >
            <option value="storage">{t("Storage")}</option>
            <option value="provenance">{t("Provenance")}</option>
          </Select>
        </label>
        <label className="min-w-[16rem] flex-1 space-y-1 text-xs">
          <span>{t("Search this loaded tree")}</span>
          <Input value={query} onChange={(event) => setQuery(event.target.value)} placeholder={t("Folder, producer, agent, run, or artifact")} />
        </label>
        <div className="flex items-end gap-2">
          <button
            type="button"
            className="h-9 rounded-md border border-border px-3 text-xs hover:bg-muted focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
            onClick={() =>
              setExpandedByMode((current) => ({
                ...current,
                [mode]: expandableIds(root),
              }))
            }
          >
            {t("Expand all")}
          </button>
          <button
            type="button"
            className="h-9 rounded-md border border-border px-3 text-xs hover:bg-muted focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
            onClick={() =>
              setExpandedByMode((current) => ({
                ...current,
                [mode]: new Set<string>(),
              }))
            }
          >
            {t("Collapse all")}
          </button>
        </div>
      </div>
      {!data.capabilities[mode === "storage" ? "storage_hierarchy" : "provenance_hierarchy"] ? (
        <p className="rounded-lg border border-border p-8 text-center text-sm text-muted-foreground">
          {t("This hierarchy is unavailable for the current access path.")}
        </p>
      ) : visible.length ? (
        <div
          ref={treeRef}
          role="tree"
          aria-label={t("{p1} hierarchy for loaded GKB artifacts", { p1: mode === "storage" ? "Storage" : "Provenance" })}
          className="max-h-[38rem] overflow-auto rounded-lg border border-border p-2"
        >
          {visible.map((node, index) => {
            const expandable = node.children.length > 0;
            const isPack = node.artifact?.locator.kind === "pack_range";
            return (
              <div
                key={node.id}
                role="treeitem"
                aria-level={node.depth}
                aria-expanded={expandable ? node.expanded : undefined}
                aria-selected={node.id === activeId}
                aria-setsize={node.setSize}
                aria-posinset={node.posInSet}
                tabIndex={node.id === activeId ? 0 : -1}
                data-tree-id={node.id}
                className="flex min-h-9 items-center gap-2 rounded px-2 text-sm outline-none hover:bg-muted focus-visible:ring-2 focus-visible:ring-ring"
                style={{ paddingLeft: `${Math.min(node.depth - 1, 10) * 1.25 + 0.5}rem` }}
                onFocus={() => setFocusedId(node.id)}
                onClick={() => expandable && toggle(node.id)}
                onKeyDown={(event) => {
                  if (event.key === "ArrowDown") {
                    event.preventDefault();
                    focusNode(index + 1);
                  } else if (event.key === "ArrowUp") {
                    event.preventDefault();
                    focusNode(index - 1);
                  } else if (event.key === "Home") {
                    event.preventDefault();
                    focusNode(0);
                  } else if (event.key === "End") {
                    event.preventDefault();
                    focusNode(visible.length - 1);
                  } else if (event.key === "ArrowRight" && expandable) {
                    event.preventDefault();
                    if (!node.expanded) toggle(node.id);
                    else {
                      const childIndex = visible.findIndex(
                        (candidate) => candidate.parentId === node.id,
                      );
                      if (childIndex >= 0) focusNode(childIndex);
                    }
                  } else if (event.key === "ArrowLeft") {
                    if (expandable && node.expanded && !query.trim()) {
                      event.preventDefault();
                      toggle(node.id);
                    } else if (node.parentId) {
                      event.preventDefault();
                      const parentIndex = visible.findIndex(
                        (candidate) => candidate.id === node.parentId,
                      );
                      if (parentIndex >= 0) focusNode(parentIndex);
                    }
                  } else if ((event.key === "Enter" || event.key === " ") && expandable) {
                    event.preventDefault();
                    toggle(node.id);
                  } else if (
                    (event.key === "Enter" || event.key === " ") &&
                    node.artifact
                  ) {
                    event.preventDefault();
                    event.currentTarget
                      .querySelector<HTMLAnchorElement>("a[data-artifact-link]")
                      ?.click();
                  }
                }}
              >
                {expandable ? (
                  node.expanded ? <ChevronDown className="h-4 w-4 shrink-0" /> : <ChevronRight className="h-4 w-4 shrink-0" />
                ) : isPack ? (
                  <Package className="h-4 w-4 shrink-0" />
                ) : (
                  <File className="h-4 w-4 shrink-0" />
                )}
                {node.type !== "artifact" && <Folder className="h-4 w-4 shrink-0 text-muted-foreground" />}
                {node.artifact ? (
                  <a
                    href={artifactHref(node.artifact.artifact_id)}
                    target="_blank"
                    rel="noopener noreferrer"
                    tabIndex={-1}
                    data-artifact-link
                    className="min-w-0 truncate text-primary hover:underline"
                    onClick={(event) => event.stopPropagation()}
                  >
                    {node.label} <ExternalLink className="inline h-3 w-3" />
                  </a>
                ) : (
                  <span className="min-w-0 truncate">{node.label}</span>
                )}
                {node.type !== "artifact" && <Badge className="ml-auto shrink-0">{t("{p1} artifacts", { p1: node.count })}</Badge>}
                {node.artifact?.locator.kind === "pack_range" && <Badge className="ml-auto shrink-0">{t("pack range")}</Badge>}
                {node.artifact?.locator.kind === "loose_file" && <Badge className="ml-auto shrink-0">{t("loose file")}</Badge>}
              </div>
            );
          })}
        </div>
      ) : (
        <p className="rounded-lg border border-border p-8 text-center text-sm text-muted-foreground">
          {t("No hierarchy entries match this search.")}
        </p>
      )}
    </section>
  );
}

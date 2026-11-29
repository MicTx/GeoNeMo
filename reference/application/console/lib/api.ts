// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import createClient from "openapi-fetch";
import type { components, paths } from "./generated/schema";
import type {
  GkbActivityResponse,
  GkbArtifactDetail,
  GkbArtifactSummary,
  GkbCatalogQuery,
  GkbCatalogResponse,
  GkbNode,
  GkbProject,
  GkbVisualizationArtifact,
  GkbVisualizationResponse,
  KnowledgeHit,
} from "./types";

export type ApiError = { detail?: string };

export class ServiceApiError extends Error {
  constructor(message: string, readonly status: number) {
    super(message);
    this.name = "ServiceApiError";
  }
}

export function generatedClient(projectId = "default") {
  return createClient<paths>({
    baseUrl: "/api/services",
    headers: { "X-GeoNemo-Project-ID": projectId },
  });
}

export async function api<T>(
  path: string,
  init: RequestInit = {},
  projectId = "default",
  observeResponse?: (response: Response) => void,
): Promise<T> {
  const headers = new Headers(init.headers);
  headers.set("X-GeoNemo-Project-ID", projectId);
  if (init.body && !headers.has("Content-Type")) headers.set("Content-Type", "application/json");
  const response = await fetch(`/api/services${path}`, { ...init, headers, cache: "no-store" });
  observeResponse?.(response);
  if (!response.ok) {
    const body = (await response.json().catch(() => ({}))) as ApiError;
    const detail = body.detail as unknown;
    const message = typeof detail === "string" ? detail : detail && typeof detail === "object" && "message" in detail && typeof detail.message === "string" ? detail.message : `Service request failed (${response.status})`;
    throw new ServiceApiError(message, response.status);
  }
  return response.json() as Promise<T>;
}

export async function idempotencyKey(scope: string, payload: string): Promise<string> {
  const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(payload));
  const fingerprint = Array.from(new Uint8Array(digest), value => value.toString(16).padStart(2, "0")).join("");
  return `${scope}:${fingerprint}`;
}

const ULID_ALPHABET = "0123456789ABCDEFGHJKMNPQRSTVWXYZ";
export function newArtifactId(now = Date.now()): string {
  let timestamp = now;
  let encoded = "";
  for (let index = 0; index < 10; index += 1) {
    encoded = ULID_ALPHABET[timestamp % 32] + encoded;
    timestamp = Math.floor(timestamp / 32);
  }
  const random = crypto.getRandomValues(new Uint8Array(16));
  for (const value of random) encoded += ULID_ALPHABET[value % 32];
  return `gkb_${encoded.slice(0, 26)}`;
}

type ServiceSearch = { hits: KnowledgeHit[]; next_cursor?: string | null; previous_cursor?: string | null; complete?: boolean; total: number; access_path: string };

export type GkbContributionReceipt = {
  artifact_id: string;
  artifact_uri: string;
  content_hash: string;
  durability: string;
  projection_state: string;
  event_sequence: number;
  duplicate: boolean;
  warnings: string[];
};

function record(value: unknown): Record<string, unknown> {
  return value && typeof value === "object" && !Array.isArray(value) ? value as Record<string, unknown> : {};
}

function text(value: unknown, fallback = ""): string {
  return typeof value === "string" ? value : fallback;
}

function strings(value: unknown): string[] {
  return Array.isArray(value) ? value.filter((item): item is string => typeof item === "string") : [];
}

function geometryBoxes(geometry: unknown): Array<[number, number, number, number]> {
  const coordinates = record(geometry).coordinates;
  const points: Array<[number, number]> = [];
  const visit = (value: unknown) => {
    if (Array.isArray(value) && value.length >= 2 && typeof value[0] === "number" && typeof value[1] === "number" && Number.isFinite(value[0]) && Number.isFinite(value[1])) points.push([value[0], value[1]]);
    else if (Array.isArray(value)) value.forEach(visit);
  };
  visit(coordinates);
  if (!points.length) return [];
  const longitudes = points.map(([longitude]) => longitude);
  const latitudes = points.map(([, latitude]) => latitude);
  return [[Math.min(...longitudes), Math.min(...latitudes), Math.max(...longitudes), Math.max(...latitudes)]];
}

function visualizationArtifact(node: GkbNode, hit?: KnowledgeHit): GkbVisualizationArtifact {
  const metadata = hit?.metadata ?? {};
  const source = record(metadata.source);
  const run = record(metadata.run);
  const validTime = record(metadata.valid_time);
  const boxes = geometryBoxes(node.geometry ?? metadata.geometry);
  return { artifact_id: node.id, project_id: node.project_id ?? text(metadata.project_id, "default"), title: text(metadata.title, node.label), summary: text(metadata.summary), kind: text(metadata.kind, node.kind), document_type: text(metadata.document_type, node.kind), producer: text(source.name) || null, agent: text(run.agent_id) || null, run: text(run.run_id) || null, confidence: typeof metadata.confidence === "number" ? metadata.confidence : 0, review_state: text(metadata.review_state, "unreviewed"), lifecycle_state: "current", locator: { kind: "unknown", segments: [] }, created_at: node.occurred_at ?? (text(metadata.created_at) || null), committed_at: text(metadata.committed_at) || null, valid_time: { from: text(validTime.from) || null, to: text(validTime.to) || null }, geometry_bounds: boxes.length ? { boxes, crosses_antimeridian: false } : null, incoming_relation_count: null, outgoing_relation_count: null };
}

export const gkbApi = {
  async projects() {
    return api<{ items: GkbProject[] }>("/v1/gkb/projects");
  },
  async search(query: GkbCatalogQuery, signal?: AbortSignal, route = "catalog-page"): Promise<GkbCatalogResponse> {
    const response = await api<components["schemas"]["GkbBrowsePage"]>(`/v1/gkb/${route}`, {
      method: "POST", signal, body: JSON.stringify(query),
    }, query.project_id || "default");
    return {
      rows: response.rows.map(row => ({
        ...row, source: { name: row.producer, name_truncated: row.producer_truncated,
          version: row.source_version ?? null, version_truncated: row.source_version_truncated },
        latest_activity: null, lifecycle_state: "unknown", committed_at: row.committed_at ?? null,
        review_state: "unavailable", valid_time: { from: row.valid_from ?? null, to: row.valid_to ?? null },
        has_geometry: Boolean(row.geometry_bounds), evidence_count: row.evidence_count ?? 0,
        outgoing_relation_count: row.outgoing_relation_count ?? 0, incoming_relation_count: 0, review_count: 0,
        tag_preview: row.tags ?? [], tag_count: row.tag_count ?? 0,
        place_preview: row.places ?? [], place_count: row.place_count ?? 0,
      })),
      next_cursor: response.next_cursor ?? null, previous_cursor: response.previous_cursor ?? null,
      access_path: response.access_path, warnings: response.warnings ?? [],
      freshness: response.freshness,
      capabilities: { complete: response.freshness.complete ?? false, pagination: true,
        supported_filters: ["text", "artifact_id", "project_id", "created_from", "created_to", "bbox", "when_from", "when_to"],
        supported_sorts: ["auto", "project_created_desc", "relevance", "created_desc", "created_asc"],
        relations: false, reviews: false, diagnostics: false },
    };
  },
  async visualization(projectId: string, hits: KnowledgeHit[] = []): Promise<GkbVisualizationResponse> {
    const response = await api<{ nodes: GkbNode[]; edges: Array<{source:string;target:string;relation:string}> }>(`/v1/gkb/projects/${encodeURIComponent(projectId)}/visualization`, {}, projectId);
    const byId = new Map(hits.map((hit) => [hit.artifact_id, hit]));
    return { artifacts: response.nodes.map((node) => visualizationArtifact(node, byId.get(node.id))), relations: response.edges.map((edge) => ({ source_artifact_id: edge.source, target_artifact_id: edge.target, relation_type: edge.relation, confidence: 1, target_loaded: response.nodes.some((node) => node.id === edge.target), target_title: response.nodes.find((node) => node.id === edge.target)?.label ?? null })), access_path: "filesystem_fallback", complete: response.nodes.length < 500, capabilities: { incoming_counts: false, complete_hub_ranking: false, relations: true, storage_hierarchy: false, provenance_hierarchy: true, timeline: true, map: true }, warnings: [], selected_count: response.nodes.length, truncated: { artifacts: response.nodes.length >= 500, relations: false, payload: false } };
  },
  async artifact(artifactId: string, signal?: AbortSignal): Promise<GkbArtifactDetail> {
    const response = await api<{artifact_id:string;artifact_uri:string;markdown:string;content_hash:string;schema_version:string;metadata:Record<string,unknown>}>(`/v1/gkb/artifacts/${encodeURIComponent(artifactId)}`, { signal });
    const relations = Array.isArray(response.metadata.relations) ? response.metadata.relations.map(record) : [];
    const createdAt = text(response.metadata.created_at) || null;
    const outgoing = relations.map((relation) => {
      const target = text(relation.target_artifact_id) || text(relation.target);
      return { target_artifact_id: target, target_artifact_title: null, relation_type: text(relation.relation) || text(relation.type, "related"), confidence: typeof relation.confidence === "number" ? relation.confidence : 1, href: `/gkb/${encodeURIComponent(target)}`, available: Boolean(target) };
    });
    return { artifact_id: response.artifact_id, canonical_markdown: response.markdown, metadata: response.metadata, schema_version: response.schema_version, content_hash: response.content_hash, physical_locator_kind: "unknown", sections: parseCanonicalSections(response.markdown), catalog_status: null, committed_at: text(response.metadata.committed_at) || createdAt, review_state: text(response.metadata.review_state, "unreviewed"), outgoing_relations: outgoing, activity: { items: [], next_cursor: null, counts: { relations: outgoing.length, reviews: 0, total: outgoing.length } }, latest_activity: createdAt ? { at: createdAt, kind: "created", related_artifact_id: null } : null, lifecycle_state: "unknown", superseding_artifact_id: null, superseding_artifact_available: null, references: [], capabilities: { canonical: true, outgoing_relations: true, references: false, incoming_relations: false, reviews: false, latest_activity: Boolean(createdAt), currentness: false, diagnostics: false }, warnings: [] };
  },
  async contribute(draft: Record<string, unknown>, key: string): Promise<GkbContributionReceipt> {
    return api<GkbContributionReceipt>("/v1/gkb/artifacts", { method: "POST", headers: { "Idempotency-Key": key }, body: JSON.stringify({ draft }) }, text(draft.project_id, "default"));
  },
};

export function parseCanonicalSections(markdown: string): { finding: string; evidence: string; limitations: string } {
  const sections = { finding: "", evidence: "", limitations: "" };
  const lines = markdown.replace(/\r\n?/g, "\n").split("\n");
  let active: keyof typeof sections | null = null;
  const collected: Record<keyof typeof sections, string[]> = { finding: [], evidence: [], limitations: [] };
  for (const line of lines) {
    if (line === "## Finding") active = "finding";
    else if (line === "## Evidence") active = "evidence";
    else if (line === "## Limitations") active = "limitations";
    else if (/^##\s/.test(line)) active = null;
    else if (active) collected[active].push(line);
  }
  for (const key of Object.keys(sections) as Array<keyof typeof sections>) {
    sections[key] = collected[key].join("\n").trim();
  }
  return sections;
}

export function catalogVisualization(page: GkbCatalogResponse,
  edges?: components["schemas"]["GkbRelationships"]): GkbVisualizationResponse {
  const byId = new Map(page.rows.map(row => [row.artifact_id, row]));
  return {
    artifacts: page.rows.map(row => ({ ...row, producer: row.source.name, agent: row.agent ?? null,
      run: row.run ?? null, geometry_bounds: row.geometry_bounds ?? null,
      locator: {kind: "unknown", segments: []}, incoming_relation_count: null,
    })),
    relations: (edges?.items ?? []).map(edge => ({ ...edge,
      target_loaded: byId.has(edge.target_artifact_id), target_title: byId.get(edge.target_artifact_id)?.title ?? null,
    })),
    access_path: page.access_path, complete: page.capabilities.complete,
    selected_count: page.rows.length, warnings: page.warnings,
    capabilities: {incoming_counts: false, complete_hub_ranking: false, relations: Boolean(edges),
      storage_hierarchy: false, provenance_hierarchy: true, timeline: true, map: true},
    truncated: { artifacts: false,
      relations: edges ? !edges.complete : false, payload: false },
  };
}

export namespace api {
  export const searchGkbArtifacts = (body: GkbCatalogQuery, signal?: AbortSignal) => gkbApi.search(body, signal);

  export const getGkbProjects = async (limit = 200, cursor?: string | null, signal?: AbortSignal): Promise<{ project_ids: string[]; next_cursor: string | null; access_path: "postgres_projection" | "filesystem_fallback"; complete: boolean; warnings: string[] }> => {
    const params = new URLSearchParams({ limit: String(limit) });
    if (cursor) params.set("cursor", cursor);
    const response = await api<components["schemas"]["GkbProjectSummaries"]>(`/v1/gkb/project-summaries?${params}`, { signal });
    return { project_ids: response.items.map(item => item.project_id), next_cursor: response.next_cursor ?? null,
      access_path: response.access_path, complete: response.complete ?? false,
      warnings: response.complete ? [] : ["Project suggestions are partial; enter a project ID directly."] };
  };

  export const getGkbRelationships = (body: {artifact_ids: string[]; project_id?: string | null}, signal?: AbortSignal) =>
    api<components["schemas"]["GkbRelationships"]>("/v1/gkb/relationships", {
      method: "POST", signal, body: JSON.stringify(body),
    }, body.project_id || "default");

  export const searchGkbMap = (query: GkbCatalogQuery, signal?: AbortSignal) => gkbApi.search(query, signal, "map-page");
  export const getGkbTimelineOverview = (query: GkbCatalogQuery & {range_from?: string | null; range_before?: string | null; bucket_count?: number}, signal?: AbortSignal) =>
    api<components["schemas"]["GkbTimelineOverview"]>("/v1/gkb/timeline-overview", {
      method: "POST", signal, body: JSON.stringify({...query, cursor: null}),
    }, query.project_id || "default");

  export const getGkbRelationshipBatches = async (body: {artifact_ids: string[]; project_id?: string | null}, signal?: AbortSignal) => {
    const items: components["schemas"]["GkbRelationship"][] = [];
    const seen = new Set<string>();
    let complete = true;
    for (let i = 0; i < body.artifact_ids.length; i += 100) {
      signal?.throwIfAborted();
      const page = await getGkbRelationships({...body, artifact_ids: body.artifact_ids.slice(i, i + 100)}, signal);
      complete &&= page.complete;
      for (const edge of page.items) {
        const key = JSON.stringify([edge.source_artifact_id, edge.target_artifact_id, edge.relation_type]);
        if (seen.has(key)) continue;
        seen.add(key);
        if (items.length < 500) items.push(edge); else complete = false;
      }
    }
    return {items, complete};
  };

  export const visualizeGkbArtifacts = async (body: Omit<GkbCatalogQuery, "cursor">): Promise<GkbVisualizationResponse> => {
    const page = await searchGkbArtifacts(body);
    const edges = await getGkbRelationships({artifact_ids: page.rows.map(row => row.artifact_id), project_id: body.project_id});
    return catalogVisualization(page, edges);
  };

  export const getGkbArtifact = (artifactId: string, signal?: AbortSignal) => gkbApi.artifact(artifactId, signal);

  export const getGkbArtifactActivity = async (_artifactId: string, _params: { limit?: number; cursor?: string | null } = {}): Promise<GkbActivityResponse> => ({ items: [], next_cursor: null, counts: { relations: 0, reviews: 0, total: 0 } });
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

export type Capability = { name: string; available: boolean; description?: string; routes: string[] };
export type Discovery = { server_version: string; api_version: string; server_identity: string; environment: string; environment_label: string; trusted_network: boolean; endpoints: Record<string, string | null>; capabilities: Capability[] };
export type McpResource = { name: string; title?: string | null; uri: string; description?: string | null; mimeType?: string | null };
export type McpResourceTemplate = { name: string; title?: string | null; uriTemplate: string; description?: string | null; mimeType?: string | null };
export type McpToolAnnotations = { readOnlyHint?: boolean | null; destructiveHint?: boolean | null; idempotentHint?: boolean | null; openWorldHint?: boolean | null };
export type McpTool = { name: string; title?: string | null; description?: string | null; inputSchema: Record<string, unknown>; outputSchema?: Record<string, unknown> | null; annotations?: McpToolAnnotations | null };
export type McpCatalog = { status: string; catalog: { digest: string; skill_count: number; tool_count: number; resource_template_count: number }; resources: McpResource[]; resource_templates: McpResourceTemplate[]; tools: McpTool[] };
export type Health = { status: string; ready?: boolean; observed_at: string; checks: { name: string; state: string; detail: string; latency_ms?: number }[] };
export type ServiceHealthState = "ready" | "degraded" | "failed" | "unknown" | "disabled";
export type StatusWindow = "24h" | "7d" | "30d";
export type StatusProportions = Record<ServiceHealthState, number>;
export type Service = { service_id: string; display_name: string; state: ServiceHealthState; required: boolean; enabled: boolean; observed_at?: string | null; detail: string; latency_ms?: number | null; coverage?: number | null; availability?: number | null; proportions?: Partial<StatusProportions>; logs_service_id?: string | null };
export type Status = { status: ServiceHealthState; generated_at: string; window: StatusWindow; monitor_stale: boolean; last_cycle_at?: string | null; services: Service[] };
export type Incident = { incident_id: string; service_id: string; opened_at: string; detected_at?: string; recovered_at?: string | null; current_state: ServiceHealthState; worst_state: ServiceHealthState; status: string };
export type StatusObservation = { service_id: string; state: ServiceHealthState; observed_at: string; latency_ms: number; detail: string };
export type StatusHistory = { service_id: string; items: StatusObservation[]; window_start: string; window_end: string; coverage: number; availability: number | null; proportions: Partial<StatusProportions>; timeline: Array<{ start: string; end: string; state: ServiceHealthState }>; total: number; limit: number; offset: number };
export type TelemetryItem = { id: string; timestamp: string; severity?: string; component: string; operation: string; message: string; trace_id?: string; span_id?: string; event_type?: string; outcome?: string; service_id?: string; project_id: string; exception_type?: string; causal_chain?: Array<{module?: string; exception_type?: string; message?: string}>; stack_trace?: string; request_id?: string; run_id?: string; session_id?: string; job_id?: string; error_id?: string; attributes?: Record<string, unknown> };
export type PageResult<T> = { items: T[]; total: number; limit: number; offset: number };

export interface ErrorLogSummary {
  id: string;
  timestamp: string;
  severity: "warning" | "error" | "critical";
  component: string;
  operation: string;
  project_id: string;
  request_id: string | null;
  run_id: string | null;
  session_id: string | null;
  service_id: string | null;
  job_id: string | null;
  trace_id: string | null;
  span_id: string | null;
  exception_type: string;
  message: string;
}

export interface ErrorLogDetail extends ErrorLogSummary {
  causal_chain: Array<{ exception_type: string; module: string; message: string }>;
  stack_trace: string;
}

export interface StatusService {
  service_id: string;
  display_name: string;
  container_id: string;
  container_name: string;
  state: ServiceHealthState;
  required: boolean;
  enabled: boolean;
  observed_at: string | null;
  latency_ms: number | null;
  detail: string;
  probe_kind: string;
  logs_service_id: string | null;
  coverage: number;
  availability: number | null;
  proportions: StatusProportions;
}

export interface StatusContainer {
  container_id: string;
  display_name: string;
  state: ServiceHealthState;
  required: boolean;
  services: StatusService[];
}

export interface StatusSummary {
  window: StatusWindow;
  generated_at: string;
  store_available: boolean;
  monitor: { state: ServiceHealthState; last_cycle_at: string | null; stale: boolean };
  environment_state: ServiceHealthState;
  coverage: number;
  availability: number | null;
  proportions: StatusProportions;
  containers: StatusContainer[];
}

export interface StatusIncident {
  incident_id: string;
  service_id: string;
  opened_at: string;
  detected_at: string;
  recovered_at: string | null;
  current_state: ServiceHealthState;
  worst_state: ServiceHealthState;
  status: string;
}

export interface StatusTimelineSegment { start: string; end: string; state: ServiceHealthState }
export interface StatusEvent { id: string; occurred_at: string; event_type: string; severity: string; outcome: string | null; message: string; service_id: string }
export interface StatusServiceHistory {
  service_id: string;
  display_name: string;
  window: StatusWindow;
  generated_at: string;
  coverage: number;
  availability: number | null;
  proportions: StatusProportions;
  timeline: StatusTimelineSegment[];
  incidents: StatusIncident[];
  events: StatusEvent[];
}
export interface StatusIncidentPage { items: StatusIncident[]; limit: number; offset: number; total: number }
export type Collection = { name: string; record_count: number; status: string };
export type CatalogRecord = { id: string; collection: string; source_uri?: string; text?: string; metadata: Record<string, unknown>; geometry?: Record<string, unknown>; acquired_at?: string };
export type CatalogPage = { items: CatalogRecord[]; next_cursor?: string; total: number };
export type KnowledgeHit = { artifact_id: string; artifact_uri: string; markdown: string; metadata: Record<string, unknown>; score: number; relations: Record<string, unknown>[] };
export type GkbProject = { project_id: string; artifact_count: number; latest_activity?: string };
export type GkbNode = { id: string; label: string; kind: string; project_id?: string; geometry?: { type?: string; coordinates?: unknown }; occurred_at?: string };
export type GkbEdge = { source: string; target: string; relation: string };

export interface GkbArtifactHit {
  artifact_id: string;
  markdown: string;
  metadata: Record<string, unknown>;
  score: number;
  access_path: "postgres_projection" | "filesystem_fallback";
  warnings: string[];
  relations: Array<{ target: string; type: string; confidence: number }>;
  physical_locator: {
    kind: "loose_file" | "pack_range";
    uri: string;
    path: string;
    offset?: number;
    length?: number;
  } | null;
}

export type GkbCatalogSort =
  | "auto"
  | "project_created_desc"
  | "relevance"
  | "created_desc"
  | "created_asc";

export interface GkbArtifactSummary {
  agent?: string | null;
  run?: string | null;
  geometry_bounds?: GkbVisualizationArtifact["geometry_bounds"];
  artifact_id: string;
  content_hash: string;
  schema_version: string;
  project_id: string;
  document_type: string;
  kind: string;
  visibility: string;
  confidence: number;
  source: {
    name: string;
    name_truncated: boolean;
    version: string | null;
    version_truncated: boolean;
  };
  review_state: string;
  title: string;
  title_truncated: boolean;
  summary: string;
  summary_truncated: boolean;
  created_at: string;
  committed_at: string | null;
  latest_activity: {
    at: string;
    kind: string;
    related_artifact_id: string | null;
  } | null;
  lifecycle_state: "current" | "superseded" | "unknown";
  valid_time: { from: string | null; to: string | null };
  has_geometry: boolean;
  evidence_count: number;
  incoming_relation_count: number;
  outgoing_relation_count: number;
  review_count: number;
  tag_preview: string[];
  tag_count: number;
  place_preview: string[];
  place_count: number;
  relevance?: number | null;
}

export interface GkbCatalogCapabilities {
  complete: boolean;
  pagination: boolean;
  supported_filters: string[];
  supported_sorts: string[];
  relations: boolean;
  reviews: boolean;
  diagnostics: boolean;
}

export interface GkbCatalogQuery {
  text?: string | null;
  artifact_id?: string | null;
  project_id?: string | null;
  created_from?: string | null;
  created_to?: string | null;
  created_before?: string | null;
  viewport_boxes?: [number, number, number, number][];
  bbox?: [number, number, number, number] | null;
  when_from?: string | null;
  when_to?: string | null;
  sort?: GkbCatalogSort;
  limit?: number;
  cursor?: string | null;
}

export interface GkbCatalogResponse {
  freshness?: { committed?: number | null; indexed?: number | null; complete?: boolean; snapshot: string };
  rows: GkbArtifactSummary[];
  next_cursor: string | null;
  previous_cursor: string | null;
  access_path: "postgres_projection" | "filesystem_fallback";
  capabilities: GkbCatalogCapabilities;
  warnings: string[];
}

export interface GkbVisualizationArtifact {
  artifact_id: string;
  project_id: string;
  title: string;
  summary: string;
  kind: string;
  document_type: string;
  producer: string | null;
  agent: string | null;
  run: string | null;
  confidence: number;
  review_state: string;
  lifecycle_state: "current" | "superseded" | "unknown";
  locator: {
    kind: "loose_file" | "pack_range" | "unknown";
    segments: string[];
    offset?: number | null;
    length?: number | null;
  };
  created_at: string | null;
  committed_at: string | null;
  valid_time: { from: string | null; to: string | null };
  geometry_bounds: {
    boxes: Array<[number, number, number, number]>;
    crosses_antimeridian: boolean;
  } | null;
  incoming_relation_count: number | null;
  outgoing_relation_count: number | null;
}

export interface GkbVisualizationRelation {
  source_artifact_id: string;
  target_artifact_id: string;
  relation_type: string;
  confidence: number;
  target_loaded: boolean;
  target_title: string | null;
}

export interface GkbVisualizationCapabilities {
  incoming_counts: boolean;
  complete_hub_ranking: boolean;
  relations: boolean;
  storage_hierarchy: boolean;
  provenance_hierarchy: boolean;
  timeline: boolean;
  map: boolean;
}

export interface GkbVisualizationResponse {
  artifacts: GkbVisualizationArtifact[];
  relations: GkbVisualizationRelation[];
  access_path: "postgres_projection" | "filesystem_fallback";
  complete: boolean;
  capabilities: GkbVisualizationCapabilities;
  warnings: string[];
  selected_count: number;
  truncated: {
    artifacts: boolean;
    relations: boolean;
    payload: boolean;
  };
}

export interface GkbReferenceDescriptor {
  path: string;
  value: string;
  label?: string | null;
  kind:
    | "artifact"
    | "agent"
    | "run"
    | "deployment"
    | "source"
    | "session"
    | "external"
    | "image";
  href: string;
  external: boolean;
  available: boolean;
}

export interface GkbActivityItem {
  at: string;
  kind: "relation" | "review";
  related_artifact_id: string;
  related_artifact_title?: string | null;
  available: boolean;
  relation_type: string | null;
  confidence: number | null;
  review_state: string | null;
  reviewer: string | null;
}

export interface GkbActivityResponse {
  items: GkbActivityItem[];
  next_cursor: string | null;
  counts: { relations: number; reviews: number; total: number };
}

export interface GkbArtifactDetail {
  artifact_id: string;
  canonical_markdown: string;
  metadata: Record<string, unknown>;
  schema_version: string;
  content_hash: string;
  physical_locator_kind: "loose_file" | "pack_range" | "unknown";
  sections: {
    finding: string;
    evidence: string;
    limitations: string;
  };
  catalog_status: {
    artifact_id: string;
    artifact_uri: string;
    content_hash: string;
    committed_at: string;
    review_state: string;
    commit_sequence: number | null;
    outbox_state: string;
    projections: Array<{
      projection: string;
      version: string;
      status: string;
      indexed_at: string | null;
      error: string | null;
    }>;
    diagnostics: Array<{
      projection: string;
      code: string;
      message: string;
      created_at: string;
    }>;
  } | null;
  committed_at: string | null;
  review_state: string;
  outgoing_relations: Array<{
    target_artifact_id: string;
    target_artifact_title?: string | null;
    relation_type: string;
    confidence: number;
    href: string;
    available: boolean;
  }>;
  activity: GkbActivityResponse;
  latest_activity: {
    at: string;
    kind: string;
    related_artifact_id: string | null;
  } | null;
  lifecycle_state: "current" | "superseded" | "unknown";
  superseding_artifact_id: string | null;
  superseding_artifact_title?: string | null;
  superseding_artifact_available: boolean | null;
  references: GkbReferenceDescriptor[];
  capabilities: {
    canonical: boolean;
    outgoing_relations: boolean;
    references: boolean;
    incoming_relations: boolean;
    reviews: boolean;
    latest_activity: boolean;
    currentness: boolean;
    diagnostics: boolean;
  };
  warnings: string[];
}

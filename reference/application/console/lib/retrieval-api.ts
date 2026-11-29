// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { api } from "./api";
import type { components } from "./generated/schema";

type Schema = components["schemas"];
export type Corpus = Schema["CorpusView"];
export type CorpusPage = Schema["RetrievalCorpusPage"];
export type Source = Schema["ResolvedSource"];
export type SourcePage = Schema["RetrievalSourcePage"];
export type Job = Schema["RetrievalJobView"];
export type JobPage = Schema["RetrievalJobPage"];
export type Artifact = Schema["RetrievalArtifactSummary"];
export type ArtifactPage = Schema["RetrievalArtifactPage"];
export type Original = Schema["RetrievalArtifact"];
export type Result = Schema["RetrievalResult"];
export type Search = Schema["RetrievalSearch"];
export type Maintenance = Schema["MaintenanceView"];
export type MaintenanceConfigure = Schema["MaintenanceConfigure"];
export type CorpusSummary = Schema["CorpusSummary"];
export type CorpusSpace = Schema["CorpusSpaceView"];
export type CorpusDirectory = Schema["CorpusDirectory"];
export type CorpusMetadata = Schema["CorpusMetadata"];
export type SnapshotPage = Schema["RetrievalSnapshotPage"];
export type Sample = Schema["RetrievalSample"];
export type Space = {
  id: string;
  model: string;
  dimension: number;
  output: string;
  encoding_enabled: boolean;
  execution_profile_id: string | null;
};
export type Profile = { id: string; spaces: string[]; group_by: string };
export type Contracts = {
  datasets?: string[];
  recipes?: Schema["RetrievalContracts"]["recipes"];
  spaces: Space[];
  profiles: Profile[];
};

function contracts(value: Schema["RetrievalContracts"]): Contracts {
  return {
    datasets: value.datasets ?? [],
    recipes: value.recipes,
    spaces: value.spaces.map((row) => {
      if (
        typeof row.id !== "string" ||
        typeof row.model !== "string" ||
        typeof row.dimension !== "number" ||
        typeof row.output !== "string"
      )
        throw new Error("Services returned an invalid embedding space.");
      return {
        id: row.id,
        model: row.model,
        dimension: row.dimension,
        output: row.output,
        encoding_enabled: row.encoding_enabled === true,
        execution_profile_id:
          typeof row.execution_profile_id === "string"
            ? row.execution_profile_id
            : null,
      };
    }),
    profiles: value.profiles.map((row) => {
      if (
        typeof row.id !== "string" ||
        !Array.isArray(row.spaces) ||
        !row.spaces.every((value) => typeof value === "string") ||
        typeof row.group_by !== "string"
      )
        throw new Error("Services returned an invalid retrieval profile.");
      return {
        id: row.id,
        spaces: row.spaces as string[],
        group_by: row.group_by,
      };
    }),
  };
}
function root(id: string) {
  return `/v1/retrieval/corpora/${encodeURIComponent(id)}`;
}
function query(after?: string | null, sourceKey?: string) {
  const params = new URLSearchParams({ limit: "100" });
  if (after) params.set("after", after);
  if (sourceKey) params.set("source_key", sourceKey);
  return `?${params}`;
}
function post<T>(path: string, body: unknown): Promise<T> {
  return api<T>(path, { method: "POST", body: JSON.stringify(body) });
}

export const retrievalApi = {
  directory: (params: Record<string, string> = {}, signal?: AbortSignal) =>
    api<CorpusDirectory>(`/v1/retrieval/directory?${new URLSearchParams({ limit: "25", ...params })}`, { signal }),
  summary: (id: string, signal?: AbortSignal) => api<CorpusSummary>(`${root(id)}/summary`, { signal }),
  updateMetadata: (id: string, body: CorpusMetadata) => api<CorpusSummary>(`${root(id)}/metadata`, { method: "PUT", body: JSON.stringify(body) }),
  sample: (id: string, spaceId: string, seed: string, signal?: AbortSignal) =>
    api<Sample>(`${root(id)}/sample?${new URLSearchParams({ space_id: spaceId, seed, limit: "12" })}`, { signal }),
  snapshots: (id: string, after?: string | null, signal?: AbortSignal) =>
    api<SnapshotPage>(`${root(id)}/snapshots${query(after)}`, { signal }),
  contracts: () =>
    api<Schema["RetrievalContracts"]>("/v1/retrieval/contracts").then(
      contracts,
    ),
  corpora: (after?: string | null, sourceKey?: string) =>
    api<CorpusPage>(`/v1/retrieval/corpora${query(after, sourceKey)}`),
  corpus: (id: string) => api<Corpus>(root(id)),
  maintenance: (id: string) => api<Maintenance>(`${root(id)}/maintenance`),
  configureMaintenance: (id: string, body: MaintenanceConfigure) =>
    api<Maintenance>(`${root(id)}/maintenance`, {
      method: "PUT", body: JSON.stringify(body),
    }),
  maintenanceAction: (id: string, action: "pause" | "resume") =>
    post<Maintenance>(`${root(id)}/maintenance/actions`, { action }),
  sources: (id: string, after?: string | null) =>
    api<SourcePage>(`${root(id)}/sources${query(after)}`),
  jobs: (id: string, after?: string | null) =>
    api<JobPage>(`${root(id)}/jobs${query(after)}`),
  artifacts: (id: string, sourceKey?: string, after?: string | null, spaceId?: string, signal?: AbortSignal) =>
    api<ArtifactPage>(`${root(id)}/artifacts${query(after, sourceKey)}${spaceId ? `&space_id=${encodeURIComponent(spaceId)}` : ""}`, { signal }),
  original: (id: string, artifact: string) =>
    api<Original>(
      `${root(id)}/artifacts/${encodeURIComponent(artifact)}?require_current=true`,
    ),
  resolve: (body: Schema["SourceResolve"]) =>
    post<Source>("/v1/retrieval/sources/resolve", body),
  create: (body: Schema["CorpusCreate"]) =>
    post<Corpus>("/v1/retrieval/corpora", body),
  submit: (id: string, body: Schema["RetrievalJobCreate"]) =>
    post<Job>(`${root(id)}/jobs`, body),
  action: (
    id: string,
    job: string,
    action: "pause" | "resume" | "cancel",
    retryAmbiguous = false,
  ) =>
    post<Job>(`${root(id)}/jobs/${encodeURIComponent(job)}/actions`, {
      action,
      retry_ambiguous: retryAmbiguous,
    }),
  search: (body: Search) => post<Result>("/v1/retrieval/search", body),
  snapshot: (id: string, profile: string) =>
    post<Schema["SnapshotView"]>(`${root(id)}/snapshots`, {
      profile_id: profile,
    }),
};

export function sourceLabel(source: Schema["RetrievalSource"]): string {
  if (source.authority === "catalog" || source.authority === "dataset") {
    try {
      const key: unknown = JSON.parse(source.source_id);
      if (Array.isArray(key) && key.length === 2)
        return `${String(key[0])} / ${String(key[1])}`;
    } catch {
      /* An opaque source identity remains usable. */
    }
  }
  return source.source_id;
}

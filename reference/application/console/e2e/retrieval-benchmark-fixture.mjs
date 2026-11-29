// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Deterministic stored vectors behind the real Console BFF, without model calls.
import { createHash } from "node:crypto";

export const benchmarkSpace = {
  id: `emb-${"f".repeat(64)}`,
  model: "Benchmark fixture",
  dimension: 2,
  output: "raw-cls",
  encoding_enabled: false,
  execution_profile_id: null,
};
export const benchmarkProfile = {
  id: "profile-benchmark",
  spaces: [benchmarkSpace.id],
  group_by: "representation",
};
export const benchmarkSourceProfile = {
  id: "profile-benchmark-source", spaces: [benchmarkSpace.id], group_by: "source",
};
export const benchmarkCorpus = {
  id: "benchmark-fixture",
  maintained: false,
  automatic: false,
  revision: 1,
  source_watermark: "fixture-release",
  manifest_id: "manifest-benchmark",
  counts: { sources: 1, vectors: 12, expected_vectors: 12, searchable_vectors: 12 },
};
const bytes = Buffer.alloc(8);
bytes.writeFloatLE(1, 0);
const vectorDigest = createHash("sha256").update(bytes).digest("hex");
const artifacts = Array.from({ length: 12 }, (_, ordinal) => ({
  artifact_id: `benchmark-artifact-${ordinal}`,
  representation_id: `benchmark-chip-${ordinal}`,
  source: {
    authority: "dataset",
    source_id: '["benchmark","fragment-1"]',
    revision: "fixture-release",
    media_type: "application/vnd.apache.parquet",
    metadata_json: "{}",
  },
  recipe_id: "recipe-benchmark",
  space_id: benchmarkSpace.id,
  locator: { row: ordinal },
  vector_digest: vectorDigest,
  dtype: "float32",
  dimension: 2,
  origin: "external",
}));
const json = (response, status, value) => {
  response.writeHead(status, { "content-type": "application/json" });
  response.end(JSON.stringify(value));
  return true;
};

export async function benchmarkFixture(request, response, url, value) {
  const prefix = `/v1/retrieval/corpora/${benchmarkCorpus.id}`;
  const search = url.pathname === "/v1/retrieval/search" && request.method === "POST";
  if (!url.pathname.startsWith(prefix) && !search) return false;
  // The existing fixture passes an already parsed search body.
  if (search && value?.corpus_id !== benchmarkCorpus.id) return false;
  if (!(request.headers.cookie ?? "").includes("geonemo_session=offline-fixture"))
    return json(response, 401, { detail: "sign-in required for retrieval" });
  if (url.pathname === prefix)
    return json(response, 200, benchmarkCorpus);
  if (url.pathname === `${prefix}/artifacts`)
    return json(response, 200, { items: artifacts, next_after: null });
  const artifact = artifacts.find((row) => url.pathname === `${prefix}/artifacts/${row.artifact_id}`);
  if (artifact)
    return json(response, 200, { ...artifact, values: [1, 0] });
  if (search) {
    const query = value.queries?.[benchmarkSpace.id];
    if (![benchmarkProfile.id, benchmarkSourceProfile.id].includes(value.profile_id) || value.require_current !== true ||
        value.limit !== 10 ||
        !(query?.kind === "artifact" && artifacts.some((row) => row.artifact_id === query.artifact_id) ||
          query?.kind === "vector" && JSON.stringify(query.values) === "[1,0]"))
      return json(response, 422, { detail: "exact stored query required" });
    await new Promise((resolve) => setTimeout(resolve, 40));
    response.setHeader("Server-Timing", "api;dur=39, auth;dur=1, registry;dur=4, query_vector;dur=7, ann;dur=12, metadata;dur=10");
    return json(response, 200, {
      profile_id: value.profile_id,
      manifest_id: benchmarkCorpus.manifest_id,
      membership_revision: 1,
      source_watermark: benchmarkCorpus.source_watermark,
      snapshot_id: null,
      historical: false,
      partial: false,
      truncated: false,
      fusion: "reciprocal_rank_fusion",
      coverage: { searchable_vectors: 12, eligible_sources: 1, missing_source_spaces: 0 },
      items: artifacts.slice(0, value.profile_id === benchmarkSourceProfile.id ? 1 : 10).map((row, index) => ({
        id: row.representation_id,
        score: 1 / (60 + index + 1),
        matches: [{ ...row, rank: index + 1, score: 0 }],
      })),
    });
  }
  return json(response, 404, { detail: "benchmark fixture route unavailable" });
}

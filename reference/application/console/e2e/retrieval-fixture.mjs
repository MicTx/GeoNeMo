// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Offline common-service fixture. Requests still cross the built Console BFF.
import { createHash, randomUUID } from "node:crypto";
import { benchmarkCorpus, benchmarkFixture, benchmarkProfile, benchmarkSourceProfile, benchmarkSpace } from "./retrieval-benchmark-fixture.mjs";

const base = "/v1/retrieval";
const space = `emb-${"a".repeat(64)}`;
const claySpace = `emb-${"c".repeat(64)}`;
const key = (value) => createHash("sha256").update(value).digest("hex");
const source = (id) => ({
  authority: "catalog",
  source_id: JSON.stringify(["imagery", id]),
  revision: "current-1",
  media_type: "image/jpeg",
  metadata_json: '{"collection":"imagery"}',
});
const resolved = (id) => {
  const value = source(id);
  return { source_key: key(value.source_id), source: value };
};
const sources = [resolved("record-1"), resolved("record-2")];
const artifact = (id, row, selectedSpace, dimension, origin) => ({
  artifact_id: id,
  representation_id: `representation-${id}`,
  source: row.source,
  space_id: selectedSpace,
  recipe_id: `recipe-${dimension}`,
  locator: { chip: id },
  vector_digest: "a".repeat(64),
  content_digest: "b".repeat(64),
  dtype: "float32",
  dimension,
  origin,
  producer:
    origin === "external"
      ? {
          producer: "fixture-producer",
          producer_revision: "d".repeat(40),
          dataset_revision: "e".repeat(64),
        }
      : null,
});
const artifacts = [
  artifact("artifact-image", sources[0], space, 2048, "external"),
  artifact("artifact-clay", sources[0], claySpace, 1024, "geonemo"),
  artifact("artifact-related", sources[1], space, 2048, "external"),
];
const corpora = new Map([
  [benchmarkCorpus.id, benchmarkCorpus],
  [
    "fixture-corpus",
    {
      id: "fixture-corpus",
      maintained: false,
      automatic: false,
      revision: 1,
      source_watermark: "fixture",
      manifest_id: "manifest-1",
      counts: { sources: 2 },
    },
  ],
]);
const members = new Map([["fixture-corpus", sources], [benchmarkCorpus.id, []]]);
const jobs = new Map();
const intents = new Map();
const snapshots = new Set();
const displayMetadata = new Map();
function workspaceSummary(corpus) {
  const inventory = artifacts.filter(a => (members.get(corpus.id) ?? []).some(s => s.source.source_id === a.source.source_id));
  const spaces = [[space, 'Nemotron fixture', 2048, 'profile-nemotron'], [claySpace, 'Clay fixture', 1024, 'profile-clay']].filter(([id]) => inventory.some(a => a.space_id === id)).map(([id, model, dimension, profile]) => ({ id, model, dimension, metric: 'cosine', dtype: 'float32', output: 'pooled', preparation_id: `recipe-${dimension}`, weights_digest: 'fixture-weights', searchable_vectors: inventory.filter(a => a.space_id === id).length, retained_vectors: inventory.filter(a => a.space_id === id).length, complete_sources: corpus.counts.sources, query_types: ['artifact','vector'], profile_id: profile, max_results: 500, encoding_enabled: true, score_kind: 'similarity', filters_supported: true }));
  return { id: corpus.id, metadata: displayMetadata.get(corpus.id) ?? { display_name: '', description: '', tags: [] }, membership: corpus.maintained ? 'maintained' : 'fixed', revision: corpus.revision, manifest_id: corpus.manifest_id, source_watermark: corpus.source_watermark, source_count: corpus.counts.sources, source_unit: 'catalog records', source_families: ['catalog'], searchable_vectors: inventory.length, retained_vectors: inventory.length, expected_vectors: null, spaces, readiness: inventory.length ? 'ready' : 'empty', reason: 'Offline registry publication fixture', observed_at: 1793720000, updated_at: null, last_scan_at: null, maintenance_paused: null, active_jobs: [...jobs.values()].filter(j => j.corpus_id === corpus.id && ['running','queued'].includes(j.state)).length, failed_jobs: 0, activity_scope: 'current_account', can_edit: true, can_maintain: false, can_generate: true, can_snapshot: true };
}
const json = (response, status, value) => {
  response.writeHead(status, { "content-type": "application/json" });
  response.end(JSON.stringify(value));
  return true;
};
async function body(request) {
  let raw = "";
  for await (const chunk of request) raw += chunk;
  return JSON.parse(raw || "{}");
}

export async function retrievalFixture(request, response, url) {
  if (!url.pathname.startsWith(base + "/")) return false;
  if (
    !(request.headers.cookie ?? "").includes("geonemo_session=offline-fixture")
  )
    return json(response, 401, { detail: "sign-in required for retrieval" });
  const path = url.pathname.slice(base.length);
  if (await benchmarkFixture(request, response, url)) return true;
  if (path === '/directory' && request.method === 'GET') {
    const all = [...corpora.values()].map(workspaceSummary);
    const needle = (url.searchParams.get('search') ?? '').toLowerCase();
    const selected = all.filter(s => (!needle || `${s.id} ${s.metadata.display_name} ${s.spaces.map(p => p.model)}`.toLowerCase().includes(needle)) && (!url.searchParams.get('membership') || s.membership === url.searchParams.get('membership')));
    return json(response, 200, { items: selected, next_after: null, total_datasets: all.length, matched_datasets: selected.length, searchable_vectors: all.reduce((n,s) => n+s.searchable_vectors,0), unknown_vector_counts: 0, needs_attention: 0, active_jobs: all.reduce((n,s) => n+s.active_jobs,0), observed_at: 1793720000, can_create: true, count_semantics: 'corpus_space_memberships' });
  }
  const workspaceMatch = path.match(/^\/corpora\/([^/]+)\/(summary|metadata|sample)$/);
  if (workspaceMatch) {
    const [, id, kind] = workspaceMatch; const corpus = corpora.get(id);
    if (!corpus) return json(response, 404, { detail: 'corpus not found' });
    if (kind === 'metadata' && request.method === 'PUT') { displayMetadata.set(id, await body(request)); return json(response, 200, workspaceSummary(corpus)); }
    if (kind === 'summary' && request.method === 'GET') return json(response, 200, workspaceSummary(corpus));
    if (kind === 'sample' && request.method === 'GET') return json(response, 200, { items: artifacts.filter(a => a.space_id === url.searchParams.get('space_id')), seed: url.searchParams.get('seed'), method: 'deterministic_id_window', membership_revision: corpus.revision, manifest_id: corpus.manifest_id });
  }
  if (path === "/contracts" && request.method === "GET")
    return json(response, 200, {
      spaces: [
        {
          id: space,
          model: "Nemotron fixture",
          dimension: 2048,
          output: "l2-normalized",
          encoding_enabled: true,
          execution_profile_id: "one",
        },
        {
          id: claySpace,
          model: "Clay fixture",
          dimension: 1024,
          output: "raw-cls",
          encoding_enabled: true,
          execution_profile_id: "clay-s2",
        },
        benchmarkSpace,
      ],
      recipes: [],
      profiles: [
        { id: "profile-nemotron", spaces: [space], group_by: "source" },
        { id: "profile-clay", spaces: [claySpace], group_by: "source" },
        benchmarkSourceProfile,
        benchmarkProfile,
      ],
    });
  if (path === "/sources/resolve" && request.method === "POST") {
    const value = await body(request);
    if (
      value.authority !== "catalog" ||
      value.collection !== "imagery" ||
      !["record-1", "record-2"].includes(value.source_id)
    )
      return json(response, 404, { detail: "authoritative source not found" });
    return json(response, 200, resolved(value.source_id));
  }
  if (path === "/corpora") {
    if (request.method === "GET") {
      const sourceKey = url.searchParams.get("source_key");
      return json(response, 200, {
        items: [...corpora.values()].filter(
          (row) =>
            (!url.searchParams.get("after") ||
              row.id > url.searchParams.get("after")) &&
            (!sourceKey ||
              members
                .get(row.id)
                .some((item) => item.source_key === sourceKey)),
        ),
        next_after: null,
      });
    }
    if (request.method === "POST") {
      const value = await body(request);
      if (
        !value.sources?.length ||
        value.sources.some(
          (item) =>
            !sources.some(
              (row) => JSON.stringify(row.source) === JSON.stringify(item),
            ),
        )
      )
        return json(response, 409, {
          detail: "source must be resolved before capture",
        });
      if (corpora.has(value.id))
        return json(response, 409, { detail: "corpus already exists" });
      const row = {
        id: value.id,
        maintained: false,
        automatic: false,
        revision: 1,
        source_watermark: null,
        manifest_id: null,
        counts: { sources: value.sources.length },
      };
      corpora.set(row.id, row);
      members.set(
        row.id,
        sources.filter((item) =>
          value.sources.some(
            (candidate) => candidate.source_id === item.source.source_id,
          ),
        ),
      );
      return json(response, 201, row);
    }
  }
  const match = path.match(
    /^\/corpora\/([^/]+)(?:\/(sources|jobs|artifacts|snapshots)(?:\/([^/]+)(?:\/(actions))?)?)?$/,
  );
  if (match) {
    const [, corpusId, kind, id, action] = match;
    if (corpusId === "denied")
      return json(response, 403, { detail: "corpus access denied" });
    const corpus = corpora.get(corpusId);
    if (!corpus) return json(response, 404, { detail: "corpus not found" });
    if (!kind && request.method === "GET") return json(response, 200, corpus);
    if (kind === "sources" && request.method === "GET")
      return json(response, 200, {
        items: members.get(corpusId),
        next_after: null,
      });
    if (kind === "artifacts" && request.method === "GET") {
      const rows = artifacts.filter(
        (item) =>
          (!url.searchParams.get('space_id') || item.space_id === url.searchParams.get('space_id')) &&
          members
            .get(corpusId)
            .some((row) => row.source.source_id === item.source.source_id) &&
          (!url.searchParams.get("source_key") ||
            key(item.source.source_id) === url.searchParams.get("source_key")),
      );
      if (!id) return json(response, 200, { items: rows, next_after: null });
      const row = rows.find((item) => item.artifact_id === id);
      return row
        ? json(response, 200, {
            ...row,
            values: [1, ...Array(row.dimension - 1).fill(0)],
          })
        : json(response, 404, { detail: "artifact not found" });
    }
    if (kind === "jobs") {
      if (!id && request.method === "GET")
        return json(response, 200, {
          items: [...jobs.values()].filter((row) => row.corpus_id === corpusId),
          next_after: null,
        });
      if (!id && request.method === "POST") {
        const value = await body(request);
        if (
          !members
            .get(corpusId)
            .some((row) => row.source_key === value.source_key) ||
          !value.execution_setup_id ||
          !value.idempotency_key
        )
          return json(response, 422, {
            detail: "missing source, setup or intent",
          });
        const intent = `${corpusId}:${value.idempotency_key}`;
        if (intents.has(intent))
          return json(response, 200, jobs.get(intents.get(intent)));
        const row = {
          id: randomUUID(),
          corpus_id: corpusId,
          state: "queued",
          stage: "queued",
          artifact_ids: [],
          error: null,
        };
        jobs.set(row.id, row);
        intents.set(intent, row.id);
        return json(response, 200, row);
      }
      const row = jobs.get(id);
      if (row?.corpus_id === corpusId) {
        if (!action && request.method === "GET")
          return json(response, 200, row);
        if (action && request.method === "POST") {
          const value = await body(request);
          row.state =
            { pause: "paused", resume: "queued", cancel: "cancelled" }[
              value.action
            ] ?? row.state;
          return json(response, 200, row);
        }
      }
    }
    if (kind === "snapshots" && request.method === "POST") {
      await body(request);
      snapshots.add("snapshot-fixture");
      return json(response, 200, { snapshot_id: "snapshot-fixture" });
    }
    if (kind === 'snapshots' && request.method === 'GET') return json(response, 200, { items: [...snapshots].map(id => ({ snapshot_id: id, profile_id: 'profile-nemotron', manifest_id: 'manifest-1', current: true })), next_after: null });
  }
  if (path === "/search" && request.method === "POST") {
    const value = await body(request);
    if (await benchmarkFixture(request, response, url, value)) return true;
    const entry = Object.entries(value.queries ?? {})[0];
    const queryArtifact = artifacts.find(
      (row) => row.artifact_id === entry?.[1]?.artifact_id,
    );
    if (
      !corpora.has(value.corpus_id) ||
      !queryArtifact ||
      queryArtifact.space_id !== entry?.[0] ||
      entry?.[1]?.kind !== "artifact" ||
      value.execution_setup_id ||
      (value.snapshot_id && !snapshots.has(value.snapshot_id))
    )
      return json(response, 422, {
        detail: "fixture requires an exact retained artifact in its space",
      });
    const selected = artifacts.find(
      (row) => row.artifact_id === "artifact-related",
    );
    return json(response, 200, {
      items: [
        {
          id: "related-source",
          score: 0.016,
          matches: [{ ...selected, rank: 1, score: 0.9 }],
        },
      ],
      profile_id: value.profile_id,
      manifest_id: "manifest-1",
      snapshot_id: value.snapshot_id ?? null,
      historical: Boolean(value.snapshot_id),
      membership_revision: 1,
      source_watermark: "fixture",
      coverage: {
        searchable_vectors: 3,
        eligible_sources: 2,
        missing_source_spaces: 0,
      },
      partial: false,
      truncated: false,
      fusion: "reciprocal_rank_fusion",
    });
  }
  return json(response, 404, { detail: "unknown retrieval fixture route" });
}

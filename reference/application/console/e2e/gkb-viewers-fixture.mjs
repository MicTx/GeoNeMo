// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Upstream fixture: browser requests must pass through the real Console BFF.
const records = [0, 1].map((i) => ({
  artifact_id: `gkb_proxy_${i}`,
  content_hash: "a".repeat(64),
  schema_version: "1.0",
  project_id: "coast",
  document_type: "finding",
  kind: "report",
  visibility: "private",
  title: `Proxy report ${i}`,
  summary: "Offline upstream report",
  producer: "offline-agent",
  created_at: `2026-10-0${i + 1}T12:00:00Z`,
  geometry_bounds: { boxes: [[i * 100, 0, i * 100 + 1, 1]], crosses_antimeridian: false },
  tags: [], places: [],
}));
const freshness = { committed: 2, indexed: 2, complete: true, snapshot: "offline-proxy" };

export async function gkbViewersFixture(request, response, url) {
  const routes = ["/v1/gkb/project-summaries", "/v1/gkb/catalog-page", "/v1/gkb/map-page", "/v1/gkb/timeline-overview"];
  if (!routes.includes(url.pathname)) return false;
  const send = (status, body) => {
    response.writeHead(status, { "content-type": "application/json" });
    response.end(JSON.stringify(body));
    return true;
  };
  if (!(request.headers.cookie ?? "").includes("geonemo_session=offline-fixture")) {
    return send(401, { detail: "sign-in required for GKB" });
  }
  if (url.pathname === routes[0]) {
    return send(200, { items: [{ project_id: "coast", artifact_count: 2, indexed_count: 2 }], complete: true, access_path: "postgres_projection", next_cursor: null });
  }
  if (request.method !== "POST") return send(405, { detail: "POST required" });
  let raw = "";
  for await (const chunk of request) raw += chunk;
  const body = JSON.parse(raw);
  if (body.project_id !== "coast" || request.headers["x-geonemo-project-id"] !== "coast") {
    return send(422, { detail: "project filter or header not forwarded" });
  }
  if (url.pathname === "/v1/gkb/map-page") {
    if (!body.viewport_boxes?.length || body.limit > 100) {
      return send(422, { detail: "viewport or bounded limit not forwarded" });
    }
  }
  const matching = records.filter((r) => (!body.created_from || r.created_at >= body.created_from) && (!body.created_before || r.created_at < body.created_before));
  if (url.pathname === "/v1/gkb/timeline-overview") {
    const start = body.range_from ?? "2026-10-01T00:00:00Z";
    const end = body.range_before ?? "2026-10-03T00:00:00Z";
    return send(200, {
      matching_count: matching.filter((r) => r.created_at >= start && r.created_at < end).length,
      full_from: records[0].created_at, full_before: "2026-10-02T12:00:00.001Z",
      buckets: [{ start, end, count: matching.filter((r) => r.created_at >= start && r.created_at < end).length }],
      access_path: "postgres_projection", freshness, warnings: [],
    });
  }
  return send(200, { rows: matching, next_cursor: null, previous_cursor: null, access_path: "postgres_projection", freshness, warnings: [] });
}

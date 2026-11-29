// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Saved metadata goes through the real Console proxy. No provider credentials here.
import { randomUUID } from "node:crypto";
const connection = "12345678-1234-4234-9234-123456789abc";
const profiles = {
  one: { name: "Nemotron", dimension: 2048, input_types: ["text", "image"], space: `emb-${"a".repeat(64)}` },
  "clay-s2": { name: "Clay Sentinel-2", dimension: 1024, input_types: ["sentinel2"], space: `emb-${"c".repeat(64)}` },
};
function setup(id, name, embedding, editable = true) {
  const profile = profiles[embedding.profile_id];
  return { id, name, embedding, embedding_space_id: profile.space, profile_name: profile.name, dimension: profile.dimension, input_types: profile.input_types, connection_name: embedding.connection_id ? "My private connection" : null, gateway_name: embedding.connection_id ? "Third gateway" : "Local Clay", editable, available: true, unavailable_reason: null };
}
const rows = new Map();
const defaultSetup = setup("saved-default", "Nemotron saved default", { profile_id: "one", connection_id: connection }, false);
const claySetup = setup("22222222-2222-4222-8222-222222222222", "Local Clay", { profile_id: "clay-s2", connection_id: null });
rows.set(claySetup.id, claySetup);
let defaultId = "saved-default";
function list() { return { items: [...rows.values(), ...(defaultId === "saved-default" ? [defaultSetup] : [])], default_setup_id: defaultId }; }
function json(response, status, body) { response.writeHead(status, { "content-type": "application/json" }); response.end(JSON.stringify(body)); }
export async function embeddingSetupsFixture(request, response, url) {
  if (!url.pathname.startsWith("/v1/embedding-setups")) return false;
  if (!(request.headers.cookie ?? "").includes("geonemo_session=offline-fixture")) {
    json(response, 401, { detail: "sign-in required for embedding setups" }); return true;
  }
  const base = "/v1/embedding-setups";
  if (url.pathname === base && request.method === "GET") { json(response, 200, list()); return true; }
  let body = {};
  if (["POST", "PUT"].includes(request.method)) {
    let raw = "";
    for await (const chunk of request) raw += chunk;
    body = JSON.parse(raw || "{}");
  }
  if (url.pathname === base && request.method === "POST") {
    if (!profiles[body.embedding?.profile_id] || body.embedding.profile_id === "one" && body.embedding.connection_id !== connection) { json(response, 422, { detail: "invalid saved connection" }); return true; }
    const created = setup(randomUUID(), body.name, body.embedding);
    rows.set(created.id, created); json(response, 201, created); return true;
  }
  const match = url.pathname.match(/^\/v1\/embedding-setups\/([a-f0-9-]{36})(\/default)?$/);
  const row = rows.get(match?.[1]);
  if (!row) { json(response, 404, { detail: "embedding setup not found" }); return true; }
  if (match[2] && request.method === "POST") { defaultId = row.id; json(response, 200, list()); return true; }
  if (request.method === "PUT") { const changed = setup(row.id, body.name, body.embedding); rows.set(row.id, changed); json(response, 200, changed); return true; }
  if (request.method === "DELETE") { rows.delete(row.id); if (defaultId === row.id) defaultId = null; json(response, 200, list()); return true; }
  json(response, 404, { detail: "unknown setup fixture route" }); return true;
}

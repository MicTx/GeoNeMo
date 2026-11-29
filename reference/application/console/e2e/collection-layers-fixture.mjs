// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Offline source fixture for the real fixed-target Console BFF.
export function collectionLayersFixture(request, response, url) {
  if (!url.pathname.startsWith("/v1/catalog/collections/imagery/layers")) return false;
  const signedIn = (request.headers.cookie ?? "").includes("geonemo_session=offline-fixture");
  const send = (status, body) => {
    response.writeHead(status, { "content-type": "application/json" });
    response.end(JSON.stringify(body));
    return true;
  };
  if (!signedIn) return send(401, { detail: "sign-in required" });
  if (request.method !== "GET") return send(405, { detail: "read only" });
  const base = "/v1/catalog/collections/imagery/layers";
  const descriptor = (id, capabilities) => ({ collection_id: "imagery", id,
    name: id === "instrument" ? "Instrument samples" : "Unknown dataset",
    data_kind: "user-defined-instrument", schema_version: "v1", authority: "fixture",
    policy_ref: "fixture-read", capabilities, data_schema: { type: "object" }, extensions: {} });
  if (url.pathname === base) return send(200, { items: [
    descriptor("instrument", ["enumerate", "exact_read"]), descriptor("opaque", [])], next_cursor: null });
  if (url.pathname === `${base}/instrument/records`) {
    const after = url.searchParams.get("after");
    // Only the issued continuation token is valid, so the spec fails if the
    // Console forwards any other cursor.
    if (after && after !== "sample-1") return send(400, { detail: "unknown records cursor" });
    const next = after === "sample-1";
    return send(200, { items: [{ collection_id: "imagery", layer_id: "instrument",
      layer_version: "layer_fixture", id: next ? "sample-2" : "sample-1", source_id: "fixture/source",
      source_revision: "source-v1", properties: { reading: next ? 42 : 41 }, assets: [], extensions: {} }],
      next_cursor: next ? null : "sample-1", partial: false });
  }
  return send(404, { detail: "fixture layer route not found" });
}

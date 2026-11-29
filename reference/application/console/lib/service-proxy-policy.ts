// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

const ALLOWED = [
  /^v1\/discovery$/,
  /^v1\/console\/discovery$/,
  /^v1\/console\/mcp\/catalog$/,
  /^v1\/health\/(live|ready)$/,
  /^v1\/status$/,
  /^v1\/status\/incidents$/,
  /^v1\/status\/services\/[A-Za-z0-9._-]+\/(history|history-detail)$/,
  /^v1\/telemetry\/(errors|events)$/,
  /^v1\/telemetry\/(errors|events)\/[A-Za-z0-9._-]+$/,
  /^v1\/telemetry\/(errors|events)\/batch$/,
  /^v1\/catalog\/collections$/,
  /^v1\/catalog\/records$/,
  /^v1\/catalog\/records\/batch$/,
  /^v1\/catalog\/(search|search-page|facets|ingest-directory)$/,
  /^v1\/catalog\/collections\/[A-Za-z0-9._-]+\/(stats|metadata-fields)$/,
  /^v1\/catalog\/collections\/[A-Za-z0-9._-]+\/records\/[^/]+$/,
  /^v1\/gkb\/(projects|project-summaries|catalog-page|relationships|search|search-page|query|extension-schemas)$/,
  /^v1\/gkb\/projects\/[A-Za-z0-9._-]+\/(visualization|activity)$/,
  /^v1\/gkb\/artifacts$/,
  /^v1\/gkb\/artifacts\/validate$/,
  /^v1\/gkb\/artifacts\/[A-Za-z0-9._-]+$/,
  /^v1\/media\/records\/[A-Za-z0-9._-]+\/[^/]+\/(inspect|preview|pixel|histogram|download|product-manifest|georeferenced-window)$/,
  /^v1\/media\/records\/[A-Za-z0-9._-]+\/[^/]+\/tiles\/\d+\/\d+\/\d+$/,
  /^openapi\.json$/,
] as const;

const METHODS = new Set(["GET", "POST"]);
const AGENT_ROUTE_PREFIX = /^v1\/(?:agents|agent-instances|agent-imports|agent-definitions|agent-monitoring|agent-instance-monitoring|agent-traces|deployments|conversations|runs)(?:\/|$)/;
const AGENT_ALLOWED = [
  ["GET", /^v1\/agent-instance-monitoring(?:\/[A-Za-z0-9._-]+(?:\/history)?)?$/],
  ["GET", /^v1\/agent-definitions\/[A-Za-z0-9._-]+\/launch-requirements$/],
  ["GET", /^v1\/agent-traces$/],
  ["GET", /^v1\/agent-traces\/[A-Za-z0-9._-]+\/relations$/],
  ["GET", /^v1\/agent-instances$/],
  ["POST", /^v1\/agent-instances$/],
  ["GET", /^v1\/agent-instances\/[A-Za-z0-9._-]+$/],
  ["PATCH", /^v1\/agent-instances\/[A-Za-z0-9._-]+$/],
  ["GET", /^v1\/agent-instances\/[A-Za-z0-9._-]+\/history$/],
  ["POST", /^v1\/agent-instances\/[A-Za-z0-9._-]+\/(tasks|stop)$/],
  ["GET", /^v1\/agent-instances\/[A-Za-z0-9._-]+\/(wake-policy|wakes)$/],
  ["PUT", /^v1\/agent-instances\/[A-Za-z0-9._-]+\/wake-policy$/],
  ["POST", /^v1\/agent-instances\/[A-Za-z0-9._-]+\/wake$/],
  ["GET", /^v1\/agent-instances\/[A-Za-z0-9._-]+\/execution\/tasks$/],
  ["POST", /^v1\/agent-instances\/[A-Za-z0-9._-]+\/execution\/(pause|resume|retry)$/],
  ["POST", /^v1\/agent-definitions\/[A-Za-z0-9._-]+\/copy$/],
  ["PATCH", /^v1\/agent-definitions\/[A-Za-z0-9._-]+\/profile$/],
  ["GET", /^v1\/agents$/],
  ["GET", /^v1\/agents\/[A-Za-z0-9._-]+$/],
  ["GET", /^v1\/agents\/[A-Za-z0-9._-]+\/releases$/],
  ["POST", /^v1\/agents\/[A-Za-z0-9._-]+\/releases\/[A-Za-z0-9._-]+\/promote$/],
  ["GET", /^v1\/agents\/[A-Za-z0-9._-]+\/deployments$/],
  ["POST", /^v1\/agents\/[A-Za-z0-9._-]+\/deployments$/],
  ["POST", /^v1\/agent-imports$/],
  ["GET", /^v1\/agent-imports\/[A-Za-z0-9._-]+$/],
  ["POST", /^v1\/agent-imports\/[A-Za-z0-9._-]+\/commit$/],
  ["GET", /^v1\/deployments\/[A-Za-z0-9._-]+$/],
  ["GET", /^v1\/deployments$/],
  ["POST", /^v1\/deployments\/[A-Za-z0-9._-]+\/(stop|retry)$/],
  ["GET", /^v1\/deployments\/[A-Za-z0-9._-]+\/logs$/],
  ["GET", /^v1\/conversations$/],
  ["POST", /^v1\/conversations$/],
  ["GET", /^v1\/conversations\/[A-Za-z0-9._-]+$/],
  ["GET", /^v1\/conversations\/[A-Za-z0-9._-]+\/session$/],
  ["POST", /^v1\/conversations\/[A-Za-z0-9._-]+\/close$/],
  ["POST", /^v1\/conversations\/[A-Za-z0-9._-]+\/turns$/],
  ["POST", /^v1\/conversations\/[A-Za-z0-9._-]+\/ag-ui$/],
  ["POST", /^v1\/conversations\/[A-Za-z0-9._-]+\/runs$/],
  ["GET", /^v1\/runs\/[A-Za-z0-9._-]+$/],
  ["GET", /^v1\/runs$/],
  ["GET", /^v1\/runs\/[A-Za-z0-9._-]+\/activity$/],
  ["POST", /^v1\/runs\/[A-Za-z0-9._-]+\/cancel$/],
  ["GET", /^v1\/runs\/[A-Za-z0-9._-]+\/events$/],
  ["GET", /^v1\/agent-definitions$/],
  ["GET", /^v1\/agent-definitions\/editor-options$/],
  ["GET", /^v1\/agent-definitions\/[A-Za-z0-9._-]+\/editor-options$/],
  ["GET", /^v1\/agent-definitions\/[A-Za-z0-9._-]+$/],
  ["PUT", /^v1\/agent-definitions\/[A-Za-z0-9._-]+$/],
  ["POST", /^v1\/agent-definitions\/[A-Za-z0-9._-]+\/download$/],
  ["GET", /^v1\/agent-monitoring$/],
  ["GET", /^v1\/agent-monitoring\/[A-Za-z0-9._-]+$/],
  ["GET", /^v1\/agent-monitoring\/events$/],
] as const;

export const FORWARDED_RESPONSE_HEADERS = [
  "content-type",
  "content-security-policy",
  "x-content-type-options",
  "x-geonemo-artifact-sha256",
  "content-length",
  "content-range",
  "content-disposition",
  "cache-control",
  "accept-ranges",
  "etag",
  "vary",
  "x-correlation-id",
  "server-timing",
  "x-geonemo-run-id",
  "x-geonemo-media-role",
  "x-geonemo-media-asset",
  "x-geonemo-asset-sha256",
  "x-geonemo-safe-inventory-sha256",
  "x-geonemo-safe-relative-path",
] as const;

export function isAllowed(method: string, path: string): boolean {
  if (/^v1\/catalog\/collections\/[A-Za-z0-9._-]+\/layers(?:\/[A-Za-z0-9._-]+(?:\/records(?:\/[A-Za-z0-9._-]+)?)?)?$/.test(path)) return method === "GET";
  if (/^v1\/ontology\/versions\/[A-Za-z0-9._-]+$/.test(path)) return method === "GET";
  if (path === "v1/ontology/versions") return method === "GET";
  if (path === "v1/ontology/search") return method === "POST";
  if (path.startsWith("v1/retrieval/")) {
    if (path === "v1/retrieval/contracts" || path === "v1/retrieval/directory") return method === "GET";
    if (path === "v1/retrieval/corpora") return method === "GET" || method === "POST";
    if (path === "v1/retrieval/sources/resolve" || path === "v1/retrieval/search") return method === "POST";
    const corpus = "v1/retrieval/corpora/[A-Za-z0-9][A-Za-z0-9_.-]{0,127}";
    if (new RegExp(`^${corpus}$`).test(path)) return method === "GET";
    if (new RegExp(`^${corpus}/maintenance$`).test(path)) return method === "GET" || method === "PUT";
    if (new RegExp(`^${corpus}/maintenance/actions$`).test(path)) return method === "POST";
    if (new RegExp(`^${corpus}/metadata$`).test(path)) return method === "PUT";
    if (new RegExp(`^${corpus}/(?:summary|sample)$`).test(path)) return method === "GET";
    if (new RegExp(`^${corpus}/(?:sources|artifacts)$`).test(path)) return method === "GET";
    if (new RegExp(`^${corpus}/jobs$`).test(path)) return method === "GET" || method === "POST";
    if (new RegExp(`^${corpus}/(?:jobs|artifacts)/[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$`).test(path)) return method === "GET";
    if (new RegExp(`^${corpus}/jobs/[A-Za-z0-9][A-Za-z0-9_.-]{0,127}/actions$`).test(path)) return method === "POST";
    return new RegExp(`^${corpus}/snapshots$`).test(path) && (method === "POST" || method === "GET");
  }
  if (path === "v1/status/gpus") return method === "GET";
  if (/^v1\/status\/gpus\/GPU-[A-Za-z0-9-]{1,124}$/.test(path)) return method === "PATCH";
  if (/^v1\/vessel-detection\/runs\/[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(path)) return method === "GET";
  if (path === "v1/gkb/map-page" || path === "v1/gkb/timeline-overview") return method === "POST";
  if (path === "v1/embedding-setups") return method === "GET" || method === "POST";
  if (/^v1\/embedding-setups\/[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}$/.test(path)) return method === "PUT" || method === "DELETE";
  if (/^v1\/embedding-setups\/[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}\/default$/.test(path)) return method === "POST";
  if (path === "v1/embedding-models") return method === "GET";
  if (path === "v1/embedding-default") return method === "GET" || method === "PUT";
  if (/^v1\/auth\/(login|callback|me|logout|consent|tokens(?:\/[a-f0-9]+)?)$/.test(path)) {
    return ["GET", "POST", "DELETE"].includes(method);
  }
  if (/^v1\/inference-gateways$/.test(path)) return method === "GET";
  if (/^v1\/inference-connections\/[a-f0-9-]+\/model-catalog$/.test(path)) return method === "GET";
  if (/^v1\/inference-connections(?:\/[a-f0-9-]+\/(rotate|verify|disable|models|deployments))?$/.test(path)) {
    return method === "GET" || method === "POST";
  }
  if (/^v1\/gkb\/artifacts\/[A-Za-z0-9._-]+\/ship-visualization(?:\/|$)/.test(path)) {
    return ((method === "GET" || method === "POST") && /^v1\/gkb\/artifacts\/[A-Za-z0-9._-]+\/ship-visualization$/.test(path)) ||
      (method === "GET" && /^v1\/gkb\/artifacts\/[A-Za-z0-9._-]+\/ship-visualization\/tile-source$/.test(path)) ||
      (method === "GET" && /^v1\/gkb\/artifacts\/[A-Za-z0-9._-]+\/ship-visualization\/artifacts\/(?:report\.(?:html|md)|manifest\.json|overview\.png|candidate-sheet-[0-9]{3}\.png)$/.test(path)) ||
      (method === "GET" && /^v1\/gkb\/artifacts\/[A-Za-z0-9._-]+\/ship-visualization\/tiles\/[a-f0-9]{64}\/\d+\/\d+\/\d+$/.test(path));
  }
  if (AGENT_ROUTE_PREFIX.test(path)) {
    return AGENT_ALLOWED.some(([allowedMethod, pattern]) => allowedMethod === method && pattern.test(path));
  }
  return METHODS.has(method) && ALLOWED.some((pattern) => pattern.test(path));
}

export function proxyTimeoutMs(path: string): number {
  if (path === "v1/retrieval/search") return 180_000;
  // Discovery can use the upstream adapter's 120-second timeout. Leave time to
  // return its response instead of turning a slow gateway into a proxy failure.
  if (/^v1\/inference-connections\/[a-f0-9-]+\/(models|model-catalog)$/.test(path)) return 125_000;
  if (/^v1\/gkb\/artifacts\/.+\/ship-visualization\/artifacts\/overview\.png$/.test(path)) return 30 * 60_000;
  if (/^v1\/gkb\/artifacts\/.+\/ship-visualization\/tiles\//.test(path)) return 120_000;
  if (path === "v1/agent-instances" || /^v1\/agent-definitions\/[A-Za-z0-9._-]+\/(copy|download)$/.test(path)) return 120_000;
  if (path === "v1/agent-imports") return 120_000;
  if (/^v1\/agent-definitions\/[A-Za-z0-9._-]+$/.test(path)) return 120_000;
  if (/^v1\/runs\/.+\/events$/.test(path)) return 10 * 60_000;
  if (/^v1\/conversations\/.+\/ag-ui$/.test(path)) return 10 * 60_000;
  if (path === "v1/agent-monitoring/events") return 10 * 60_000;
  if (/^v1\/media\/records\/.+\/download$/.test(path)) return 30 * 60_000;
  if (/^v1\/media\/records\//.test(path)) return 120_000;
  if (path === "v1/catalog/ingest-directory") return 30 * 60_000;
  return 30_000;
}

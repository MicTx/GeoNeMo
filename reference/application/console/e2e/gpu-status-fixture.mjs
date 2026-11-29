// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Offline upstream behind the real console proxy, never a browser interception.
const policies = new Map();
function send(response, status, body) {
  response.writeHead(status, { "content-type": "application/json" });
  response.end(JSON.stringify(body));
  return true;
}
export async function gpuStatusFixture(request, response, url) {
  const base = "/v1/status/gpus";
  const run = "/v1/vessel-detection/runs/proxy-tool-run";
  if (!["/v1/status", base, base + "/GPU-clay-fixture", run].includes(url.pathname)) return false;
  const cookies = request.headers.cookie ?? "";
  if (!cookies.includes("geonemo_session=offline-fixture")) return send(response, 401, { detail: "sign-in required" });
  const scenario = cookies.split(";").map((c) => c.trim()).find((c) => c.startsWith("geonemo_gpu_scenario="))?.split("=")[1] ?? "reader";
  if (url.pathname === "/v1/status") return send(response, 200, {
    status: "ready", generated_at: new Date().toISOString(), window: "24h", services: [],
    monitor_stale: false, last_cycle_at: new Date().toISOString(),
  });
  if (url.pathname === run) {
    if (request.headers["x-geonemo-project-id"] !== "coast") return send(response, 404, { detail: "wrong project" });
    return send(response, 200, { status: "running", phase: "inference", source: { collection: "imagery", record_id: "scene-1" } });
  }
  if (scenario === "unavailable") return send(response, 503, { detail: "GPU admission controls are not configured" });
  const policy = policies.get(scenario) ?? { revision: 1, enabled: true };
  policies.set(scenario, policy);
  if (request.method === "PATCH") {
    if (request.headers.origin !== (process.env.GEONEMO_TEST_CONSOLE_URL ?? "http://127.0.0.1:3199")) return send(response, 403, { detail: "invalid request origin" });
    if (scenario === "reader" || scenario === "forbidden") return send(response, 403, { detail: "insufficient_scope" });
    let raw = "";
    for await (const chunk of request) raw += chunk;
    const body = JSON.parse(raw);
    if (body.revision !== policy.revision || scenario === "conflict") return send(response, 409, { detail: "GPU policy revision conflict" });
    if (typeof body.enabled !== "boolean") return send(response, 422, { detail: "enabled must be boolean" });
    policy.revision += 1;
    policy.enabled = body.enabled;
    return send(response, 200, { revision: policy.revision, applied_revision: policy.revision });
  }
  const now = Date.now() / 1000;
  return send(response, 200, {
    revision: policy.revision, applied_revision: policy.revision, observed_at: now,
    can_manage: scenario !== "reader", history: [], gpus: [{
      uuid: "GPU-clay-fixture", index: 1, model: "NVIDIA H100 NVL",
      selected: true, enabled: policy.enabled, present: true, reserved: true,
      state: policy.enabled ? "enabled" : "draining", sampled_at: now,
      memory_total_bytes: 96 * 1073741824, memory_used_bytes: 2 * 1073741824,
      utilization_percent: 42, temperature_celsius: 45,
      owners: [{ id: "clay", name: "Clay", kind: "embedding_model", model: "clay-v1.5", gpu_process_observed: true }],
      requests: [{ id: "tool-request", uuid: "GPU-clay-fixture", started_at: now,
        metadata: { kind: "tool", tool: "ship_analyze", run_id: "proxy-tool-run", project_id: "coast", agent_id: "coastal-agent" } }],
    }, {
      uuid: "GPU-ci-fixture", index: 7, model: "NVIDIA H100 NVL", selected: false,
      enabled: false, present: true, reserved: false, state: "disabled", sampled_at: now,
      memory_total_bytes: 96 * 1073741824, memory_used_bytes: 8 * 1073741824,
      utilization_percent: 65, temperature_celsius: 50, requests: [],
      owners: [{ id: "ci", name: "CI runner", kind: "external", gpu_process_observed: true }],
    }],
  });
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Offline non-EO lifecycle fixture exercised through the real Console proxy.
let paused = false;
const instance = {
  id: "lifecycle-fixture", name: "Persistent audit", definition_name: "Audit agent",
  agent_id: "audit", deployment_id: "audit-deployment", project_id: "audit-project",
  collections: [], ttl_seconds: null, swarm_name: null, definition_digest: "sha256:" + "a".repeat(64),
  status: "sleeping", can_control: true, event_wakes_available: true,
  execution_contract: "geonemo-agent-execution/v1", specialization: {}, initial_prompt: "Audit changes",
  active_run: null, current_prompt: null, resources: { available: false, reason: "offline_fixture" },
  wake_policy: { catalog_changes: false, gkb_project_changes: false, debounce_seconds: 60, wake_at: null, interval_seconds: null },
};
const taskPage = () => ({ total: 1, paused, items: [{
  id: "audit-task", instance_id: instance.id, activation_id: "audit-activation", key: "audit",
  status: "waiting", input: "Audit changes", checkpoint: {}, attempts: 1, lease_epoch: 1,
  dependencies: [{ kind: "operation", id: "audit-operation" }], receipts: [],
  outputs: [{ label: "Audit output", path: "/gkb/audit" }],
  created_at: "2026-10-10T00:00:00Z", updated_at: "2026-10-10T00:00:00Z",
}] });

export async function agentExecutionFixture(request, response, url) {
  const pathname = url.pathname.replace("/v1/agent-instance-monitoring/", "/v1/agent-instances/");
  const base = "/v1/agent-instances/" + instance.id;
  if (!pathname.startsWith(base)) return false;
  if (!(request.headers.cookie ?? "").includes("geonemo_session=offline-fixture")) {
    response.writeHead(401); response.end(); return true;
  }
  let payload;
  if (pathname === base) payload = { instance, resource_history: [], activities: [] };
  else if (pathname === base + "/history" || pathname === base + "/wakes") payload = { items: [], total: 0, limit: 25, offset: 0 };
  else if (pathname === base + "/execution/tasks") payload = taskPage();
  else if (request.method === "POST" && pathname === base + "/execution/pause") { paused = true; payload = taskPage(); }
  else if (request.method === "POST" && pathname === base + "/execution/resume") { paused = false; payload = taskPage(); }
  else if (request.method === "POST" && pathname === base + "/execution/retry") payload = taskPage();
  else if (request.method === "PUT" && pathname === base + "/wake-policy") {
    let body = ""; for await (const chunk of request) body += chunk;
    instance.wake_policy = JSON.parse(body); payload = instance;
  } else return false;
  response.writeHead(200, { "content-type": "application/json" }); response.end(JSON.stringify(payload)); return true;
}

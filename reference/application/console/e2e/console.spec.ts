// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { expect, test, type Page, type Route } from "@playwright/test";

const discovery = {
  service: "geonemo-services", api_version: "v1", server_version: "0.1.0",
  server_identity: "fake-production", environment: "production",
  environment_label: "Production", trusted_network: true,
  endpoints: { api: "/v1", phoenix: "http://phoenix.test" },
  capabilities: [
    { name: "catalog", available: true, routes: [] },
    { name: "retrieval", available: true, routes: [] },
    { name: "gkb", available: true, routes: [] },
    { name: "media", available: false, routes: [] },
    { name: "status", available: true, routes: [] },
    { name: "mcp", available: true, routes: [] },
    { name: "telemetry", available: true, routes: [] },
    { name: "agent_service", available: true, routes: [] },
    { name: "inference_connections", available: true, routes: [] },
  ],
};

function json(route: Route, body: unknown) {
  return route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(body) });
}

const fixtureInstance = {
  can_control: true, id: "instance-1", name: "Earth observer north", agent_id: "agent-1", definition_name: "Earth observer",
  release_id: "release-1", definition_digest: `sha256:${"a".repeat(64)}`, deployment_id: "deployment-1",
  conversation_id: "conversation-1", initial_prompt: "Inspect north", project_id: "preview", collections: ["imagery"],
  swarm_name: "Coast", ttl_seconds: null, status: "idle", error: null, active_run: null, last_run: null,
  specialization: { system_instructions: "Use north", task_instructions: "Inspect", interaction_modes: ["chat"] },
  resources: { available: false, reason: "not_sampled" }, last_activity: { summary: "catalog_search completed" },
  created_at: "2026-10-01T00:00:00Z", updated_at: "2026-10-01T00:00:00Z",
};

async function fakeServices(page: Page, realModelCatalog = false) {
  await page.context().addCookies([{ name: "geonemo_session", value: "offline-fixture", url: process.env.GEONEMO_TEST_CONSOLE_URL ?? "http://127.0.0.1:3199" }]);
  const external: string[] = [];
  const catalogRequests: Array<Record<string, unknown>> = [];
  const gkbRequests: Array<Record<string, unknown>> = [];
  const contributions: Array<{ body: Record<string, unknown>; key: string | null }> = [];
  const monitoringRequests: string[] = [];
  const launchRequirementRequests: string[] = [];
  page.on("request", request => {
    const url = new URL(request.url());
    const origin = new URL(process.env.GEONEMO_TEST_CONSOLE_URL ?? "http://127.0.0.1:3199").origin;
    if (url.origin !== origin) external.push(request.url());
  });
  await page.route("**/api/services/**", route => {
    const path = new URL(route.request().url()).pathname;
    if (path.includes("/v1/agent-instance-monitoring")) monitoringRequests.push(path);
    if (path.endsWith("/v1/agent-definitions/agent-1/launch-requirements")) {
      launchRequirementRequests.push(path);
      return json(route, { collection_required_tools: ["catalog_search"] });
    }
    if (path.startsWith("/api/services/v1/retrieval/")) return route.continue();
    if (path.startsWith("/api/services/v1/embedding-setups")) return route.continue();
    if (path.endsWith("/v1/embedding-models")) return json(route, { items: [] });
    if (path.endsWith("/v1/auth/me")) return json(route, { id: "fixture-user", name: "Fixture User", scopes: ["services:read", "agents:control"] });
    if (path.endsWith("/v1/inference-gateways")) return json(route, { items: [{ id: "third-gateway", name: "Third gateway", protocol: "openai-compatible", capabilities: {}, model_discovery: true, revision: "fixture" }] });
    if (path.endsWith("/v1/inference-connections")) return json(route, { items: [{ id: "12345678-1234-4234-9234-123456789abc", name: "My private connection", gateway_id: "third-gateway", revision: 1, disabled: false, requires_reconnection: false }] });
    if (path.endsWith("/v1/inference-connections/12345678-1234-4234-9234-123456789abc/model-catalog")) return realModelCatalog ? route.continue() : json(route, { items: [{ id: "Exact/model" }, { id: "Another/model" }] });
    if (path.endsWith("/v1/console/discovery")) return json(route, discovery);
    if (path.endsWith("/v1/console/mcp/catalog")) return json(route, {
      status: "ready",
      catalog: { digest: "sha256:fixture", skill_count: 1, tool_count: 1, resource_template_count: 1 },
      resources: [{ name: "future-skill", title: "Future fixture skill", uri: "skill://future-skill/SKILL.md", mimeType: "text/markdown" }],
      resource_templates: [{ name: "skill-files", uriTemplate: "skill://{skill}/{+path}" }],
      tools: [{ name: "future_tool", title: "Future fixture tool", inputSchema: { type: "object" } }],
    });
    if (path.endsWith("/v1/status")) return json(route, {status:"ready",generated_at:new Date().toISOString(),monitor_stale:false,services:[{service_id:"postgres",display_name:"Postgres",state:"ready",required:true,enabled:true,detail:"ready"}]});
    if (path.includes("/v1/status/services/postgres/history")) {
      const end = new Date();
      const start = new Date(end.getTime() - 60_000);
      return json(route, {service_id:"postgres",items:[{service_id:"postgres",observed_at:end.toISOString(),state:"ready",latency_ms:2,detail:"ready"}],window_start:start.toISOString(),window_end:end.toISOString(),coverage:1,availability:1,proportions:{ready:1},timeline:[{start:start.toISOString(),end:end.toISOString(),state:"ready"}],total:1,limit:100,offset:0});
    }
    if (path.endsWith("/v1/health/ready")) return json(route, {status:"ready",ready:true,observed_at:new Date().toISOString(),checks:[]});
    if (path.endsWith("/v1/agent-definitions")) return json(route, {items:[{id:"agent-1",name:"Earth observer",description:"Interprets approved Earth observation records.",created_at:new Date().toISOString(),channels:{stable:"release-1"},latest_release_id:"release-1",skill_paths:["imagery"],allowed_tools:["catalog_search"],lifecycle:"active",interaction_modes:["chat"],source_revision:"abc12345"}]});
    if (path.endsWith("/v1/agent-instances") || path.endsWith("/v1/agent-instance-monitoring")) return json(route, { items: [fixtureInstance, { ...fixtureInstance, id: "instance-2", name: "Earth observer south", swarm_name: null, status: "working" }], total: 2, limit: 50, offset: 0 });
    if (path.endsWith("/v1/agent-instances/instance-1") || path.endsWith("/v1/agent-instance-monitoring/instance-1")) return json(route, { instance: fixtureInstance, resource_history: [], activities: [] });
    if (path.endsWith("/v1/agent-instances/instance-1/history") || path.endsWith("/v1/agent-instance-monitoring/instance-1/history")) return json(route, { items: [{ run: { id: "run-1", status: "succeeded", created_at: fixtureInstance.created_at }, prompt: "Inspect north", output: "North evidence found" }], total: 1, limit: 25, offset: 0 });
    if (path.endsWith("/v1/deployments")) return json(route, {items:[{id:"deployment-1",agent_id:"agent-1",release_id:"release-1",channel:"stable",project_id:"preview",collections:["imagery"],status:"healthy",expires_at:null,created_at:new Date().toISOString(),updated_at:new Date().toISOString()}]});
    if (path.endsWith("/v1/conversations")) return json(route, {items:[]});
    if (path.endsWith("/v1/agent-monitoring")) return json(route, {generated_at:new Date().toISOString(),items:[{agent:{id:"agent-1",name:"Earth observer",description:"Observer",created_at:new Date().toISOString(),channels:{}},deployment:{id:"deployment-1",agent_id:"agent-1",release_id:"release-1",channel:"stable",project_id:"preview",collections:["imagery"],status:"healthy",expires_at:null,created_at:new Date().toISOString(),updated_at:new Date().toISOString()},last_activity:{id:"activity-1",agent_id:"agent-1",deployment_id:"deployment-1",run_id:"run-1",kind:"tool",name:"catalog_search",status:"succeeded",started_at:new Date().toISOString(),summary:"catalog_search completed"},last_output:"catalog_search completed",error_rate:0,calls:4,input_tokens:240,output_tokens:80,resources:{available:true,sampled_at:new Date().toISOString(),age_seconds:1,sample:{id:"sample-1",agent_id:"agent-1",deployment_id:"deployment-1",observed_at:new Date().toISOString(),cpu_cores:0.5,rss_bytes:1073741824,gpu_utilization_percent:34,gpu_memory_bytes:2147483648}}}]});
    if (path.includes("/v1/status/incidents")) return json(route, {items:[],total:0,limit:50,offset:0});
    if (path.includes("/v1/telemetry/")) return json(route, {items:[{id:"evt_1",timestamp:new Date().toISOString(),component:"api",operation:"read",message:"Fixture event",project_id:"preview",trace_id:"abc"}],total:1,limit:100,offset:0});
    if (path.endsWith("/v1/catalog/collections")) return json(route, {items:[{name:"imagery",record_count:1,status:"ready"}]});
    if (path.endsWith("/v1/catalog/records")) {
      const body = route.request().postDataJSON() as Record<string, unknown>;
      catalogRequests.push(body);
      const footprint = {type:"Polygon",coordinates:[[[-2,1],[2,1],[2,-1],[-2,-1],[-2,1]]]};
      if (body.limit === 500 && body.cursor === "page-2") return json(route, {items:[{id:"record-2",collection:"imagery",text:"Second fixture record",metadata:{platform:"test"},geometry:footprint}],next_cursor:null,total:2});
      return json(route, {items:[{id:"record-1",collection:"imagery",text:"Fixture record",metadata:{platform:"test"},geometry:footprint}],next_cursor:body.limit === 500 ? "page-2" : null,total:body.limit === 500 ? 2 : 1});
    }
    if (path.endsWith("/metadata-fields")) return json(route, {items:[{name:"platform",value_types:["str"],populated:1,sample_values:["test"]}]});
    if (path.endsWith("/stats")) return json(route, {collection:"imagery",record_count:1});
    if (path.endsWith("/v1/catalog/facets")) return json(route, {matched:1,facets:{platform:[{value:"test",count:1}]},coverage:{platform:1}});
    if (path.endsWith("/v1/catalog/ingest-directory")) return route.fulfill({status:200,contentType:"text/event-stream",body:'data: {"type":"progress","current":1,"total":1,"pct":100}\n\ndata: {"type":"done","stats":{"discovered":1,"upserted":1,"skipped":0,"skipped_existing":0,"errors":0,"collection":"imagery"}}\n\n'});
    if (path.endsWith("/v1/gkb/project-summaries")) return json(route, {access_path:"postgres_projection", complete:true, items:[{project_id:"preview",artifact_count:1,indexed_count:1,latest_activity:new Date().toISOString()}]});
    if (path.endsWith("/v1/gkb/relationships")) return json(route, {items:[],complete:true});
    if (path.endsWith("/v1/gkb/timeline-overview")) return json(route, {
      matching_count:2,full_from:"2026-08-01T00:00:00Z",full_before:"2026-08-02T00:00:00Z",
      buckets:[{start:"2026-08-01T00:00:00Z",end:"2026-08-02T00:00:00Z",count:2}],
      access_path:"postgres_projection",freshness:{complete:true,snapshot:"test"},warnings:[],
    });
    if (path.endsWith("/v1/gkb/catalog-page") || path.endsWith("/v1/gkb/map-page")) {
      const body = route.request().postDataJSON() as Record<string, unknown>;
      if (path.endsWith("catalog-page")) gkbRequests.push(body);
      return json(route, {access_path:"postgres_projection",freshness:{complete:true,snapshot:"test",committed:2,indexed:2},previous_cursor:body.cursor ? "previous" : null,next_cursor:body.cursor ? null : "next",rows:[{artifact_id:"gkb_1",content_hash:"a".repeat(64),schema_version:"1.0",title:"Fixture knowledge",summary:"Fixture summary",project_id:"preview",document_type:"finding",kind:"observation",producer:"fixture",visibility:"shared",created_at:"2026-08-01T00:00:00Z",confidence:0.8,geometry_bounds:{boxes:[[-1,-1,1,1]],crosses_antimeridian:false}}]});
    }
    if (path.endsWith("/v1/gkb/artifacts/gkb_1")) return json(route, {artifact_id:"gkb_1",artifact_uri:"gkb://artifact/gkb_1",markdown:"---\ngkb_schema: '1.0'\nartifact_id: gkb_1\nproject_id: preview\ndocument_type: finding\nkind: observation\nvisibility: shared\ntitle: Fixture knowledge\nsummary: Fixture summary\nsource:\n  name: fixture\ncreated_at: '2026-08-01T00:00:00Z'\nconfidence: 0.8\n---\n\n# Fixture knowledge\n\n## Finding\n\nVisible canonical finding.\n\n## Evidence\n\n- `fixture://evidence`\n\n## Limitations\n\n- Synthetic.\n",content_hash:"0".repeat(64),schema_version:"1.0",metadata:{title:"Fixture knowledge",summary:"Fixture summary",project_id:"preview",document_type:"finding",kind:"observation",visibility:"shared",created_at:"2026-08-01T00:00:00Z",confidence:0.8,source:{name:"fixture"}}});
    if (path.endsWith("/v1/gkb/artifacts") && route.request().method() === "POST") {
      const body = route.request().postDataJSON() as Record<string, unknown>;
      contributions.push({ body, key: route.request().headers()["idempotency-key"] ?? null });
      const draft = body.draft as Record<string, unknown>;
      return json(route, {artifact_id:draft.artifact_id,artifact_uri:`gkb://artifact/${draft.artifact_id}`,content_hash:"a".repeat(64),durability:"committed",projection_state:"pending",event_sequence:1,duplicate:false,warnings:[]});
    }
    if (path.endsWith("/visualization")) return json(route, {nodes:[{id:"gkb_1",label:"Fixture knowledge",kind:"finding",project_id:"preview"}],edges:[]});
    if (path.endsWith("/activity")) return json(route, {items:[{artifact_id:"gkb_1",subject:"Fixture knowledge",created_at:new Date().toISOString(),content_hash:"0".repeat(64)}]});
    return route.fulfill({status:404,contentType:"application/json",body:'{"detail":"missing fake"}'});
  });
  return { external, catalogRequests, gkbRequests, contributions, monitoringRequests, launchRequirementRequests };
}

test("all migrated service pages render against deterministic contracts", async ({ page }) => {
  const { external } = await fakeServices(page);
  for (const [path, heading] of [["/","GeoNeMo Services"],["/status","Status"],["/telemetry","Telemetry"],["/skills-tools","Skills & Tools"],["/ingest","Ingest"],["/catalog","Collection"],["/embeddings","Embedding datasets"],["/gkb","GKB knowledge explorer"]] as const) {
    await page.goto(path);
    await expect(page.getByRole("heading", {name: heading, exact: true})).toBeVisible();
  }
  await page.goto("/skills-tools");
  await expect(page.getByText("Future fixture skill")).toBeVisible();
  await expect(page.getByText("Future fixture tool")).toBeVisible();
  await expect(page.getByRole("complementary").getByText("Production-backed development")).toBeVisible();
  const sidebar = page.getByRole("complementary");
  await expect(sidebar.getByRole("link", { name: /Phoenix/ })).toHaveAttribute("href", "http://phoenix.test");
  await expect(sidebar.getByRole("link", { name: /My connections/ })).toHaveAttribute("href", "/settings/connections");
  await expect(sidebar.getByRole("link", { name: /OpenAPI schema/ })).toHaveAttribute("href", "/api/services/openapi.json");
  expect(external).toEqual([]);
});

test("the three agent surfaces are distinct and operational", async ({ page }) => {
  await fakeServices(page);
  await page.goto("/agents/definitions");
  await expect(page.getByRole("heading", { name: "Definitions & launch" })).toBeVisible();
  await expect(page.getByRole("link", { name: /Earth observer/ }).first()).toBeVisible();

  await page.goto("/agents/monitoring");
  await expect(page.getByRole("heading", { name: "Agent monitoring" })).toBeVisible();
  await expect(page.getByText("Available for follow-up").first()).toBeVisible();
  await expect(page.getByText("catalog_search completed")).toHaveCount(0);

  await page.goto("/agents/chat");
  await expect(page.getByRole("heading", { name: "Chat", exact: true })).toBeVisible();
  await expect(page.getByRole("link", { name: /Earth observer north/ })).toHaveAttribute("href", "/agents/chat/conversation-1");
});

test("trace scopes survive navigation and reload while shared work crosses agents", async ({ page }) => {
  await fakeServices(page);
  const identity = { schema_version: 1, environment: "isolated-development", phoenix_project: "dev-agents", project_id: "preview", agent_id: "agent-1", agent_instance_id: "instance-1", release_id: "release-1", deployment_id: "deployment-1", conversation_id: "conversation-1", run_id: "11111111-1111-4111-8111-111111111111" };
  const run = { run_id: identity.run_id, context: identity, status: "succeeded", created_at: fixtureInstance.created_at, trace_available: false, phoenix_url: null, relations: [{ workflow_execution_id: "shared-1" }] };
  const participant = { ...run, run_id: "22222222-2222-4222-8222-222222222222", context: { ...identity, agent_id: "agent-2", agent_instance_id: "instance-2", conversation_id: "conversation-2" } };
  const queries: URLSearchParams[] = [];
  await page.route("**/api/services/v1/agent-traces**", route => {
    const url = new URL(route.request().url());
    if (url.pathname.endsWith("/relations")) return json(route, { run, run_id: run.run_id, relations: run.relations, related_runs: [participant], total: 1, limit: 25, offset: 0 });
    queries.push(url.searchParams);
    return json(route, { items: [run], total: 1, limit: 25, offset: 0 });
  });
  await page.goto("/agents/monitoring?agent_id=agent-1&agent_instance_id=instance-1");
  const history = page.getByRole("region", { name: "Agent execution history" });
  await expect(history.getByText("1 executions in selected scope")).toBeVisible();
  await expect(history.getByText("Unavailable", { exact: true })).toBeVisible();
  await history.getByRole("button", { name: "conversation-1", exact: true }).click();
  await expect(page).toHaveURL(/agent_id=agent-1&agent_instance_id=instance-1&conversation_id=conversation-1/);
  await page.reload();
  await expect(history.getByRole("button", { name: run.run_id, exact: true })).toBeVisible();
  expect(queries.at(-1)?.get("conversation_id")).toBe("conversation-1");
  expect(queries.at(-1)?.get("agent_instance_id")).toBe("instance-1");
  await history.getByRole("button", { name: run.run_id, exact: true }).click();
  await expect(history.getByText("1 related executions across participating agents")).toBeVisible();
  await expect(history.getByRole("button", { name: participant.run_id, exact: true })).toBeVisible();
  await history.getByRole("link", { name: "shared-1", exact: true }).click();
  await expect(page).toHaveURL(/agents\/monitoring\?workflow_execution_id=shared-1$/);
  await expect(history.getByText("1 executions in selected scope")).toBeVisible();
  await expect.poll(() => queries.at(-1)?.get("workflow_execution_id")).toBe("shared-1");
  expect(queries.at(-1)?.has("agent_id")).toBe(false);
});

test("Ingest registers catalog facts before shared embedding generation", async ({ page }) => {
  await fakeServices(page);
  await page.goto("/ingest");
  await page.getByPlaceholder("data/images").fill("preview");
  const request = page.waitForRequest(request => request.url().endsWith("/v1/catalog/ingest-directory"));
  await page.getByRole("checkbox", { name: "Replace existing catalog records" }).check();
  await page.getByRole("button", { name: "Ingest", exact: true }).click();
  expect((await request).postDataJSON()).toEqual({ path: "preview", batch_size: 16, replace_existing: true });
  await expect(page.getByText("Ingest complete")).toBeVisible();
  await expect(page.getByText("imagery", { exact: true })).toBeVisible();
  await expect(page.getByText("Embedded", { exact: true })).toHaveCount(0);
  await expect(page.getByRole("main").getByRole("link", { name: "Embeddings", exact: true })).toHaveAttribute("href", "/embeddings");
});

test("definition selectors discover exact models and save tools and packaged skills", async ({ page }) => {
  const state = await fakeServices(page, true);
  const saved: Array<Record<string, unknown>> = [];
  const digest = `sha256:${"a".repeat(64)}`;
  const definition = {
    agent: { id: "agent-1", name: "Definition guide", description: "Fixture guide" },
    description: "Fixture guide", system_instructions: "Inspect approved imagery.",
    task_instructions: "", model_id: "retired-model", temperature: 0,
    skills: ["./workspace/skills/geonemo-imagery-discovery"], allowed_tools: ["catalog_search"],
    timeout_seconds: 300, max_turns: 24, lifecycle: "active", interaction_modes: ["chat"],
    native_fields: {}, release_id: "release-1", definition_digest: digest, custom: false,
  };
  await page.route("**/api/services/v1/agent-definitions/agent-1", (route) => json(route, definition));
  await page.route("**/api/services/v1/agent-definitions/agent-1/copy", (route) => {
    const body = route.request().postDataJSON(); saved.push(body.specialization);
    return json(route, { ...definition, ...body.specialization, agent: { ...definition.agent, id: "copied", name: body.name } });
  });
  await page.route("**/api/services/v1/agent-definitions/agent-1/editor-options", (route) => {
    return json(route, {
      model_ids: ["nvidia/approved"],
      skills: ["./workspace/skills/geonemo-imagery-discovery", "./workspace/skills/geonemo-report-generation"],
      tools: ["catalog_search", "render_report"],
      tool_skill_requirements: { render_report: "./workspace/skills/geonemo-report-generation" },
    });
  });
  await page.route("**/api/services/v1/agents/agent-1/releases", (route) => json(route, { items: [{ id: "release-1", sequence: 1 }] }));
  await page.route("**/api/services/v1/agents/agent-1/deployments", (route) => json(route, { items: [] }));
  await page.goto("/agents/definitions/agent-1");
  await page.getByLabel("Gateway", { exact: true }).selectOption("third-gateway");
  await page.getByLabel("My connection", { exact: true }).selectOption("12345678-1234-4234-9234-123456789abc");
  await expect(page.getByRole("option", { name: "Exact/model", exact: true })).toHaveAttribute("value", "Exact/model");
  await expect(page.getByRole("option", { name: "Exact/embedding", exact: true })).toHaveCount(0);
  await expect(page.getByLabel("Temperature", { exact: true })).toHaveValue("0.3");

  await expect(page.getByRole("button", { name: "Save as reusable definition" })).toBeDisabled();
  await page.getByLabel("Filter models").fill("exact");
  await expect(page.getByRole("option", { name: "Another/model" })).toHaveCount(0);
  await page.getByLabel("Model ID", { exact: true }).selectOption("Exact/model");
  const refreshed = page.waitForRequest((request) => request.url().endsWith("/model-catalog?refresh=true"));
  await page.getByRole("button", { name: "Refresh models", exact: true }).click();
  await refreshed;
  await expect(page.getByLabel("Model ID", { exact: true })).toHaveValue("Exact/model");
  await page.getByRole("button", { name: "Allowed tools", exact: true }).click();
  await page.getByLabel("Search allowed tools").fill("report");
  await page.getByRole("checkbox", { name: "render_report", exact: true }).check();
  await page.getByLabel("Search allowed tools").press("Escape");
  await expect(page.getByText("Select geonemo-report-generation to use render_report.")).toBeVisible();
  await expect(page.getByRole("button", { name: "Save as reusable definition" })).toBeDisabled();
  await page.getByRole("button", { name: "Skills", exact: true }).click();
  await page.getByLabel("Search skills").fill("REPORT");
  await page.getByRole("checkbox", { name: "geonemo-report-generation", exact: true }).check();
  await page.getByLabel("Search skills").press("Escape");
  await page.getByLabel("New reusable definition name").fill("custom-observer");
  await page.getByRole("button", { name: "Save as reusable definition" }).click();
  await expect(page.getByText(/Reusable definition custom-observer saved/)).toBeVisible();
  expect(saved).toEqual([expect.objectContaining({
    model_id: "Exact/model", temperature: 0.3,
    skills: ["./workspace/skills/geonemo-imagery-discovery", "./workspace/skills/geonemo-report-generation"],
    allowed_tools: ["catalog_search", "render_report"], lifecycle: "active",
    expected_definition_digest: digest,
  })]);
  expect(state.launchRequirementRequests).toContain("/api/services/v1/agent-definitions/agent-1/launch-requirements");
  expect(state.external).toEqual([]);
  const path = "/api/services/v1/inference-connections/12345678-1234-4234-9234-123456789abc/model-catalog?refresh=true";
  expect((await page.request.post(path)).status()).toBe(404);
  await page.context().clearCookies();
  expect((await page.request.get(path)).status()).toBe(401);

});

test("Catalog globe follows every footprint cursor without external map requests", async ({ page }) => {
  const state = await fakeServices(page);
  await page.goto("/catalog?view=globe");
  await expect(page.getByText("Entire matching catalog loaded")).toBeVisible();
  await expect(page.getByText("2 loaded")).toBeVisible();
  expect(state.catalogRequests.filter(request => request.limit === 500).map(request => request.cursor ?? null)).toEqual([null, "page-2"]);
  expect(state.external).toEqual([]);
});

test("GKB world view renders real coastlines and supports zoom, rotation, fit, and reset", async ({ page }, testInfo) => {
  await page.emulateMedia({ reducedMotion: "reduce" });
  const state = await fakeServices(page);
  await page.route("**/api/services/v1/gkb/map-page", route => json(route, {
    access_path: "postgres_projection", freshness: {complete: true, snapshot: "test"},
    next_cursor: null, previous_cursor: null,
    rows: [{artifact_id: "gkb_1", content_hash: "a".repeat(64), schema_version: "1.0",
      title: "Gulf fixture", summary: "", project_id: "preview", document_type: "finding",
      kind: "observation", producer: "fixture", visibility: "shared", confidence: 0.8,
      created_at: "2026-08-01T00:00:00Z", geometry_bounds: {
        boxes: [[54, 24, 57, 26]], crosses_antimeridian: false,
      }}],
  }));
  const localMapRequests: string[] = [];
  page.on("request", request => {
    if (/\/maps\/|\/vendor\/maplibre\//.test(request.url())) localMapRequests.push(request.url());
  });
  const errors: string[] = [];
  page.on("pageerror", error => errors.push(error.message));
  await page.goto("/gkb?view=map");
  const globe = page.getByRole("application", { name: "Interactive GKB artifact globe" });
  await expect(globe).toBeVisible();
  await expect(page.getByRole("button", { name: "Zoom in", exact: true })).toBeEnabled();
  await expect.poll(() => localMapRequests.some(url => url.endsWith("/maps/ne_110m_land.geojson"))).toBe(true);
  await expect.poll(() => localMapRequests.some(url => url.endsWith("/vendor/maplibre/maplibre-gl-worker.mjs"))).toBe(true);
  const canvas = globe.locator("canvas");
  // Viewport data arrives after globe initialization and its debounced query.
  await expect(page.getByRole("button", {name:/Gulf fixture/})).toBeVisible();
  // Wait for the initial world-reset transition and local coastline rendering.
  await page.getByRole("button", { name: "World overview", exact: true }).click();
  const worldCamera = new URL(page.url()).searchParams.get("map_camera");
  expect(worldCamera).not.toBeNull();
  const world = await canvas.screenshot({ path: testInfo.outputPath("world.png") });
  await testInfo.attach("GKB world overview", { body: world, contentType: "image/png" });
  await page.getByRole("button", { name: "Zoom in", exact: true }).click();
  await expect.poll(async () => (await canvas.screenshot()).equals(world)).toBe(false);
  await page.getByRole("button", { name: "World overview", exact: true }).click();
  // Viewport refreshes can repaint footprints; assert the restored camera exactly.
  await expect.poll(() => new URL(page.url()).searchParams.get("map_camera")).toBe(worldCamera);
  await page.getByRole("button", { name: "Zoom out", exact: true }).click();
  await expect.poll(async () => (await canvas.screenshot()).equals(world)).toBe(false);
  await page.getByRole("button", { name: "World overview", exact: true }).click();
  // Viewport refreshes can repaint footprints; assert the restored camera exactly.
  await expect.poll(() => new URL(page.url()).searchParams.get("map_camera")).toBe(worldCamera);
  const bounds = (await canvas.boundingBox())!;
  await page.mouse.move(bounds.x + bounds.width / 2, bounds.y + bounds.height / 2);
  await page.mouse.down();
  await page.mouse.move(bounds.x + bounds.width / 2 + 120, bounds.y + bounds.height / 2 + 40, { steps: 10 });
  await page.mouse.up();
  await page.mouse.move(0, 0);
  await expect.poll(async () => (await canvas.screenshot()).equals(world)).toBe(false);
  await page.getByRole("button", { name: "Fit loaded extents", exact: true }).click();
  const fitted = await canvas.screenshot({ path: testInfo.outputPath("fitted.png") });
  expect(fitted.equals(world)).toBe(false);
  await testInfo.attach("GKB fitted extents", { body: fitted, contentType: "image/png" });
  await canvas.click({ position: { x: bounds.width / 2, y: bounds.height / 2 } });
  await expect(page.getByRole("button", { name: /Gulf fixture/ })).toHaveAttribute("aria-pressed", "true");
  await page.getByRole("button", { name: "World overview", exact: true }).click();
  await page.setViewportSize({ width: 460, height: 900 });
  await page.getByRole("button", { name: "World overview", exact: true }).click();
  const narrowWorld = await canvas.screenshot({ path: testInfo.outputPath("narrow-world.png") });
  await canvas.hover();
  await page.mouse.wheel(0, -300);
  await expect.poll(async () => (await canvas.screenshot()).equals(narrowWorld)).toBe(false);
  expect(state.external).toEqual([]);
  expect(errors).toEqual([]);
});

test("GKB adapter supports filters, both cursor directions, detail, visualization, and contribution", async ({ page }) => {
  const state = await fakeServices(page);
  await page.goto("/gkb");
  await expect(page.getByText("Fixture knowledge").first()).toBeVisible();
  const project = page.getByRole("combobox", { name: "Project" });
  await project.fill("preview");
  await expect(project).toHaveValue("preview");
  await page.getByRole("combobox", { name: "Sort" }).selectOption("created_asc");
  await expect.poll(() => state.gkbRequests.at(-1)?.sort).toBe("created_asc");
  await page.getByRole("button", { name: "Next", exact: true }).first().click();
  await expect.poll(() => state.gkbRequests.at(-1)?.cursor).toBe("next");
  await page.getByRole("button", { name: "Previous" }).first().click();
  await expect.poll(() => state.gkbRequests.at(-1)?.cursor).toBe("previous");

  await page.getByRole("button", { name: "Timeline" }).click();
  await expect(page.getByRole("list",{name:"Selectable chronological artifacts"}).getByRole("button", { name: /Fixture knowledge/ })).toBeVisible();

  await page.goto("/gkb/gkb_1");
  await expect(page.getByText("Visible canonical finding.", { exact: true })).toBeVisible();
  await expect(page.getByText("Synthetic.", { exact: true })).toBeVisible();

  await page.goto("/gkb");
  await page.getByText("Contribute knowledge").click();
  await page.getByLabel("Project ID", { exact: true }).fill("preview");
  await page.getByLabel("Title", { exact: true }).fill("Contributed fixture");
  await page.getByLabel("Summary", { exact: true }).fill("A bounded contribution.");
  await page.getByLabel("Finding", { exact: true }).fill("A contributed finding.");
  await page.getByRole("button", { name: "Contribute artifact" }).click();
  await expect(page.getByRole("status").filter({ hasText: "Canonical artifact committed" })).toBeVisible();
  expect(state.contributions).toHaveLength(1);
  expect(state.contributions[0].key).toMatch(/^gkb-contribution:/);
  expect(state.contributions[0].body).toHaveProperty("draft.project_id", "preview");
});

test("GKB publication refreshes cached rows after bounded indexing lag", async ({ page }) => {
  const state = await fakeServices(page);
  let requests = 0;
  let pending = true;
  await page.route("**/api/services/v1/gkb/catalog-page", route => {
    requests++;
    const publication = state.contributions[0]?.body.draft as Record<string, unknown> | undefined;
    const published = Boolean(publication);
    const indexed = published && !pending;
    const row = {artifact_id: "gkb_1", content_hash: "a".repeat(64), schema_version: "1.0",
      title: "Fixture knowledge", summary: "Fixture summary", project_id: "preview",
      document_type: "finding", kind: "observation", producer: "fixture", visibility: "shared",
      created_at: "2026-08-01T00:00:00Z", confidence: 0.8};
    const rows = indexed ? [row, {...row, artifact_id: publication!.artifact_id,
      title: publication!.title, summary: publication!.summary}] : [row];
    if (published) pending = false;
    return json(route, {access_path: "postgres_projection", rows,
      freshness: {complete: !published || indexed, committed: published ? 2 : 1,
        indexed: indexed ? 2 : 1, snapshot: indexed ? "new" : "old"},
      next_cursor: null, previous_cursor: null});
  });
  await page.goto("/gkb");
  await expect(page.getByText("Fixture knowledge").first()).toBeVisible();
  expect(requests).toBe(1);
  await page.getByText("Contribute knowledge").click();
  await page.getByLabel("Project ID", {exact: true}).fill("preview");
  await page.getByLabel("Title", {exact: true}).fill("Newly indexed finding");
  await page.getByLabel("Summary", {exact: true}).fill("Publication cache refresh fixture.");
  await page.getByLabel("Finding", {exact: true}).fill("Synthetic new evidence.");
  await page.getByRole("button", {name: "Contribute artifact"}).click();
  await expect(page.getByRole("status").filter({hasText: "Canonical artifact committed"})).toBeVisible();
  await expect(page.getByRole("link", {name: "Newly indexed finding", exact: true})).toBeVisible();
  expect(requests).toBeGreaterThanOrEqual(3); // Initial page, invalidation, indexed refresh.
});

test("GKB warm tabs and page revisits reuse browse data and renderer initialization", async ({ page }, testInfo) => {
  // This stress scenario performs 100 real tab switches. Budget their cumulative
  // runner time separately so a single stuck action still fails promptly.
  test.setTimeout(120_000);
  page.setDefaultTimeout(10_000);
  // Cache freshness uses Date.now; renderer timings and action deadlines must
  // keep advancing normally even when a slow runner needs over 30 seconds.
  const cacheTime = Date.now();
  await page.clock.setFixedTime(cacheTime);
  const state = await fakeServices(page);
  const requests: string[] = [];
  page.on("request", request => {
    const path = new URL(request.url()).pathname;
    if (/project-summaries|relationships|catalog-page|maplibre-gl-worker/.test(path)) requests.push(path);
  });
  await page.goto("/gkb");
  await expect(page.getByText("Fixture knowledge").first()).toBeVisible();
  expect(state.gkbRequests).toHaveLength(1);
  await page.getByRole("button", {name: "Next", exact: true}).first().click();
  await expect.poll(() => state.gkbRequests.at(-1)?.cursor).toBe("next");
  await page.evaluate(() => {
    const measurements: Record<string, number[]> = {};
    (window as Window & {gkbNavigationTimings?: Record<string, number[]>}).gkbNavigationTimings = measurements;
    document.querySelector('[aria-label="GKB explorer views"]')!.addEventListener("click", event => {
      const button = (event.target as HTMLElement).closest("button");
      if (!button) return;
      const name = button.textContent!.trim();
      const start = performance.now();
      requestAnimationFrame(() => requestAnimationFrame(() => {
        (measurements[name] ??= []).push(performance.now() - start);
      }));
    });
  });
  const times: Record<string, number[]> = {};
  for (let cycle = 0; cycle < 20; cycle++) {
    for (const name of ["Graph", "Hierarchy", "Timeline", "Map", "Catalog"]) {
      const start = performance.now();
      await page.getByRole("button", {name, exact: true}).click();
      await expect(page.getByRole("button", {name, exact: true})).toHaveAttribute("aria-current", "page");
      if (name === "Graph") await expect(page.getByRole("button", {name: "Zoom in", exact: true})).toBeVisible();
      if (name === "Map") await expect(page.getByRole("button", {name: "Zoom in", exact: true})).toBeVisible();
      (times[name] ??= []).push(performance.now() - start);
    }
  }
  expect(state.gkbRequests).toHaveLength(3);
  expect(requests.filter(path => path.endsWith("relationships"))).toHaveLength(1);
  expect(requests.filter(path => path.endsWith("project-summaries"))).toHaveLength(1);
  expect(requests.filter(path => path.endsWith("maplibre-gl-worker.mjs"))).toHaveLength(1);
  await page.getByRole("complementary").getByRole("link", {name: "Status", exact: true}).click();
  await expect(page.getByRole("heading", {name: "Status", exact: true})).toBeVisible();
  await page.getByRole("complementary").getByRole("link", {name: "GKB", exact: true}).click();
  await expect(page.getByText("Fixture knowledge").first()).toBeVisible();
  // Catalog pages and independent timeline details are cached across departure.
  expect(state.gkbRequests).toHaveLength(3);
  expect(requests.filter(path => path.endsWith("project-summaries"))).toHaveLength(1);
  // Expired data should still refetch. Advance freshness deliberately rather
  // than relying on the stress loop's machine-dependent wall-clock duration.
  await page.clock.setFixedTime(cacheTime + 31_000);
  await page.getByRole("complementary").getByRole("link", {name: "Status", exact: true}).click();
  await expect(page.getByRole("heading", {name: "Status", exact: true})).toBeVisible();
  await page.getByRole("complementary").getByRole("link", {name: "GKB", exact: true}).click();
  await expect(page.getByText("Fixture knowledge").first()).toBeVisible();
  await expect.poll(() => state.gkbRequests.length).toBe(4);
  await expect.poll(() => requests.filter(path => path.endsWith("project-summaries")).length).toBe(2);
  const browserTimings = await page.evaluate(() => (window as Window & {gkbNavigationTimings?: Record<string, number[]>}).gkbNavigationTimings);
  await testInfo.attach("gkb-navigation-timings", {body: JSON.stringify({times, browserTimings, requests}), contentType: "application/json"});
});

test("manual launches and follow-ups work without randomUUID and preserve instance history", async ({ page }) => {
  // Trusted-network HTTP browsers provide random bytes but omit secure-context APIs.
  await page.addInitScript(() => {
    Object.defineProperty(globalThis.crypto, "randomUUID", { value: undefined, configurable: true });
    Object.defineProperty(globalThis.crypto, "subtle", { value: undefined, configurable: true });
  });
  const state = await fakeServices(page);
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  const launches: Array<Record<string, unknown>> = [];
  const digest = `sha256:${"a".repeat(64)}`;
  const template = { agent: { id: "agent-1", name: "Observer", lifecycle: "active" }, description: "Observe", system_instructions: "Original instructions", task_instructions: "Collect evidence", model_id: "approved", temperature: 0.2, skills: ["imagery"], allowed_tools: ["catalog_search"], timeout_seconds: 300, max_turns: 24, lifecycle: "active", interaction_modes: ["chat"], native_fields: {}, release_id: "release-1", definition_digest: digest };
  await page.route("**/api/services/v1/agent-definitions/agent-1", (route) => json(route, template));
  await page.route("**/api/services/v1/agent-definitions/agent-1/editor-options", (route) => json(route, { model_ids: ["approved"], skills: ["imagery"], tools: ["catalog_search"] }));
  await page.route("**/api/services/v1/agents/agent-1/releases", (route) => json(route, { items: [{ id: "release-1", sequence: 1 }] }));
  await page.route("**/api/services/v1/agent-instances", (route) => {
    const body = route.request().postDataJSON();
    launches.push(body);
    expect(route.request().headers()["idempotency-key"]).toBeTruthy();
    return route.fulfill({ status: 202, contentType: "application/json", body: JSON.stringify({ instance: { ...fixtureInstance, ...body, id: `launched-${launches.length}`, status: "starting" }, detail_url: "/v1/agent-instances/new" }) });
  });
  await page.goto("/agents/definitions/agent-1");
  await page.getByLabel("Gateway", { exact: true }).selectOption("third-gateway");
  await page.getByLabel("My connection", { exact: true }).selectOption("12345678-1234-4234-9234-123456789abc");
  await page.getByLabel("Model ID", { exact: true }).selectOption("Exact/model");
  await page.getByLabel("Agent name", { exact: true }).fill("North investigator");
  await page.getByLabel("Task prompt", { exact: true }).fill("Inspect north");
  await page.getByLabel("System instructions").fill("Use north evidence");
  await expect(page.getByRole("button", { name: "Launch agent", exact: true })).toBeDisabled();
  await expect(page.getByText("Select at least one imagery collection for this agent’s selected tools.")).toBeVisible();
  await page.getByLabel("Collections", { exact: true }).selectOption("imagery");
  await page.getByRole("button", { name: "Launch agent", exact: true }).click();
  await expect(page.getByRole("button", { name: "Prepare another agent" })).toBeVisible();
  expect(launches).toHaveLength(1);
  await expect(page.getByRole("button", { name: "Launch agent", exact: true })).toBeDisabled();
  await page.getByRole("button", { name: "Prepare another agent" }).click();
  await expect(page.getByLabel("System instructions")).toHaveValue("Original instructions");
  await page.getByLabel("Model ID", { exact: true }).selectOption("Exact/model");
  await page.getByLabel("Agent name", { exact: true }).fill("South investigator");
  await page.getByLabel("Task prompt", { exact: true }).fill("Inspect south");
  await page.getByLabel("System instructions").fill("Use south evidence");
  await page.getByLabel("Collections", { exact: true }).selectOption("imagery");
  await page.getByRole("button", { name: "Launch agent", exact: true }).click();
  await expect.poll(() => launches.length).toBe(2);
  expect(launches[0]).toHaveProperty("specialization.system_instructions", "Use north evidence");
  expect(launches[1]).toHaveProperty("specialization.system_instructions", "Use south evidence");
  await page.goto("/agents/monitoring");
  await expect(page.getByTestId("agent-row-instance-1")).toBeVisible();
  await expect(page.getByTestId("agent-row-instance-2")).toBeVisible();
  await page.getByLabel("Group by").selectOption("swarm");
  await expect(page.getByRole("heading", { name: /Ungrouped/ })).toBeVisible();
  await page.getByRole("link", { name: "View history for Earth observer north" }).click();
  await expect(page.getByText("Use north", { exact: true })).toBeVisible();
  await expect(page.getByText("North evidence found", { exact: true })).toBeVisible();
  expect(state.monitoringRequests).toContain("/api/services/v1/agent-instance-monitoring");
  expect(state.monitoringRequests).toContain("/api/services/v1/agent-instance-monitoring/instance-1/history");
  await expect(page.getByRole("button", { name: /Launch|Stop|Submit/ })).toHaveCount(0);

  const followups: Array<{ body: unknown; key: string | undefined }> = [];
  await page.route("**/api/services/v1/agent-instances/instance-1/tasks", (route) => {
    followups.push({ body: route.request().postDataJSON(), key: route.request().headers()["idempotency-key"] });
    return route.fulfill({
      status: followups.length === 1 ? 503 : 202,
      contentType: "application/json",
      body: JSON.stringify(followups.length === 1 ? { detail: "Temporary follow-up failure" } : { id: "followup-1", status: "queued" }),
    });
  });
  await page.goto("/agents/definitions");
  const agent = page.getByRole("article", { name: "Manage Earth observer north" });
  await agent.getByLabel("Follow-up task for Earth observer north").fill("Inspect the next scene");
  await agent.getByRole("button", { name: "Submit follow-up" }).click();
  await expect(agent.getByRole("alert")).toHaveText("Temporary follow-up failure");
  await agent.getByRole("button", { name: "Submit follow-up" }).click();
  await expect(agent.getByRole("status")).toHaveText("Follow-up queued.");
  expect(followups).toHaveLength(2);
  expect(followups[0].key).toMatch(/^[0-9a-f-]{36}$/);
  expect(followups[1]).toEqual(followups[0]);
  expect(errors).toEqual([]);
  expect(state.external).toEqual([]);
});

test("retired workflow history remains readable without mission scheduling controls", async ({ page }) => {
  await fakeServices(page);
  await page.route("**/api/services/v1/agent-instance-monitoring/instance-1", route => json(route, {instance:{...fixtureInstance,work_mode:"collection_vessel_reports",publication_requested:true},resource_history:[],activities:[]}));
  await page.route("**/api/services/v1/agent-instance-monitoring/instance-1/history**", route => json(route, {items:[{run:{id:"historical",status:"succeeded",created_at:"2026-09-01T00:00:00Z",completed_at:"2026-09-01T00:01:00Z"},prompt:"Historical observation",output:"Retained historical report"}],total:1,limit:25,offset:0}));
  await page.goto("/agents/monitoring/instance-1");
  await expect(page.getByText("Retained historical report", {exact:true})).toBeVisible();
  await expect(page.getByRole("region", {name:"Continuous vessel reports"})).toHaveCount(0);
  await expect(page.getByRole("region", {name:"Agent execution",exact:true})).toHaveCount(0);
});

test("console requires a server-validated session", async ({ page }) => {
  await page.goto("/agents/definitions");
  await expect(page).toHaveURL(/\/login$/);
  await expect(page.getByRole("link", { name: /Sign in/ })).toBeVisible();
});

test("account menu identifies the user and logs out through Services", async ({ page }) => {
  await page.setViewportSize({ width: 1280, height: 650 });
  await fakeServices(page);
  await page.goto("/status");
  const account = page.getByLabel("Account: Fixture User").filter({ visible: true });
  await expect(account).toBeVisible();
  await expect(account).toBeInViewport();
  await account.click();
  await expect(page.getByText("Signed in as").filter({ visible: true })).toBeVisible();
  await expect(page.getByRole("button", { name: "Log out" })).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(page.getByRole("button", { name: "Log out" })).toBeHidden();
  await account.click();
  await page.unroute("**/api/services/**");
  const logout = page.waitForRequest((request) => request.url().endsWith("/v1/auth/logout"));
  await page.getByRole("button", { name: "Log out" }).click();
  expect((await logout).method()).toBe("POST");
  await expect(page).toHaveURL(/\/login$/);
  expect((await page.context().cookies()).some((cookie) => cookie.name === "geonemo_session")).toBe(false);
  await page.goto("/status");
  await expect(page).toHaveURL(/\/login$/);
});

test("account controls remain accessible on a narrow mobile screen", async ({ page }) => {
  await page.setViewportSize({ width: 375, height: 812 });
  await fakeServices(page);
  await page.goto("/status");
  await page.getByLabel("Account: Fixture User").filter({ visible: true }).click();
  await expect(page.getByText("Signed in as").filter({ visible: true })).toBeVisible();
  await expect(page.getByRole("button", { name: "Log out" })).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
});

test("retained originals and Related use exact artifacts without inference through the real proxy", async ({ page }) => {
  await fakeServices(page);
  await page.route("**/api/services/v1/catalog/collections/imagery/records/**", route => json(route, { id: "record-1", collection: "imagery", text: "Fixture record", metadata: {} }));
  const searches: Record<string, unknown>[] = [];
  const jobs: string[] = [];
  page.on("request", request => {
    if (request.url().endsWith("/v1/retrieval/search")) searches.push(request.postDataJSON());
    if (request.url().includes("/v1/retrieval/") && request.url().endsWith("/jobs") && request.method() === "POST") jobs.push(request.url());
  });
  await page.goto("/embeddings/fixture-corpus?tab=explore");
  await page.getByLabel("Embedding browser").getByText("imagery / record-1", { exact: true }).click();
  await page.getByRole("button", { name: "Load original vector", exact: true }).click();
  await expect(page.getByText("2048 components · norm 1.000000")).toBeVisible();
  await page.getByRole("button", { name: "Find similar to this embedding", exact: true }).click();
  await expect(page.getByLabel("Embedding browser")).toContainText("imagery / record-2");
  await page.getByText("Advanced query & snapshot options", { exact: true }).click();
  await page.getByRole("button", { name: "Create complete snapshot" }).click();
  await page.getByLabel("Require current source revisions").check();
  await page.getByRole("button", { name: "Find similar", exact: true }).click();
  await expect(page.getByText(/Snapshot certificate:/)).toBeVisible();
  expect(searches.at(-1)).toEqual(expect.objectContaining({ snapshot_id: "snapshot-fixture", require_current: true, queries: { [`emb-${"a".repeat(64)}`]: { kind: "artifact", artifact_id: "artifact-image" } } }));
  expect(jobs).toEqual([]);
  await page.goto("/catalog");
  await page.getByText("Fixture record", { exact: true }).click();
  await page.getByRole("button", { name: "Related", exact: true }).click();
  await expect(page.getByLabel("Retrieval results")).toContainText("imagery / record-2");
  const related = searches.at(-1);
  expect(related).toEqual(expect.objectContaining({ require_current: true, queries: { [`emb-${"a".repeat(64)}`]: { kind: "artifact", artifact_id: "artifact-image" } } }));
  expect(related).not.toHaveProperty("execution_setup_id");
  const navigation = page.waitForRequest(request => request.url().includes("/v1/catalog/collections/imagery/records/b64.cmVjb3JkLTI"));
  await page.getByRole("button", { name: "Inspect source", exact: true }).click();
  await navigation;
  expect(jobs).toEqual([]);
});

test("retrieval discovery forwards sessions and filters while administration stays blocked", async ({ page }) => {
  await page.context().addCookies([{ name: "geonemo_session", value: "offline-fixture", url: process.env.GEONEMO_TEST_CONSOLE_URL ?? "http://127.0.0.1:3199" }]);
  const resolved = await page.request.post("/api/services/v1/retrieval/sources/resolve", { data: { authority: "catalog", collection: "imagery", source_id: "record-1" } });
  expect(resolved.status()).toBe(200);
  const { source_key } = await resolved.json();
  const list = await page.request.get(`/api/services/v1/retrieval/corpora?limit=1&source_key=${source_key}`);
  expect(list.status()).toBe(200);
  expect((await list.json()).items.map((row: { id: string }) => row.id)).toContain("fixture-corpus");
  const missing = await page.request.get("/api/services/v1/retrieval/corpora?source_key=unknown");
  expect((await missing.json()).items).toEqual([]);
  const denied = await page.request.get("/api/services/v1/retrieval/corpora/denied");
  expect(denied.status()).toBe(403);
  expect((await denied.json()).detail).toBe("corpus access denied");
  const signedOut = await page.request.get("/api/services/v1/retrieval/corpora", { headers: { Cookie: "" } });
  expect(signedOut.status()).toBe(401);
  for (const [method, path] of [["DELETE", "corpora/fixture-corpus"], ["POST", "reset"], ["POST", "corpora/fixture-corpus/reconcile"], ["POST", "corpora/fixture-corpus/imports"]]) {
    expect((await page.request.fetch(`/api/services/v1/retrieval/${path}`, { method })).status()).toBe(404);
  }
});

test("a private execution setup is reusable while browsing stays independent of its lifetime", async ({ page }) => {
  await fakeServices(page);
  const space = `emb-${"a".repeat(64)}`;
  await page.route("**/api/services/v1/embedding-models?include_availability=true", route => json(route, { items: [{ id: "one", name: "Nemotron VL", model_id: "nvidia/nemotron", model_revision: "v2", preprocessing_revision: "1", dimension: 2048, input_types: ["text", "image"], adapter: "nemotron-vl", embedding_space_id: space, requires_connection: true }] }));
  await page.goto("/settings/connections");
  await page.getByLabel("Setup name").fill("My reusable Nemotron");
  await page.getByLabel("Embedding model").selectOption("one");
  await page.getByLabel("My embedding connection").selectOption("12345678-1234-4234-9234-123456789abc");
  await page.getByRole("button", { name: "Save embedding setup", exact: true }).click();
  await expect(page.getByText("Embedding setup saved.", { exact: true })).toBeVisible();
  const list = await page.request.get("/api/services/v1/embedding-setups");
  const setup = (await list.json()).items.find((item: { name: string }) => item.name === "My reusable Nemotron");
  expect(setup.embedding.connection_id).toBe("12345678-1234-4234-9234-123456789abc");
  await page.goto("/embeddings/fixture-corpus?tab=configuration");
  await page.getByLabel("Execution setup", { exact: true }).selectOption(setup.id);
  await page.getByLabel("Corpus source", { exact: true }).selectOption({ label: "imagery / record-1" });
  await expect(page.getByRole("button", { name: "Generate embedding", exact: true })).toBeEnabled();
  await expect(page.getByLabel("My embedding connection")).toHaveCount(0);
  await page.goto("/settings/connections");
  const editor = page.getByRole("article", { name: "Embedding setup My reusable Nemotron", exact: true });
  await editor.getByRole("button", { name: "Edit setup", exact: true }).click();
  await expect(page.getByLabel("My embedding connection")).toHaveValue("12345678-1234-4234-9234-123456789abc");
  await page.getByLabel("Setup name").fill("Renamed Nemotron");
  await page.getByRole("button", { name: "Save embedding setup", exact: true }).click();
  await page.getByRole("article", { name: "Embedding setup Renamed Nemotron", exact: true }).getByRole("button", { name: "Remove setup", exact: true }).click();
  await expect(page.getByText("Embedding setup removed. Stored vectors remain available.", { exact: true })).toBeVisible();
  await page.goto("/embeddings/fixture-corpus?tab=explore");
  await page.getByLabel("Embedding browser").getByText("imagery / record-1", { exact: true }).click();
  await page.getByRole("button", { name: "Load original vector", exact: true }).click();
  await expect(page.getByText("2048 components · norm 1.000000")).toBeVisible();
});

test("saved setup routes forward identity and keep unsupported mutations blocked", async ({ page }) => {
  await page.context().addCookies([{ name: "geonemo_session", value: "offline-fixture", url: process.env.GEONEMO_TEST_CONSOLE_URL ?? "http://127.0.0.1:3199" }]);
  const list = await page.request.get("/api/services/v1/embedding-setups");
  expect(list.status()).toBe(200);
  const signedOut = await page.request.get("/api/services/v1/embedding-setups", { headers: { Cookie: "" } });
  expect(signedOut.status()).toBe(401);
  for (const [method, path] of [["POST", "embedding-setups/reset"], ["PUT", "embedding-setups/saved-default"], ["DELETE", "embedding-setups"], ["GET", "embedding-setups/22222222-2222-4222-8222-222222222222/default"]]) {
    const blocked = await page.request.fetch(`/api/services/v1/${path}`, { method });
    expect(blocked.status()).toBe(404);
    expect((await blocked.json()).detail).toBe("Console route is not allowed");
  }
});

test("captured membership and embedding jobs survive navigation with explicit controls", async ({ page }) => {
  await fakeServices(page);
  const submissions: Record<string, unknown>[] = [];
  page.on("request", request => {
    if (request.url().includes("/v1/retrieval/corpora/") && request.url().endsWith("/jobs") && request.method() === "POST") submissions.push(request.postDataJSON());
  });
  await page.goto("/embeddings");
  await page.getByRole("button", { name: "Create dataset", exact: true }).click();
  await page.getByLabel("New corpus ID").fill("browser-job-corpus");
  await page.getByLabel("Source collection").fill("imagery");
  await page.getByLabel("Source IDs").fill("record-1");
  await page.getByRole("button", { name: "Create corpus", exact: true }).click();
  await expect(page).toHaveURL(/embeddings\/datasets\/browser-job-corpus\?tab=configuration/);
  expect(submissions).toEqual([]);
  await page.getByLabel("Corpus source", { exact: true }).selectOption({ label: "imagery / record-1" });
  await page.getByRole("button", { name: "Generate embedding", exact: true }).click();
  await expect(page.getByText(/Embedding request accepted:/)).toBeVisible();
  await page.getByRole("button", { name: "Generate embedding", exact: true }).click();
  await page.getByRole("tab", { name: "activity", exact: true }).click();
  await expect(page.getByRole("button", { name: "Pause", exact: true })).toHaveCount(1);
  expect(submissions).toHaveLength(2);
  expect(submissions[0].idempotency_key).toBe(submissions[1].idempotency_key);
  await page.getByRole("button", { name: "Pause", exact: true }).click();
  await expect(page.getByRole("button", { name: "Resume", exact: true })).toBeVisible();
  await page.goto("/catalog");
  await page.goto("/embeddings/browser-job-corpus?tab=activity");
  await page.getByRole("button", { name: "Resume", exact: true }).click();
  await expect(page.getByRole("button", { name: "Pause", exact: true })).toBeVisible();
  await page.getByRole("button", { name: "Cancel", exact: true }).click();
  await expect(page.getByText(/cancelled · queued/)).toBeVisible();
  const signedOut = await page.request.get("/api/services/v1/retrieval/corpora/browser-job-corpus/jobs", { headers: { Cookie: "" } });
  expect(signedOut.status()).toBe(401);
});

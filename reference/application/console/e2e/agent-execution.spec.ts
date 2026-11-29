// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { expect, test } from "@playwright/test";

test("a non-EO durable agent exposes waits, outputs and owner controls through the proxy", async ({ page, context }) => {
  await context.addCookies([{ name: "geonemo_session", value: "offline-fixture", url: process.env.GEONEMO_TEST_CONSOLE_URL ?? "http://127.0.0.1:3199" }]);
  await page.goto("/agents/monitoring/lifecycle-fixture");
  const execution = page.getByRole("region", { name: "Agent execution" });
  await expect(execution.getByText("Waiting for operation")).toBeVisible();
  await expect(execution.getByRole("link", { name: "Audit output" })).toHaveAttribute("href", "/gkb/audit");
  await execution.getByRole("button", { name: "Pause", exact: true }).click();
  await expect(execution.getByRole("button", { name: "Resume", exact: true })).toBeVisible();
  await execution.getByRole("button", { name: "Resume", exact: true }).click();
  await expect(execution.getByRole("button", { name: "Pause", exact: true })).toBeVisible();
  await expect(page.getByText("Continuous vessel reports", { exact: true })).toHaveCount(0);
});

test("a failed task explains its cause above configuration even when the agent is idle", async ({ page, context }, testInfo) => {
  await context.addCookies([{ name: "geonemo_session", value: "offline-fixture", url: process.env.GEONEMO_TEST_CONSOLE_URL ?? "http://127.0.0.1:3199" }]);
  const failure = {
    code: "collection_scope_required", stage: "startup",
    summary: "No imagery collection was selected for tools that require one.",
    recovery: "Launch a new agent with at least one imagery collection selected. Retrying this task will keep the same empty collection scope.",
    run_id: "failed-run", trace_id: "trace-fixture", occurred_at: "2026-10-16T20:40:25Z",
  };
  const run = { id: "failed-run", deployment_id: "failed-deployment", status: "failed", created_at: "2026-10-16T20:40:20Z" };
  await page.route("**/api/services/v1/agent-instance-monitoring/failure-fixture", (route) => route.fulfill({ json: {
    instance: {
      id: "failure-fixture", name: "Test Nemo Agent", agent_id: "vessel-observer", definition_name: "Vessel observer",
      deployment_id: "failed-deployment", project_id: "default", collections: [], status: "idle", can_control: false,
      specialization: {}, initial_prompt: "Find imagery and detect vessels", active_run: null, last_run: run,
      resources: { available: false, reason: "not_sampled" }, failure,
    }, resource_history: [], activities: [],
  } }));
  await page.route("**/api/services/v1/agent-instance-monitoring/failure-fixture/history?*", (route) => route.fulfill({ json: {
    items: [{ run, prompt: "Find imagery and detect vessels", failure }], total: 1, limit: 25, offset: 0,
  } }));
  await page.route("**/api/services/v1/agent-traces?*", (route) => route.fulfill({ json: { items: [], total: 0 } }));
  await page.route("**/api/services/v1/agent-definitions?*", (route) => route.fulfill({ json: { items: [] } }));
  await page.goto("/agents/monitoring/failure-fixture");
  const explanation = page.getByRole("alert", { name: "Failure explanation" });
  await expect(explanation.getByText(failure.summary, { exact: true })).toBeVisible();
  await expect(explanation.getByText(failure.recovery)).toBeVisible();
  await expect(explanation.getByText("Failed stage: startup", { exact: false })).toBeVisible();
  await explanation.getByText("Diagnostic details").click();
  await expect(explanation.getByText("Run: failed-run", { exact: false })).toBeVisible();
  await expect(page.getByText("Task failure", { exact: true })).toBeVisible();
  await page.screenshot({ path: testInfo.outputPath("agent-failure.png"), fullPage: true });
});

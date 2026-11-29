// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { expect, test } from "@playwright/test";
import { readFileSync } from "node:fs";

test("queries reviewed concepts and follows exact evidence through the running development service", async ({ page }) => {
  test.skip(!process.env.GEONEMO_LAYER_PROOF || !process.env.GEONEMO_TEST_SESSION, "Requires isolated live layer qualification and dev session");
  const proof = JSON.parse(readFileSync(process.env.GEONEMO_LAYER_PROOF!, "utf8"));
  const base = process.env.GEONEMO_TEST_CONSOLE_URL ?? "http://127.0.0.1:3199";
  await page.context().addCookies([{ name: "geonemo_session", value: process.env.GEONEMO_TEST_SESSION!, url: base }]);
  await page.goto("/catalog");
  const collection = page.locator("select").filter({ has: page.locator(`option[value="${proof.collection}"]`) });
  await collection.selectOption(proof.collection);
  await page.getByText("Explore by meaning", { exact: true }).click();
  await page.getByLabel("Reviewed ontology").selectOption(proof.ontology_version);
  await page.getByLabel("Ontology concept").selectOption("scene");
  await page.getByLabel("Concept property").selectOption("value");
  await page.getByLabel("Property comparison").selectOption("gte");
  await page.getByLabel("Property value type").selectOption("number");
  await page.getByLabel("Property value").fill("3");
  await page.getByLabel("Concept relationship").selectOption("supports");
  await page.getByRole("button", { name: "Search concept", exact: true }).click();
  await expect(page.getByText("1 results · 4 records examined · Source scan complete")).toBeVisible();
  await page.getByText(`${proof.collection}/imagery/scene-1`, { exact: true }).click();
  await expect(page.getByText("Exact source revision: v2")).toBeVisible();
  await expect(page.getByText(/Supporting evidence:/)).toBeVisible();
  await page.getByText("Collection layers", { exact: true }).click();
  await page.getByLabel("Collection layer").selectOption("unfamiliar-spectrometer");
  await expect(page.getByText("scene-1 · source revision v1", { exact: true })).toBeVisible();
});

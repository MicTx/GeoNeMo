// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { readdirSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import config from "./tailwind.config";

const ROOT = import.meta.dirname;
const NOT_UI = new Set(["node_modules", ".next", "e2e", "public", "scripts", "third-party", "test-results"]);

function hasTsx(folder: string): boolean {
  return readdirSync(folder, { withFileTypes: true }).some((entry) =>
    entry.isDirectory() ? hasTsx(join(folder, entry.name)) : entry.name.endsWith(".tsx"));
}

describe("Tailwind content", () => {
  it("scans every folder with console UI, so a moved component keeps its classes", () => {
    const folders = readdirSync(ROOT, { withFileTypes: true })
      .filter((entry) => entry.isDirectory() && !NOT_UI.has(entry.name) && hasTsx(join(ROOT, entry.name)))
      .map((entry) => entry.name);
    expect(folders).toContain("plugins");
    for (const folder of folders) expect(config.content).toContain(`./${folder}/**/*.{ts,tsx}`);
  });
});

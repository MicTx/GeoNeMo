// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { defineConfig } from "@playwright/test";

const containerConsole = process.env.GEONEMO_TEST_CONSOLE_UPSTREAM;

export default defineConfig({
  testDir: "./e2e",
  timeout: 30_000,
  reporter: [["list"], ["junit", { outputFile: "test-results/browser-junit.xml" }]],
  // Keep browser scheduling consistent between local runs and CI.
  workers: 1,
  use: {
    baseURL: process.env.GEONEMO_TEST_CONSOLE_URL ?? "http://127.0.0.1:3199",
    trace: "retain-on-failure",
    launchOptions: { executablePath: process.env.GEONEMO_TEST_BROWSER_PATH, args: ["--enable-unsafe-swiftshader"] },
  },
  webServer: [{ command: "node e2e/auth-fixture.mjs", url: "http://127.0.0.1:3299/health", reuseExistingServer: false },
    containerConsole ? {
      command: "node e2e/console-proxy.mjs",
      url: "http://127.0.0.1:3199/api/config",
      reuseExistingServer: false,
    } : {
      // Build before accepting requests so assertions never race development compilation or HMR.
      command: [
        "npm run build",
        "cp -r public .next/standalone/public",
        "cp -r .next/static .next/standalone/.next/static",
        "GEONEMO_SERVICES_API_URL=http://127.0.0.1:3299 GEONEMO_CONSOLE_ENVIRONMENT=production-backed-development HOSTNAME=127.0.0.1 PORT=3199 node .next/standalone/server.js",
      ].join(" && "),
      url: "http://127.0.0.1:3199/api/config",
      reuseExistingServer: false,
      timeout: 120_000,
    },
  ],
});

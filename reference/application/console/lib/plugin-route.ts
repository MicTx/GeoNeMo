// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { NextResponse } from "next/server";
import { deploymentCapabilities } from "@/lib/deployment-capabilities";
import { pluginEnabled, type ConsolePlugin } from "@/plugins/registry";

/**
 * A plugin's route handler, served only while the deployment provides the plugin's
 * capabilities. Otherwise it answers 404 "not available in this deployment", or 503 when
 * discovery cannot be read, and never calls the handler.
 */
export function pluginRoute<Context>(
  plugin: ConsolePlugin,
  handler: (request: Request, context: Context) => Promise<Response>,
) {
  return async function route(request: Request, context: Context): Promise<Response> {
    const capabilities = await deploymentCapabilities(request);
    if (!capabilities) {
      return NextResponse.json({ detail: `${plugin.title}: deployment capabilities are unavailable` }, { status: 503 });
    }
    if (!pluginEnabled(plugin, capabilities)) {
      return NextResponse.json({ detail: `${plugin.title}: not available in this deployment` }, { status: 404 });
    }
    return handler(request, context);
  };
}

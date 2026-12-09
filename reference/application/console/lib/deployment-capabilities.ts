// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { availableCapabilities } from "@/lib/capabilities";
import { serviceBaseUrl } from "@/lib/runtime";
import { withoutLocaleCookie } from "@/lib/i18n/locale";

const REMEMBER_MS = 30_000;
let remembered: { until: number; capabilities: ReadonlySet<string> } | null = null;

/**
 * The capabilities the deployment provides, read on the server from console discovery
 * with the caller's session, as the authorization proxy reads `v1/auth/me`. Null when
 * discovery cannot be read. Discovery is deployment-wide and non-secret, so a successful
 * read is shared for a short time.
 */
export async function deploymentCapabilities(request: Request): Promise<ReadonlySet<string> | null> {
  const now = Date.now();
  if (remembered && remembered.until > now) return remembered.capabilities;
  const upstream = new URL("v1/console/discovery", `${serviceBaseUrl().toString().replace(/\/$/, "")}/`);
  try {
    const response = await fetch(upstream, {
      headers: { cookie: withoutLocaleCookie(request.headers.get("cookie")) },
      cache: "no-store",
      redirect: "manual",
      signal: AbortSignal.any([request.signal, AbortSignal.timeout(5000)]),
    });
    if (!response.ok) return null;
    const capabilities = availableCapabilities(await response.json());
    remembered = { until: now + REMEMBER_MS, capabilities };
    return capabilities;
  } catch {
    return null;
  }
}

/** Forget the shared result (tests). */
export function forgetDeploymentCapabilities(): void {
  remembered = null;
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { NextResponse } from "next/server";
import { serviceBaseUrl } from "@/lib/runtime";
import { FORWARDED_RESPONSE_HEADERS } from "@/lib/service-proxy-policy";

const ID = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
const ARTIFACT = /^(?:report\.(?:html|md)|manifest\.json|overview\.png|candidate-sheet-[0-9]{3}\.png)$/;

// Keeping the project and run in the path preserves scope for relative image
// URLs in the existing report HTML without cookies or a browser-only header.
// app/vessel-reports/[projectId]/[runId]/[artifact]/route.ts serves it while the plugin
// is enabled.
export async function getReportArtifact(
  request: Request,
  context: { params: Promise<{ projectId: string; runId: string; artifact: string }> },
) {
  const { projectId, runId, artifact } = await context.params;
  if (!ID.test(projectId) || !ID.test(runId) || !ARTIFACT.test(artifact)) {
    return NextResponse.json({ detail: "Report artifact is not allowed" }, { status: 404 });
  }
  const path = `v1/vessel-detection/runs/${runId}/visual-report/artifacts/${artifact}`;
  const upstream = new URL(path, `${serviceBaseUrl().toString().replace(/\/$/, "")}/`);
  const headers = new Headers({ "x-geonemo-project-id": projectId });
  const range = request.headers.get("range");
  if (range) headers.set("range", range);
  try {
    const response = await fetch(upstream, {
      method: "GET",
      headers,
      redirect: "manual",
      cache: "no-store",
      signal: AbortSignal.any([
        request.signal,
        AbortSignal.timeout(artifact === "overview.png" ? 30 * 60_000 : 120_000),
      ]),
    });
    const resultHeaders = new Headers();
    for (const name of FORWARDED_RESPONSE_HEADERS) {
      const value = response.headers.get(name);
      if (value) resultHeaders.set(name, value);
    }
    // The renderer needs inline JS/CSS, but never Console origin privileges.
    if (artifact === "report.html") {
      resultHeaders.append("content-security-policy", "sandbox allow-scripts allow-downloads; default-src 'none'; img-src 'self' data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'; frame-ancestors 'self'");
    }
    resultHeaders.set("x-content-type-options", "nosniff");
    return new NextResponse(response.body, { status: response.status, headers: resultHeaders });
  } catch {
    return NextResponse.json({ detail: "Report artifact is unavailable" }, { status: 503 });
  }
}

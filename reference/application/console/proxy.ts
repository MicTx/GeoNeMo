// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { NextRequest, NextResponse } from "next/server";
import { serviceBaseUrl } from "@/lib/runtime";

export async function proxy(request: NextRequest) {
  const upstream = new URL("v1/auth/me", `${serviceBaseUrl().toString().replace(/\/$/, "")}/`);
  try {
    const response = await fetch(upstream, {
      headers: { cookie: request.headers.get("cookie") ?? "" },
      cache: "no-store", redirect: "manual", signal: AbortSignal.timeout(5000),
    });
    if (response.ok) return NextResponse.next();
    if (response.status === 401) return NextResponse.redirect(new URL("/login", request.url));
  } catch { /* Fail closed when authorization is unavailable. */ }
  return new NextResponse("GeoNeMo authorization is unavailable.", { status: 503 });
}

export const config = {
  matcher: ["/((?!api/|login|_next/static|_next/image|favicon.ico|geonemo-icon.png).*)"],
};

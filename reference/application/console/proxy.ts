// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { NextRequest, NextResponse } from "next/server";
import { serviceBaseUrl } from "@/lib/runtime";
import { LOCALE_COOKIE, resolveLocale, withoutLocaleCookie } from "@/lib/i18n/locale";
import { createLocale } from "@/lib/i18n/messages";

export async function proxy(request: NextRequest) {
  const upstream = new URL("v1/auth/me", `${serviceBaseUrl().toString().replace(/\/$/, "")}/`);
  try {
    const response = await fetch(upstream, {
      headers: { cookie: withoutLocaleCookie(request.headers.get("cookie")) },
      cache: "no-store", redirect: "manual", signal: AbortSignal.timeout(5000),
    });
    if (response.ok) return NextResponse.next();
    if (response.status === 401) return NextResponse.redirect(new URL("/login", request.url));
  } catch { /* Fail closed when authorization is unavailable. */ }
  const locale = resolveLocale(request.cookies.get(LOCALE_COOKIE)?.value, request.headers.get("accept-language"));
  return new NextResponse(createLocale(locale).t("GeoNeMo authorization is unavailable."), {
    status: 503,
    headers: { "content-type": "text/plain; charset=utf-8", "content-language": locale, "cache-control": "no-store" },
  });
}

export const config = {
  matcher: ["/((?!api/|login|_next/static|_next/image|favicon.ico|geonemo-icon.png).*)"],
};

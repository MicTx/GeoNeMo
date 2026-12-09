// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { NextRequest } from "next/server";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { LOCALE_COOKIE } from "@/lib/i18n/locale";
import { proxy } from "./proxy";

const pageURL = "http://console.invalid/gkb";
const backendURL = "http://services.invalid";

beforeEach(() => vi.stubEnv("GEONEMO_SERVICES_API_URL", backendURL));
afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllEnvs();
});

describe("locale at the authorization boundary", () => {
  it("forwards the current session without the UI preference or browser language", async () => {
    const fetcher = vi.spyOn(globalThis, "fetch").mockResolvedValue(new Response(null, { status: 200 }));
    const result = await proxy(new NextRequest(pageURL, {
      headers: { cookie: LOCALE_COOKIE + "=zh-CN; session=fixture", "accept-language": "zh-CN" },
    }));
    expect(result.status).toBe(200);
    expect(fetcher).toHaveBeenCalledOnce();
    expect(String(fetcher.mock.calls[0][0])).toBe(backendURL + "/v1/auth/me");
    expect(fetcher.mock.calls[0][1]?.headers).toEqual({ cookie: "session=fixture" });
  });

  it("retains the existing sign-in redirect", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(new Response(null, { status: 401 }));
    const result = await proxy(new NextRequest(pageURL, { headers: { cookie: LOCALE_COOKIE + "=zh-CN" } }));
    expect(result.status).toBe(307);
    expect(result.headers.get("location")).toBe("http://console.invalid/login");
  });

  it("fails closed with non-cacheable localized text when authorization cannot be checked", async () => {
    vi.spyOn(globalThis, "fetch").mockRejectedValue(new Error("offline upstream fixture"));
    const result = await proxy(new NextRequest(pageURL, { headers: {
      cookie: LOCALE_COOKIE + "=zh-CN", "accept-language": "ja-JP",
    } }));
    expect(result.status).toBe(503);
    expect(result.headers.get("content-language")).toBe("zh-CN");
    expect(result.headers.get("cache-control")).toBe("no-store");
    expect(await result.text()).toBe("GeoNeMo 授权暂不可用。");
  });
});

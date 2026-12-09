// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from "vitest";
import { LOCALES, LOCALE_COOKIE, localeCookie, resolveLocale, withoutLocaleCookie } from "./locale";
import { createLocale } from "./messages";

describe("console locale", () => {
  it("offers exactly English and Simplified Chinese", () => {
    expect([...LOCALES]).toEqual(["en", "zh-CN"]);
  });

  it("gives an explicit, allowed preference priority over the browser and drops other values", () => {
    expect(resolveLocale("zh-CN", "en-US,en;q=0.9")).toBe("zh-CN");
    expect(resolveLocale("es-ES", "en-GB;q=0.2,zh-Hans-CN;q=0.8")).toBe("zh-CN");
    expect(resolveLocale("ja", "zh-CN")).toBe("zh-CN");
    expect(resolveLocale("zh-cn", "en")).toBe("en");
  });

  it("chooses the highest supported quality and preserves order for ties", () => {
    expect(resolveLocale(null, "fr-CA,en-GB;q=0.2,zh-CN;q=0.9")).toBe("zh-CN");
    expect(resolveLocale(undefined, "EN-gb;q=0.8,zh-CN;q=0.8")).toBe("en");
    expect(resolveLocale(null, "zh-Hans-CN;q=0.8,en;q=0.7")).toBe("zh-CN");
  });

  it("falls back for missing, malformed, unsupported or excluded languages", () => {
    expect(resolveLocale()).toBe("en");
    expect(resolveLocale(null, "*;q=1,en;q=0,zh-CN;q=garbage,fr-CA")).toBe("en");
    expect(resolveLocale(null, "zh-Hant,zh-TW;q=0.8")).toBe("en");
    expect(resolveLocale(null, "ja-JP,fr-FR")).toBe("en");
    expect(resolveLocale(null, `${"x".repeat(4097)},zh-CN`)).toBe("en");
  });

  it("keeps the console preference out of upstream requests without touching other cookies", () => {
    const original = "other=A==; test_session=B";
    expect(withoutLocaleCookie(original)).toBe(original);
    expect(withoutLocaleCookie(`${LOCALE_COOKIE}=zh-CN; ${original}; ${LOCALE_COOKIE}=en`)).toBe(original);
    expect(withoutLocaleCookie(`${LOCALE_COOKIE}=zh-CN`)).toBe("");
    expect(localeCookie("zh-CN", true)).toContain("SameSite=Lax; Secure");
    expect(localeCookie("zh-CN", false)).not.toContain("Secure");
  });

  it("uses the locale for messages and presentation without shared state", () => {
    const zh = createLocale("zh-CN");
    const en = createLocale("en");
    expect(zh.t("Language")).toBe("语言");
    expect(zh.date("2026-01-02T01:05:00Z", { timeZone: "UTC", dateStyle: "long" })).toBe("2026年1月2日");
    expect(en.date("2026-01-02T01:05:00Z", { timeZone: "UTC", dateStyle: "long" })).toBe("January 2, 2026");
    expect(en.plural(1)).toBe("one");
    expect(zh.plural(1)).toBe("other");
    expect(en.t("Language")).toBe("Language");
    expect(zh.t("{p1} records", { p1: 1234 })).toContain("1234");
  });
});

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

export const LOCALES = ["en", "zh-CN"] as const;
export type Locale = (typeof LOCALES)[number];
export const DEFAULT_LOCALE: Locale = "en";
export const LOCALE_COOKIE = "geonemo_console_locale";
const ONE_YEAR_SECONDS = 365 * 24 * 60 * 60;

export const LOCALE_NAMES: Record<Locale, string> = { en: "English", "zh-CN": "简体中文" };
export const FORMAT_LOCALES: Record<Locale, string> = { en: "en-US", "zh-CN": "zh-CN" };

export function isLocale(value: unknown): value is Locale {
  return LOCALES.some((locale) => locale === value);
}

function matchLanguage(tag: string): Locale | undefined {
  const [language, ...subtags] = tag.toLowerCase().split("-");
  if (language === "en") return language;
  if (language === "zh") {
    // Do not treat an explicit Traditional Chinese preference as Simplified Chinese.
    if (subtags[0] === "hans") return "zh-CN";
    if (!subtags.some((part) => ["hant", "tw", "hk", "mo"].includes(part))) return "zh-CN";
  }
}

export function resolveLocale(preference?: string | null, languageHeader?: string | null): Locale {
  if (isLocale(preference)) return preference;
  if (!languageHeader || languageHeader.length > 4096) return DEFAULT_LOCALE;

  let best: Locale = DEFAULT_LOCALE;
  let bestQuality = 0;
  for (const item of languageHeader.split(",")) {
    const entry = /^([a-z]{2,8}(?:-[a-z0-9]{1,8})*)(?:\s*;\s*q\s*=\s*(0(?:\.\d{0,3})?|1(?:\.0{0,3})?))?$/i.exec(item.trim());
    if (!entry) continue;
    const quality = entry[2] == null ? 1 : Number(entry[2]);
    if (quality <= bestQuality) continue;
    const locale = matchLanguage(entry[1]);
    if (locale) {
      best = locale;
      bestQuality = quality;
    }
  }
  return best;
}

/** Only the console consumes this preference. Do not pass it to Services. */
export function withoutLocaleCookie(cookie: string | null): string {
  if (!cookie) return "";
  const pairs = cookie.split(";");
  const remaining = pairs.filter((pair) => pair.trimStart().split("=", 1)[0]?.trimEnd() !== LOCALE_COOKIE);
  return remaining.length === pairs.length ? cookie : remaining.map((pair) => pair.trim()).filter(Boolean).join("; ");
}

export function localeCookie(locale: Locale, secure: boolean): string {
  return `${LOCALE_COOKIE}=${locale}; Path=/; Max-Age=${ONE_YEAR_SECONDS}; SameSite=Lax${secure ? "; Secure" : ""}`;
}

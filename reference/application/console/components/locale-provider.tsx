// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import { createContext, useCallback, useContext, useId, useMemo, useState, type ReactNode } from "react";
import { Globe } from "lucide-react";
import { isLocale, localeCookie, LOCALES, LOCALE_NAMES, type Locale } from "@/lib/i18n/locale";
import { createLocale, english, type LocaleFormat } from "@/lib/i18n/messages";

interface LocaleState extends LocaleFormat {
  selectLocale: (locale: Locale) => void;
}

const LocaleContext = createContext<LocaleState>({ ...english, selectLocale: () => {} });

export function LocaleProvider({ initialLocale, children }: { initialLocale: Locale; children: ReactNode }) {
  const [locale, setLocale] = useState(initialLocale);
  const selectLocale = useCallback((next: Locale) => {
    if (!isLocale(next)) return;
    document.cookie = localeCookie(next, window.location.protocol === "https:");
    document.documentElement.lang = next;
    setLocale(next);
  }, []);
  const value = useMemo(() => ({ ...createLocale(locale), selectLocale }), [locale, selectLocale]);
  return (
    <LocaleContext.Provider value={value}>
      <meta name="description" content={value.t("GeoNeMo service operations and data console")} />
      {children}
    </LocaleContext.Provider>
  );
}

export function useLocale(): LocaleState {
  return useContext(LocaleContext);
}

export function LanguageSelector() {
  const { locale, selectLocale, t } = useLocale();
  const id = useId();
  return (
    <div className="flex min-w-0 items-center gap-1.5 text-xs text-muted-foreground">
      <Globe aria-hidden="true" className="h-3.5 w-3.5 shrink-0" />
      <label htmlFor={id} className="sr-only">{t("Language")}</label>
      <select
        id={id}
        value={locale}
        onChange={(event) => {
          if (isLocale(event.target.value)) selectLocale(event.target.value);
        }}
        className="h-8 min-w-0 max-w-full rounded-md border border-border bg-background px-2 text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
      >
        {LOCALES.map((option) => <option key={option} lang={option} value={option}>{LOCALE_NAMES[option]}</option>)}
      </select>
    </div>
  );
}

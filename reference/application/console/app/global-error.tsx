// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import { useEffect, useState } from "react";
import { DEFAULT_LOCALE, LOCALE_COOKIE, resolveLocale } from "@/lib/i18n/locale";
import { createLocale } from "@/lib/i18n/messages";
import "./globals.css";

export default function GlobalError() {
  // When the root layout fails, no request locale or provider is available to this boundary.
  const [locale, setLocale] = useState(DEFAULT_LOCALE);
  useEffect(() => {
    const preference = document.cookie.split(";").map((pair) => pair.trim()).find((pair) => pair.startsWith(LOCALE_COOKIE + "="));
    setLocale(resolveLocale(preference?.slice(LOCALE_COOKIE.length + 1), navigator.languages.join(",")));
  }, []);
  const { t } = createLocale(locale);
  return (
    <html lang={locale} className="dark">
      <body className="p-6">
        <main role="alert" className="space-y-4">
          <h1 className="font-semibold">{t("This page could not be displayed.")}</h1>
          <button type="button" className="rounded border px-4 py-2" onClick={() => window.location.reload()}>{t("Reload the console")}</button>
        </main>
      </body>
    </html>
  );
}

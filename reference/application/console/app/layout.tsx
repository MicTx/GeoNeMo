// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { Metadata } from "next";
import { Shell } from "@/components/shell";
import { QueryProvider } from "@/components/query-provider";
import { LocaleProvider } from "@/components/locale-provider";
import { requestLocale } from "@/lib/i18n/request";
import "uplot/dist/uPlot.min.css";
import "./globals.css";

export const metadata: Metadata = {
  title: "GeoNeMo Services",
  icons: { icon: "/geonemo-icon.png" },
};

export default async function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  const locale = await requestLocale();
  return (
    <html lang={locale} className="dark">
      <body className="h-screen">
        <LocaleProvider initialLocale={locale}>
          <QueryProvider><Shell>{children}</Shell></QueryProvider>
        </LocaleProvider>
      </body>
    </html>
  );
}

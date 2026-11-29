// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { Metadata } from "next";
import { Shell } from "@/components/shell";
import { QueryProvider } from "@/components/query-provider";
import "uplot/dist/uPlot.min.css";
import "./globals.css";

export const metadata: Metadata = {
  title: "GeoNeMo Services",
  description: "GeoNeMo service operations and data console",
  icons: { icon: "/geonemo-icon.png" },
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return <html lang="en" className="dark"><body className="h-screen"><QueryProvider><Shell>{children}</Shell></QueryProvider></body></html>;
}

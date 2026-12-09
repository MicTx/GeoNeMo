// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import Link from "next/link";
import { useLocale } from "@/components/locale-provider";
import { PageShell } from "@/components/PageShell";

export default function NotFound() {
  const { t } = useLocale();
  return (
    <PageShell title={t("Page not found")} description={t("This page may have moved or the address may be incorrect.")}>
      <Link href="/" className="text-sm font-medium text-primary underline">{t("Go to the overview")}</Link>
    </PageShell>
  );
}

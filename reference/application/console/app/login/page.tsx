// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import { useLocale } from "@/components/locale-provider";
export default function LoginPage() {
  const { t } = useLocale();
  return <main className="mx-auto max-w-lg p-8"><h1 className="text-2xl font-semibold">{t("Sign in to GeoNeMo")}</h1><p className="my-4 text-muted-foreground">{t("Use your organization account to access shared services and your private inference connections.")}</p><a className="rounded bg-primary px-4 py-2 text-primary-foreground" href="/api/services/v1/auth/login">{t("Sign in")}</a></main>;
}

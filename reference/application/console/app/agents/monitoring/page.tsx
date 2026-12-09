// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import { useLocale } from "@/components/locale-provider";
import { Suspense } from "react";
import { MonitoringWorkspace } from "@/components/agents/MonitoringWorkspace";
export default function Page() {
  const { t } = useLocale(); return <Suspense fallback={<p>{t("Loading agent monitoring…")}</p>}><MonitoringWorkspace /></Suspense>; }

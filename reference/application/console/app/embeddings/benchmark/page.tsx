// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import { useLocale } from "@/components/locale-provider";
import { PageShell } from "@/components/PageShell";
import { RetrievalBenchmark } from "@/components/RetrievalBenchmark";

export default function EmbeddingBenchmarkPage() {
  const { t } = useLocale();
  return (
    <PageShell
      title={t("Test and benchmark embeddings")}
      description={t("Check a stored fingerprint, then time a small set of searches through the API.")}
    >
      <RetrievalBenchmark />
    </PageShell>
  );
}

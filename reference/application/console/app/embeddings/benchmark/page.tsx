// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { PageShell } from "@/components/PageShell";
import { RetrievalBenchmark } from "@/components/RetrievalBenchmark";

export default function EmbeddingBenchmarkPage() {
  return (
    <PageShell
      title="Test and benchmark embeddings"
      description="Check a stored fingerprint, then time a small set of searches through the API."
    >
      <RetrievalBenchmark />
    </PageShell>
  );
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { DatasetDetail } from "@/components/embeddings/DatasetDetail";

export default async function DatasetPage({ params }: { params: Promise<{ corpusId: string }> }) {
  const { corpusId } = await params;
  return <DatasetDetail corpusId={corpusId} />;
}

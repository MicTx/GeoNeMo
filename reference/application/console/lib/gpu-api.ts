// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { api } from "./api";
import type { components } from "./generated/schema";

export type GpuStatus = components["schemas"]["GpuStatus"];
export type GpuDevice = components["schemas"]["GpuDevice"];
export type GpuRequest = components["schemas"]["GpuRequest"];

export const gpuApi = {
  status: () => api<GpuStatus>("/v1/status/gpus"),
  toolRun: (id: string, project: string) => api<components["schemas"]["VesselDetectionRun"]>(
    `/v1/vessel-detection/runs/${encodeURIComponent(id)}`, {}, project,
  ),
  embeddingJob: (corpus: string, id: string) => api<components["schemas"]["RetrievalJobView"]>(
    `/v1/retrieval/corpora/${encodeURIComponent(corpus)}/jobs/${encodeURIComponent(id)}`,
  ),
  setEnabled: (uuid: string, enabled: boolean, revision: number) =>
    api<components["schemas"]["GpuPolicyReceipt"]>(`/v1/status/gpus/${encodeURIComponent(uuid)}`, {
      method: "PATCH", body: JSON.stringify({ enabled, revision }),
    }),
};

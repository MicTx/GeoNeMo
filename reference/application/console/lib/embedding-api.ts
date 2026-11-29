// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { inferenceRequest } from "./inference-api";

export type EmbeddingSelection = { profile_id: string; connection_id: string | null };
export type EmbeddingProfile = {
  id: string;
  name: string;
  model_id: string;
  model_revision: string;
  preprocessing_revision: string;
  dimension: number;
  input_types: string[];
  adapter: string;
  embedding_space_id: string;
  gateway_id?: string | null;
  requires_connection?: boolean;
  available?: boolean;
  unavailable_reason?: string | null;
};
export const embeddingApi = {
  setups: () => inferenceRequest<EmbeddingSetupList>("embedding-setups"),
  saveSetup: (body: { name: string; embedding: EmbeddingSelection }, id?: string) => inferenceRequest<EmbeddingSetup>(`embedding-setups${id ? `/${encodeURIComponent(id)}` : ""}`, body, id ? "PUT" : "POST"),
  deleteSetup: (id: string) => inferenceRequest<EmbeddingSetupList>(`embedding-setups/${encodeURIComponent(id)}`, undefined, "DELETE"),
  defaultSetup: (id: string) => inferenceRequest<EmbeddingSetupList>(`embedding-setups/${encodeURIComponent(id)}/default`, {}),
  models: () => inferenceRequest<{ items: EmbeddingProfile[] }>("embedding-models?include_availability=true"),
  getDefault: () => inferenceRequest<{ embedding: EmbeddingSelection | null }>("embedding-default"),
  setDefault: (embedding: EmbeddingSelection | null) => inferenceRequest<{ embedding: EmbeddingSelection | null }>("embedding-default", { embedding }, "PUT"),
};

export type EmbeddingSetup = {
  id: string; name: string; embedding: EmbeddingSelection;
  embedding_space_id: string | null; profile_name: string; dimension: number | null;
  input_types: string[]; connection_name: string | null; gateway_name: string | null;
  available: boolean; unavailable_reason: string | null; editable: boolean;
};
export type EmbeddingSetupList = { items: EmbeddingSetup[]; default_setup_id: string | null };

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { LocalError, message } from "@/lib/i18n/messages";

export type Gateway = { id: string; name: string; revision: string; protocol: string; model_discovery: boolean; capabilities: Record<string, boolean | null>; custom?: boolean; base_url?: string | null };
export type Connection = { id: string; name: string; gateway_id: string; revision: number; disabled: boolean; requires_reconnection: boolean; verified_at: number | null; custom_gateway?: boolean; gateway_name?: string | null; gateway_url?: string | null };
export type InferenceModel = { id: string; capabilities?: Record<string, boolean | null> };
export async function inferenceRequest<T>(path: string, body?: unknown, method?: string): Promise<T> {
  const response = await fetch(`/api/services/v1/${path}`, {
    method: method ?? (body === undefined ? "GET" : "POST"),
    headers: body === undefined ? undefined : { "content-type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body), cache: "no-store",
  });
  if (!response.ok) {
    if (response.status === 401) throw new LocalError(message("Sign in to continue."));
    throw new LocalError(message("Request failed ({p1}). Check the connection and try again.", { p1: response.status }));
  }
  return response.status === 204 ? undefined as T : response.json();
}

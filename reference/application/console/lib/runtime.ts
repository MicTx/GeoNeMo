// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

export const ENVIRONMENTS = {
  production: "Production",
  "production-backed-development": "Production-backed development",
  "isolated-development": "Isolated development",
} as const;

export type EnvironmentIdentity = keyof typeof ENVIRONMENTS;

export function environmentIdentity(): EnvironmentIdentity {
  const value = process.env.GEONEMO_CONSOLE_ENVIRONMENT ?? "isolated-development";
  if (!(value in ENVIRONMENTS)) {
    throw new Error(`Unsupported GEONEMO_CONSOLE_ENVIRONMENT: ${value}`);
  }
  return value as EnvironmentIdentity;
}

export function serviceGitSha(): string {
  const value = (process.env.GEONEMO_SERVICES_GIT_SHA ?? "unknown").trim().toLowerCase();
  return /^[0-9a-f]{7,64}$/.test(value) ? value : "unknown";
}

export function serviceBaseUrl(): URL {
  const value = process.env.GEONEMO_SERVICES_API_URL ?? "http://services-api:8000";
  const parsed = new URL(value);
  if (!['http:', 'https:'].includes(parsed.protocol) || parsed.username || parsed.password) {
    throw new Error("GEONEMO_SERVICES_API_URL must be a credential-free HTTP(S) URL");
  }
  return parsed;
}

export function cacheNamespace(environment: string, serverIdentity: string): string {
  return `geonemo-services:${environment}:${serverIdentity}`;
}

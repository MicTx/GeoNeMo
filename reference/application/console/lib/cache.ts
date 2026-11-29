// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { Discovery } from "./types";
import { cacheNamespace } from "./runtime";

export function browserCacheKey(
  consoleEnvironment: string,
  discovery: Discovery,
  key: string,
): string {
  return `${cacheNamespace(consoleEnvironment, discovery.server_identity)}:${key}`;
}

export function cachePreference(consoleEnvironment: string, discovery: Discovery, key: string, value: string): void {
  localStorage.setItem(browserCacheKey(consoleEnvironment, discovery, key), value);
}

export function readPreference(consoleEnvironment: string, discovery: Discovery, key: string): string | null {
  return localStorage.getItem(browserCacheKey(consoleEnvironment, discovery, key));
}

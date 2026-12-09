// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { common } from "./catalogs/common";
import { operations } from "./catalogs/operations";
import { imagery } from "./catalogs/imagery";
import { agents } from "./catalogs/agents";
import { retrieval } from "./catalogs/retrieval";
import { knowledge } from "./catalogs/knowledge";
import { maritime } from "./catalogs/maritime";
import { consoleCopy } from "./catalogs/console-copy";
import { workspaces } from "./catalogs/workspaces";

// Keys are English source strings. Each tuple holds the Simplified Chinese translation.
export const catalog = {
  ...common,
  ...operations,
  ...imagery,
  ...agents,
  ...retrieval,
  ...knowledge,
  ...maritime,
  ...consoleCopy,
  ...workspaces,
} as const satisfies Record<string, readonly [string]>;

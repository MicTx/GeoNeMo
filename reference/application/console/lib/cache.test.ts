// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from "vitest";
import { browserCacheKey } from "./cache";
import type { Discovery } from "./types";

const base = {server_version:"1",api_version:"v1",server_identity:"a",environment:"production",environment_label:"Production",trusted_network:true,endpoints:{},capabilities:[]} satisfies Discovery;
describe("browser cache isolation",()=>{it("includes console environment and server identity",()=>{expect(browserCacheKey("production-backed-development",base,"catalog")).toBe("geonemo-services:production-backed-development:a:catalog");expect(browserCacheKey("production",{...base,server_identity:"b"},"catalog")).not.toBe(browserCacheKey("production",base,"catalog"))})});

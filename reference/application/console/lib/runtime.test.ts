// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from "vitest";
import { cacheNamespace, ENVIRONMENTS, serviceGitSha } from "./runtime";
import { idempotencyKey, newArtifactId } from "./api";

describe("fixed environment and cache identity", () => {
  it("provides immutable badge labels", () => {
    expect(ENVIRONMENTS.production).toBe("Production");
    expect(ENVIRONMENTS["production-backed-development"]).toContain("Production-backed");
  });
  it("isolates caches by environment and server", () => {
    expect(cacheNamespace("production", "a")).not.toBe(cacheNamespace("isolated-development", "a"));
    expect(cacheNamespace("production", "a")).not.toBe(cacheNamespace("production", "b"));
  });
  it("exposes only a validated deployed service Git SHA", () => {
    const original = process.env.GEONEMO_SERVICES_GIT_SHA;
    try {
      process.env.GEONEMO_SERVICES_GIT_SHA = "C82FC32956020A985BFD953CA9F4BDC2801C5723";
      expect(serviceGitSha()).toBe("c82fc32956020a985bfd953ca9f4bdc2801c5723");
      process.env.GEONEMO_SERVICES_GIT_SHA = "private/path/value";
      expect(serviceGitSha()).toBe("unknown");
    } finally {
      if (original === undefined) delete process.env.GEONEMO_SERVICES_GIT_SHA;
      else process.env.GEONEMO_SERVICES_GIT_SHA = original;
    }
  });
  it("generates canonical artifact identifiers", () => {
    expect(newArtifactId(1_700_000_000_000)).toMatch(/^gkb_[0-9A-HJKMNP-TV-Z]{26}$/);
  });
  it("keeps retry keys stable for the same payload", async () => {
    const first = await idempotencyKey("catalog", '{"id":"a"}');
    expect(await idempotencyKey("catalog", '{"id":"a"}')).toBe(first);
    expect(await idempotencyKey("catalog", '{"id":"b"}')).not.toBe(first);
  });
});

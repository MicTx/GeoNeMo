// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { afterEach, describe, expect, it, vi } from "vitest";
import { api, gkbApi, parseCanonicalSections } from "./api";

function response(body: unknown, status = 200) {
  return {
    ok: status >= 200 && status < 300,
    status,
    json: vi.fn().mockResolvedValue(body),
  } as unknown as Response;
}

afterEach(() => vi.unstubAllGlobals());

describe("GKB service adapter", () => {
  it("keeps created and valid-time filters distinct and preserves sort and both cursors", async () => {
    const fetchMock = vi.fn().mockResolvedValue(response({
      access_path: "postgres_projection",
      freshness: {complete: true, committed: 0, indexed: 0, snapshot: "test"},
      previous_cursor: "previous",
      next_cursor: "next",
      total: 3,
      rows: [],
    }));
    vi.stubGlobal("fetch", fetchMock);

    const result = await api.searchGkbArtifacts({
      project_id: "coast",
      created_from: "2026-08-01T00:00:00Z",
      created_to: "2026-08-02T00:00:00Z",
      when_from: "2026-07-01T00:00:00Z",
      when_to: "2026-07-02T00:00:00Z",
      sort: "created_asc",
      cursor: "current",
      limit: 50,
    });

    const request = fetchMock.mock.calls[0][1] as RequestInit;
    expect(JSON.parse(String(request.body))).toEqual(expect.objectContaining({
      created_from: "2026-08-01T00:00:00Z",
      created_to: "2026-08-02T00:00:00Z",
      when_from: "2026-07-01T00:00:00Z",
      when_to: "2026-07-02T00:00:00Z",
      sort: "created_asc",
      cursor: "current",
    }));
    expect(result.previous_cursor).toBe("previous");
    expect(result.next_cursor).toBe("next");
    expect(result.capabilities.complete).toBe(true);
  });

  it("propagates service failures and accepts an empty compact exact-ID page", async () => {
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(response({ detail: "temporarily unavailable" }, 503))
      .mockResolvedValueOnce(response({rows: [], freshness: {complete: true, snapshot: "test"}, access_path: "postgres_projection"}));
    vi.stubGlobal("fetch", fetchMock);

    await expect(api.searchGkbArtifacts({ artifact_id: "gkb_missing" }))
      .rejects.toEqual(expect.objectContaining({ status: 503 }));
    await expect(api.searchGkbArtifacts({ artifact_id: "gkb_missing" }))
      .resolves.toEqual(expect.objectContaining({ rows: [] }));
  });

  it("parses canonical sections without leaking later headings", () => {
    expect(parseCanonicalSections([
      "---", "gkb_schema: '1.0'", "---", "# Finding", "",
      "## Finding", "Observed **change**.", "", "## Evidence", "- `s3://fixture`",
      "", "## Limitations", "- Synthetic.",
    ].join("\n"))).toEqual({
      finding: "Observed **change**.",
      evidence: "- `s3://fixture`",
      limitations: "- Synthetic.",
    });
  });

  it("builds visualization from a compact page and bounded explicit edges", async () => {
    const fetchMock = vi.fn().mockResolvedValueOnce(response({
      access_path: "postgres_projection", freshness: {complete: true, snapshot: "test"},
      next_cursor: "next", rows: [{artifact_id: "gkb_filtered", title: "Filtered", producer: "agent",
        project_id: "coast", geometry_bounds: null, created_at: "2026-08-01T00:00:00Z"}],
    })).mockResolvedValueOnce(response({complete: true, items: [{source_artifact_id: "gkb_filtered",
      target_artifact_id: "gkb_unloaded", relation_type: "supports", confidence: 0.8}]}));
    vi.stubGlobal("fetch", fetchMock);
    const result = await api.visualizeGkbArtifacts({text: "filtered", project_id: "coast", limit: 100});
    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(result.artifacts.map(item => item.artifact_id)).toEqual(["gkb_filtered"]);
    expect(result.relations[0]).toEqual(expect.objectContaining({target_artifact_id: "gkb_unloaded", target_loaded: false}));
    expect(result.complete).toBe(true);
    expect(result.truncated.artifacts).toBe(false);
  });

  it("sends bounded contributions with the caller's stable idempotency key", async () => {
    const fetchMock = vi.fn().mockResolvedValue(response({
      artifact_id: "gkb_contribution",
      artifact_uri: "gkb://artifact/gkb_contribution",
      content_hash: "a".repeat(64),
      durability: "committed",
      projection_state: "pending",
      event_sequence: 1,
      duplicate: false,
      warnings: [],
    }, 201));
    vi.stubGlobal("fetch", fetchMock);

    await gkbApi.contribute({ artifact_id: "gkb_contribution", project_id: "coast" }, "stable-key");

    const request = fetchMock.mock.calls[0][1] as RequestInit;
    expect(new Headers(request.headers).get("Idempotency-Key")).toBe("stable-key");
    expect(JSON.parse(String(request.body))).toEqual({ draft: { artifact_id: "gkb_contribution", project_id: "coast" } });
  });
});

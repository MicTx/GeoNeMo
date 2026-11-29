// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { fireEvent, render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { retrievalApi, type Artifact, type Result, type Space } from "@/lib/retrieval-api";
import { RetrievalSearchPanel } from "./RetrievalSearchPanel";

vi.mock("@/lib/retrieval-api", () => ({ retrievalApi: { search: vi.fn(), snapshot: vi.fn() }, sourceLabel: () => "Example source" }));
const space: Space = { id: "space", model: "clay", dimension: 2, output: "raw", encoding_enabled: true, execution_profile_id: "clay" };
const artifact: Artifact = { artifact_id: "artifact", representation_id: "representation", source: { authority: "catalog", source_id: "scene", revision: "1", media_type: "image/jpeg", metadata_json: "{}" }, recipe_id: "recipe", space_id: "space", locator: {}, vector_digest: "a".repeat(64), dtype: "float32", origin: "geonemo" };
const result: Result = { items: [], profile_id: "profile", manifest_id: null, snapshot_id: null, historical: false, membership_revision: 1, source_watermark: null, coverage: { source_count: 1, eligible_sources: 1, missing_source_spaces: 1, searchable_vectors: 0 }, partial: true, truncated: false, fusion: "reciprocal_rank_fusion" };
function panel(setupId: string | null = null) { render(<RetrievalSearchPanel corpusId="corpus" space={space} profile={{ id: "profile", spaces: [space.id], group_by: "source" }} artifacts={[artifact]} setupId={setupId} />); }

describe("Common retrieval search", () => {
  beforeEach(() => { vi.clearAllMocks(); vi.mocked(retrievalApi.search).mockResolvedValue(result); });
  it("uses artifact references without provider credentials and reports partial coverage", async () => {
    panel(); fireEvent.click(screen.getByRole("button", { name: "Search" }));
    expect(await screen.findByText("Coverage is incomplete. Results cover the available indexed data.")).toBeVisible();
    expect(retrievalApi.search).toHaveBeenCalledWith({ corpus_id: "corpus", profile_id: "profile", queries: { space: { kind: "artifact", artifact_id: "artifact" } }, limit: 20, require_current: false });
    expect(screen.getByText("No searchable matches in this response.")).toBeVisible();
  });
  it("uses the selected setup for text query encoding", async () => {
    panel("my-setup");
    fireEvent.change(screen.getByLabelText("Query type"), { target: { value: "text" } });
    fireEvent.change(screen.getByLabelText("Query text"), { target: { value: "coastal scene" } });
    fireEvent.click(screen.getByRole("button", { name: "Search" }));
    await screen.findByLabelText("Retrieval results");
    expect(retrievalApi.search).toHaveBeenCalledWith(expect.objectContaining({ execution_setup_id: "my-setup", queries: { space: { kind: "text", text: "coastal scene" } } }));
  });
  it("rejects incompatible vectors before invoking the service", async () => {
    panel(); fireEvent.change(screen.getByLabelText("Query type"), { target: { value: "vector" } });
    fireEvent.change(screen.getByLabelText("Query vector"), { target: { value: "[1]" } });
    fireEvent.click(screen.getByRole("button", { name: "Search" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("2 finite numeric components");
    expect(retrievalApi.search).not.toHaveBeenCalled();
  });
  it("passes a published snapshot and explicit currentness to search", async () => {
    vi.mocked(retrievalApi.snapshot).mockResolvedValue({ snapshot_id: "snapshot" });
    panel(); fireEvent.click(screen.getByRole("button", { name: "Create complete snapshot" }));
    await screen.findByText("Complete snapshot published.");
    fireEvent.click(screen.getByLabelText("Search a snapshot"));
    fireEvent.click(screen.getByLabelText("Require current source revisions"));
    fireEvent.click(screen.getByRole("button", { name: "Search" }));
    await screen.findByLabelText("Retrieval results");
    expect(retrievalApi.search).toHaveBeenCalledWith(expect.objectContaining({ snapshot_id: "snapshot", require_current: true }));
  });
  it("preserves an incomplete snapshot rejection as an error", async () => {
    vi.mocked(retrievalApi.snapshot).mockRejectedValue(new Error("Required source/space work is missing"));
    panel(); fireEvent.click(screen.getByRole("button", { name: "Create complete snapshot" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Required source/space work is missing");
    expect(screen.queryByText("Complete snapshot published.")).not.toBeInTheDocument();
  });
});

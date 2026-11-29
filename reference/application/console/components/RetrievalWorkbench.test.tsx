// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { embeddingApi, type EmbeddingSetup } from "@/lib/embedding-api";
import { retrievalApi, type Artifact, type Contracts, type Corpus, type Job } from "@/lib/retrieval-api";
import { TOOLKIT_CAPABILITIES } from "@/lib/capability-fixtures";
import { withCapabilities } from "@/test-utils";
import { RetrievalWorkbench } from "./RetrievalWorkbench";

vi.mock("@/lib/embedding-api", () => ({ embeddingApi: { setups: vi.fn() } }));
vi.mock("@/lib/retrieval-api", () => ({ retrievalApi: { sources: vi.fn(), jobs: vi.fn(), artifacts: vi.fn(), submit: vi.fn(), action: vi.fn(), original: vi.fn() }, sourceLabel: () => "Source one" }));
vi.mock("./RetrievalSearchPanel", () => ({ RetrievalSearchPanel: ({ setupId }: { setupId: string | null }) => <p>Search ready {setupId ?? "without credentials"}</p> }));
const corpus: Corpus = { id: "corpus", maintained: false, automatic: false, revision: 1, counts: { sources: 1 }, source_watermark: null, manifest_id: null };
const contracts: Contracts = { spaces: [{ id: "space", model: "Clay", dimension: 2, output: "raw-cls", encoding_enabled: true, execution_profile_id: "clay" }], profiles: [{ id: "profile", spaces: ["space"], group_by: "source" }] };
const setup: EmbeddingSetup = { id: "setup", name: "My Clay", embedding: { profile_id: "clay", connection_id: null }, embedding_space_id: "space", profile_name: "Clay", dimension: 2, input_types: ["sentinel2"], connection_name: null, gateway_name: "Local", available: true, unavailable_reason: null, editable: true };
const artifact: Artifact = { artifact_id: "artifact", representation_id: "representation", source: { authority: "catalog", source_id: "source", revision: "1", media_type: "image/jpeg", metadata_json: "{}" }, recipe_id: "recipe", space_id: "space", locator: {}, vector_digest: "a".repeat(64), dtype: "float32", dimension: 2, origin: "external" };
const job: Job = { id: "request", corpus_id: "corpus", state: "queued", stage: "queued", error: null, artifact_ids: [] };

describe("Shared corpus workbench", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(embeddingApi.setups).mockResolvedValue({ items: [setup], default_setup_id: setup.id });
    vi.mocked(retrievalApi.sources).mockResolvedValue({ items: [{ source_key: "source-key", source: artifact.source }] });
    vi.mocked(retrievalApi.artifacts).mockResolvedValue({ items: [artifact] });
    vi.mocked(retrievalApi.jobs).mockResolvedValue({ items: [] });
    vi.mocked(retrievalApi.submit).mockResolvedValue(job);
  });
  it("reuses submission intent on retries and starts another attempt only explicitly", async () => {
    render(<RetrievalWorkbench corpus={corpus} contracts={contracts} />);
    await screen.findByText("Search ready setup");
    fireEvent.change(screen.getByLabelText("Corpus source"), { target: { value: "source-key" } });
    await waitFor(() => expect(screen.getByRole("button", { name: "Generate embedding" })).toBeEnabled());
    fireEvent.click(screen.getByRole("button", { name: "Generate embedding" }));
    await screen.findByText("Embedding request accepted: request");
    const first = vi.mocked(retrievalApi.submit).mock.calls[0][1];
    expect(first).toEqual(expect.objectContaining({ source_key: "source-key", space_id: "space", execution_setup_id: "setup" }));
    fireEvent.click(screen.getByRole("button", { name: "Generate embedding" }));
    await waitFor(() => expect(retrievalApi.submit).toHaveBeenCalledTimes(2));
    expect(vi.mocked(retrievalApi.submit).mock.calls[1][1].idempotency_key).toBe(first.idempotency_key);
    await waitFor(() => expect(screen.getByRole("button", { name: "Start another request" })).toBeEnabled());
    fireEvent.click(screen.getByRole("button", { name: "Start another request" }));
    fireEvent.click(screen.getByRole("button", { name: "Generate embedding" }));
    await waitFor(() => expect(retrievalApi.submit).toHaveBeenCalledTimes(3));
    expect(vi.mocked(retrievalApi.submit).mock.calls[2][1].idempotency_key).not.toBe(first.idempotency_key);
  });
  it("links to My connections for execution setups only when the deployment has them", async () => {
    const { unmount } = render(<RetrievalWorkbench corpus={corpus} contracts={contracts} />, { wrapper: withCapabilities() });
    await screen.findByText("Search ready setup");
    expect(screen.getByRole("link", { name: "Configure execution setups" })).toHaveAttribute(
      "href", "/settings/connections#embedding-setups",
    );
    unmount();
    render(<RetrievalWorkbench corpus={corpus} contracts={contracts} />, { wrapper: withCapabilities(TOOLKIT_CAPABILITIES) });
    await screen.findByText("Search ready setup");
    expect(screen.getByLabelText("Execution setup")).toBeInTheDocument();
    expect(screen.queryByRole("link", { name: "Configure execution setups" })).not.toBeInTheDocument();
  });
  it("keeps imported originals available when execution setup discovery fails", async () => {
    vi.mocked(embeddingApi.setups).mockRejectedValue(new Error("Execution unavailable"));
    vi.mocked(retrievalApi.original).mockResolvedValue({ ...artifact, values: [1, 0] });
    const imported = { ...contracts, spaces: contracts.spaces.map(space => ({ ...space, encoding_enabled: false, execution_profile_id: null })) };
    render(<RetrievalWorkbench corpus={corpus} contracts={imported} />);
    expect(await screen.findByText("Search ready without credentials")).toBeVisible();
    fireEvent.click(screen.getByRole("button", { name: "Inspect original" }));
    expect(await screen.findByText("2 components · norm 1.000000")).toBeVisible();
    expect(retrievalApi.submit).not.toHaveBeenCalled();
  });
  it("requires an explicit retry action for ambiguous inference", async () => {
    vi.mocked(retrievalApi.jobs).mockResolvedValue({ items: [{ ...job, state: "paused", error: "AMBIGUOUS_PROVIDER_OUTCOME" }] });
    vi.mocked(retrievalApi.action).mockResolvedValue(job);
    render(<RetrievalWorkbench corpus={corpus} contracts={contracts} />);
    fireEvent.click(await screen.findByRole("button", { name: "Retry inference" }));
    await waitFor(() => expect(retrievalApi.action).toHaveBeenCalledWith("corpus", "request", "resume", true));
  });
});

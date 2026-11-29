// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { fireEvent, render, screen, within } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { embeddingApi } from "@/lib/embedding-api";
import { ALL_CAPABILITIES } from "@/lib/capability-fixtures";
import { retrievalApi, type CorpusSpace } from "@/lib/retrieval-api";
import { withCapabilities } from "@/test-utils";
import { DatasetExplorer } from "./DatasetExplorer";
import { fixtureArtifact, fixtureContracts, fixtureSpace, fixtureSummary } from "./workspace-fixtures";

vi.mock("@/lib/embedding-api", () => ({ embeddingApi: { setups: vi.fn() } }));
vi.mock("@/lib/retrieval-api", async original => ({ ...await original<typeof import("@/lib/retrieval-api")>(), retrievalApi: { artifacts: vi.fn(), snapshots: vi.fn(), sample: vi.fn(), original: vi.fn(), search: vi.fn() } }));

const gkbArtifact = { ...fixtureArtifact, source: { ...fixtureArtifact.source, authority: "gkb", source_id: "gkb_finding" } };
const textSpace: CorpusSpace = { ...fixtureSpace, query_types: ["artifact", "text"] };

function explorer() {
  return <DatasetExplorer summary={fixtureSummary} space={textSpace} contracts={fixtureContracts} />;
}

async function inspectGkbSource() {
  fireEvent.click(await within(await screen.findByLabelText("Embedding browser")).findByText("gkb_finding", { exact: false }));
  await screen.findByRole("button", { name: "Find similar to this embedding" });
}

describe("dataset explorer links", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    window.history.replaceState({}, "", "/embeddings/datasets/issue-20-l2a-full?tab=explore");
    vi.mocked(retrievalApi.artifacts).mockResolvedValue({ items: [gkbArtifact] });
    vi.mocked(retrievalApi.snapshots).mockResolvedValue({ items: [] });
    vi.mocked(embeddingApi.setups).mockResolvedValue({ items: [], default_setup_id: null });
  });

  it("links to My connections and the GKB source when the deployment has them", async () => {
    render(explorer(), { wrapper: withCapabilities() });
    await inspectGkbSource();
    expect(screen.getByRole("link", { name: "Inspect source document" })).toHaveAttribute("href", "/gkb/gkb_finding");
    fireEvent.change(screen.getByLabelText("Query type"), { target: { value: "text" } });
    expect(await screen.findByRole("link", { name: "Configure execution setups" })).toHaveAttribute(
      "href", "/settings/connections#embedding-setups",
    );
  });

  it("shows no link to My connections without inference connections", async () => {
    render(explorer(), { wrapper: withCapabilities(ALL_CAPABILITIES.filter(name => name !== "inference_connections")) });
    await inspectGkbSource();
    expect(screen.getByRole("link", { name: "Inspect source document" })).toHaveAttribute("href", "/gkb/gkb_finding");
    fireEvent.change(screen.getByLabelText("Query type"), { target: { value: "text" } });
    expect(await screen.findByLabelText("Execution setup")).toBeInTheDocument();
    expect(screen.queryByRole("link", { name: "Configure execution setups" })).not.toBeInTheDocument();
  });

  it("shows no link to the GKB source without the GKB", async () => {
    render(explorer(), { wrapper: withCapabilities(ALL_CAPABILITIES.filter(name => name !== "gkb")) });
    await inspectGkbSource();
    expect(screen.queryByRole("link", { name: "Inspect source document" })).not.toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("Query type"), { target: { value: "text" } });
    expect(await screen.findByRole("link", { name: "Configure execution setups" })).toHaveAttribute(
      "href", "/settings/connections#embedding-setups",
    );
  });
});

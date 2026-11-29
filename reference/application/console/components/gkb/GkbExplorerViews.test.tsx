// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { fireEvent, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { QueryClientProvider } from "@tanstack/react-query";
import { renderWithQueries as render } from "@/test-utils";
import { api } from "@/lib/api";
import type { GkbCatalogResponse } from "@/lib/types";
import { GkbCatalog } from "./GkbCatalog";

vi.mock("@/lib/api", async (original) => ({
  ...await original<typeof import("@/lib/api")>(),
  api: {getGkbProjects: vi.fn(), searchGkbArtifacts: vi.fn(), getGkbRelationshipBatches: vi.fn(), getGkbTimelineOverview: vi.fn(), searchGkbMap: vi.fn()},
}));
vi.mock("./GkbGraphView", () => ({GkbGraphView: ({active}: {active: boolean}) =>
  <div data-testid="graph-renderer" data-active={active}>Graph renderer</div>}));
vi.mock("./GkbMapView", () => ({GkbMapView: ({active}: {active: boolean}) =>
  <div data-testid="map-renderer" data-active={active}>Map renderer</div>}));

const page: GkbCatalogResponse = {
  rows: [{artifact_id: "gkb_a", content_hash: "a".repeat(64), schema_version: "1.0",
    project_id: "coast", title: "Coast finding", summary: "", title_truncated: false,
    summary_truncated: false, document_type: "finding", kind: "observation", visibility: "shared",
    confidence: 0.8, source: {name: "agent", name_truncated: false, version: null, version_truncated: false},
    review_state: "unavailable", created_at: "2026-10-01T00:00:00Z", committed_at: null,
    lifecycle_state: "unknown", latest_activity: null, valid_time: {from: null, to: null},
    has_geometry: false, evidence_count: 0, incoming_relation_count: 0, outgoing_relation_count: 0,
    review_count: 0, tag_preview: [], tag_count: 0, place_preview: [], place_count: 0}],
  next_cursor: "next", previous_cursor: null, access_path: "postgres_projection", warnings: [],
  capabilities: {complete: true, pagination: true, supported_filters: [], supported_sorts: [],
    relations: false, reviews: false, diagnostics: false},
};

beforeEach(() => {
  vi.resetAllMocks();
  window.history.replaceState({}, "", "/gkb?project_id=coast");
  vi.mocked(api.getGkbProjects).mockResolvedValue({project_ids: ["coast"], next_cursor: null,
    access_path: "postgres_projection", complete: true, warnings: []});
  vi.mocked(api.searchGkbArtifacts).mockResolvedValue(page);
  vi.mocked(api.getGkbRelationshipBatches).mockResolvedValue({items: [], complete: true});
  vi.mocked(api.getGkbTimelineOverview).mockResolvedValue({matching_count:1, full_from:"2026-10-01T00:00:00Z",full_before:"2026-10-02T00:00:00Z",buckets:[],access_path:"postgres_projection",freshness:{complete:true,snapshot:"test"},warnings:[]});
});
const tab = (name: string) => fireEvent.click(screen.getByRole("button", {name}));

describe("shared compact GKB data", () => {
  it("reuses the page through a tab cycle and keeps graph/map renderers mounted", async () => {
    render(<GkbCatalog />);
    await screen.findByText("Coast finding");
    tab("Graph");
    await screen.findByTestId("graph-renderer");
    await waitFor(() => expect(api.getGkbRelationshipBatches).toHaveBeenCalledTimes(1));
    const graph = screen.getByTestId("graph-renderer");
    tab("Hierarchy"); tab("Map");
    const map = await screen.findByTestId("map-renderer");
    tab("Catalog"); tab("Graph"); tab("Map"); tab("Catalog");
    expect(screen.getByTestId("graph-renderer")).toBe(graph);
    expect(screen.getByTestId("map-renderer")).toBe(map);
    expect(graph).toHaveAttribute("data-active", "false");
    expect(map).toHaveAttribute("data-active", "false");
    expect(api.searchGkbArtifacts).toHaveBeenCalledTimes(1);
    expect(api.getGkbRelationshipBatches).toHaveBeenCalledTimes(1);
  });

  it("preserves a paged cursor across representations and a fresh navigation revisit", async () => {
    const {client, rerender} = render(<GkbCatalog />);
    await screen.findByText("Coast finding");
    fireEvent.click(screen.getAllByRole("button", {name: "Next"})[0]);
    await waitFor(() => expect(api.searchGkbArtifacts).toHaveBeenCalledTimes(2));
    tab("Hierarchy"); tab("Catalog");
    expect(window.location.search).toContain("cursor=next");
    rerender(<QueryClientProvider client={client}><span>Away</span></QueryClientProvider>);
    rerender(<QueryClientProvider client={client}><GkbCatalog /></QueryClientProvider>);
    await screen.findByText("Coast finding");
    expect(api.searchGkbArtifacts).toHaveBeenCalledTimes(2);
    expect(api.getGkbProjects).toHaveBeenCalledTimes(1);
  });

  it("aborts an obsolete filter request and does not show rows from the previous project", async () => {
    let signal: AbortSignal | undefined;
    vi.mocked(api.searchGkbArtifacts).mockImplementationOnce((_request, value) => {
      signal = value;
      return new Promise(() => {});
    });
    render(<GkbCatalog />);
    await waitFor(() => expect(api.searchGkbArtifacts).toHaveBeenCalledTimes(1));
    fireEvent.click(screen.getByRole("button", {name: "Remove Project filter"}));
    await waitFor(() => expect(api.searchGkbArtifacts).toHaveBeenCalledTimes(2));
    expect(signal?.aborted).toBe(true);
  });
});

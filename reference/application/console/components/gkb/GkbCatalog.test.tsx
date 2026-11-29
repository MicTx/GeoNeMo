// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { renderWithQueries as render } from "@/test-utils";
import { fireEvent, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { api } from "@/lib/api";
import type { GkbCatalogResponse } from "@/lib/types";
import { GkbCatalog } from "./GkbCatalog";

vi.mock("@/lib/api", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/api")>(),
  api: {
    getGkbProjects: vi.fn(),
    searchGkbArtifacts: vi.fn(),
    getGkbRelationships: vi.fn().mockResolvedValue({items: [], complete: true}),
    getGkbRelationshipBatches: vi.fn().mockResolvedValue({items: [], complete: true}),
  },
}));

const response: GkbCatalogResponse = {
  rows: [
    {
      artifact_id: "gkb_01J00000000000000000000000",
      content_hash: "a".repeat(64),
      schema_version: "1.0",
      project_id: "coast",
      document_type: "finding",
      kind: "observation",
      visibility: "private",
      confidence: 0.75,
      source: {
        name: "shoreline-agent",
        name_truncated: false,
        version: "1.0",
        version_truncated: false,
      },
      review_state: "reviewed",
      title: "Shoreline moved inland",
      title_truncated: false,
      summary: "A bounded developer summary.",
      summary_truncated: false,
      created_at: "2026-07-30T12:00:00Z",
      committed_at: "2026-07-30T12:01:00Z",
      latest_activity: {
        at: "2026-07-30T12:02:00Z",
        kind: "review",
        related_artifact_id: "gkb_01J00000000000000000000001",
      },
      lifecycle_state: "current",
      valid_time: { from: null, to: null },
      has_geometry: true,
      evidence_count: 1,
      incoming_relation_count: 2,
      outgoing_relation_count: 1,
      review_count: 1,
      tag_preview: ["shoreline"],
      tag_count: 1,
      place_preview: ["Cape One"],
      place_count: 1,
      relevance: 0.8,
    },
  ],
  next_cursor: "next-token",
  previous_cursor: null,
  access_path: "postgres_projection",
  capabilities: {
    complete: true,
    pagination: true,
    supported_filters: ["text", "project_id"],
    supported_sorts: ["relevance"],
    relations: true,
    reviews: true,
    diagnostics: true,
  },
  warnings: [],
};

describe("GKB catalog", () => {
  beforeEach(() => {
    vi.mocked(api.getGkbProjects).mockReset();
    vi.mocked(api.searchGkbArtifacts).mockReset();
    localStorage.clear();
    window.history.replaceState({}, "", "/gkb?text=shoreline&project_id=coast");
    vi.mocked(api.getGkbProjects).mockResolvedValue({
      project_ids: ["coast", "other"],
      next_cursor: null,
      access_path: "postgres_projection",
      complete: true,
      warnings: [],
    });
    vi.mocked(api.searchGkbArtifacts).mockResolvedValue(response);
  });

  it("restores URL filters, loads automatically, and uses real new-tab links", async () => {
    render(<GkbCatalog />);

    expect(await screen.findByText("Shoreline moved inland")).toBeInTheDocument();
    expect(screen.getByDisplayValue("shoreline")).toBeInTheDocument();
    expect(screen.getByDisplayValue("coast")).toBeInTheDocument();
    const links = screen.getAllByRole("link", { name: /Shoreline moved inland|Open/ });
    expect(links[0]).toHaveAttribute(
      "href",
      "/gkb/gkb_01J00000000000000000000000",
    );
    expect(links[0]).toHaveAttribute("target", "_blank");
    expect(links[0]).toHaveAttribute("rel", "noopener noreferrer");
    expect(screen.queryByText("Raw canonical Markdown")).not.toBeInTheDocument();
    expect(api.searchGkbArtifacts).toHaveBeenCalledWith(
      expect.objectContaining({ text: "shoreline", project_id: "coast", cursor: null }),
        expect.any(AbortSignal),
    );
  });

  it("retains the last usable page after cursor expiry and refreshes from the beginning", async () => {
    vi.mocked(api.searchGkbArtifacts).mockReset().mockResolvedValueOnce(response)
      .mockRejectedValueOnce(new Error("invalid or expired GKB browse cursor"))
      .mockResolvedValue(response);
    render(<GkbCatalog />);
    await screen.findByText("Shoreline moved inland");
    fireEvent.click(screen.getAllByRole("button",{name:"Next"})[0]);
    await screen.findByRole("alert");
    expect(screen.getByText("Shoreline moved inland")).toBeInTheDocument();
    fireEvent.click(screen.getAllByRole("button",{name:"Refresh results"})[0]);
    await waitFor(()=>expect(window.location.search).not.toContain("cursor="));
    await waitFor(()=>expect(screen.queryByRole("alert")).not.toBeInTheDocument());
  });

  it("uses server-provided cursors and persists table preferences", async () => {
    render(<GkbCatalog />);
    await screen.findByText("Shoreline moved inland");

    fireEvent.click(screen.getAllByRole("button", { name: "Next" })[0]);
    await waitFor(() =>
      expect(api.searchGkbArtifacts).toHaveBeenLastCalledWith(
        expect.objectContaining({ cursor: "next-token" }),
        expect.any(AbortSignal),
      ),
    );
    expect(window.location.search).toContain("cursor=next-token");
    expect(localStorage.getItem("gkb.catalog.preferences.v1")).toContain(
      '"density":"comfortable"',
    );
  });

  it("uses the server-provided Previous cursor rather than client history", async () => {
    const secondPage = {
      ...response,
      rows: [
        {
          ...response.rows[0],
          artifact_id: "gkb_01J00000000000000000000005",
          title: "Second catalog page",
        },
      ],
      next_cursor: null,
      previous_cursor: "previous-token",
    };
    vi.mocked(api.searchGkbArtifacts)
      .mockReset()
      .mockResolvedValueOnce(response)
      .mockResolvedValueOnce(secondPage)
      .mockResolvedValueOnce(response);
    render(<GkbCatalog />);
    await screen.findByText("Shoreline moved inland");

    fireEvent.click(screen.getAllByRole("button", { name: "Next" })[0]);
    await screen.findByText("Second catalog page");
    fireEvent.click(screen.getAllByRole("button", { name: "Previous" })[0]);

    await waitFor(() =>
      expect(api.searchGkbArtifacts).toHaveBeenLastCalledWith(
        expect.objectContaining({ cursor: "previous-token" }),
        expect.any(AbortSignal),
      ),
    );
    expect(window.location.search).toContain("cursor=previous-token");
  });

  it("resets cursors on query changes and announces indexed sort direction", async () => {
    render(<GkbCatalog />);
    await screen.findByText("Shoreline moved inland");

    fireEvent.click(screen.getAllByRole("button", { name: "Next" })[0]);
    await waitFor(() => expect(window.location.search).toContain("cursor=next-token"));
    fireEvent.change(screen.getByPlaceholderText("Search canonical text"), {
      target: { value: "" },
    });
    await waitFor(() =>
      expect(api.searchGkbArtifacts).toHaveBeenLastCalledWith(
        expect.objectContaining({ cursor: null, project_id: "coast" }),
        expect.any(AbortSignal),
      ),
    );
    const created = screen.getByRole("columnheader", { name: /Created/ });
    expect(created).toHaveAttribute("aria-sort", "descending");
    fireEvent.click(
      screen.getByRole("button", { name: /Currently descending/ }),
    );
    await waitFor(() =>
      expect(api.searchGkbArtifacts).toHaveBeenLastCalledWith(
        expect.objectContaining({ sort: "created_asc" }),
        expect.any(AbortSignal),
      ),
    );
    expect(created).toHaveAttribute("aria-sort", "ascending");
  });

  it("keeps partial bounding-box state visible without issuing an unfiltered request", async () => {
    render(<GkbCatalog />);
    await screen.findByText("Shoreline moved inland");
    const calls = vi.mocked(api.searchGkbArtifacts).mock.calls.length;

    fireEvent.change(screen.getByLabelText("Min longitude"), {
      target: { value: "-10" },
    });

    expect(
      await screen.findByText(/Complete all four bounding-box coordinates/),
    ).toBeInTheDocument();
    expect(screen.getByText(/Bounding box: -10/)).toBeInTheDocument();
    await new Promise((resolve) => window.setTimeout(resolve, 200));
    expect(api.searchGkbArtifacts).toHaveBeenCalledTimes(calls);
    expect(window.location.search).toContain("bbox=");
  });

  it("restores and mutates optional-column preferences", async () => {
    localStorage.setItem(
      "gkb.catalog.preferences.v1",
      JSON.stringify({
        visible: { artifact_id: true },
        density: "compact",
      }),
    );
    render(<GkbCatalog />);
    await screen.findByText("Shoreline moved inland");

    expect(
      screen.getByRole("columnheader", { name: "Artifact ID" }),
    ).toBeInTheDocument();
    fireEvent.click(screen.getByText("Columns"));
    fireEvent.click(screen.getByRole("checkbox", { name: "Artifact ID" }));
    expect(
      screen.queryByRole("columnheader", { name: "Artifact ID" }),
    ).not.toBeInTheDocument();
    await waitFor(() =>
      expect(localStorage.getItem("gkb.catalog.preferences.v1")).toContain(
        '"artifact_id":false',
      ),
    );
  });

  it("announces pin state, names width controls, and clears all filters", async () => {
    render(<GkbCatalog />);
    await screen.findByText("Shoreline moved inland");

    fireEvent.click(screen.getByRole("button", { name: "Clear all" }));
    await waitFor(() =>
      expect(api.searchGkbArtifacts).toHaveBeenLastCalledWith(
        expect.objectContaining({ text: null, project_id: null, cursor: null }),
        expect.any(AbortSignal),
      ),
    );
    expect(window.location.search).not.toContain("text=");
    expect(window.location.search).not.toContain("project_id=");

    fireEvent.click(screen.getByText("Columns"));
    const unpin = screen.getByRole("button", { name: "Unpin Title / Summary" });
    expect(unpin).toHaveAttribute("aria-pressed", "true");
    fireEvent.click(unpin);
    expect(
      screen.getByRole("button", { name: "Pin Title / Summary" }),
    ).toHaveAttribute("aria-pressed", "false");
    fireEvent.change(screen.getByRole("slider", { name: "Title / Summary width" }), {
      target: { value: "380" },
    });
    await waitFor(() =>
      expect(localStorage.getItem("gkb.catalog.preferences.v1")).toContain(
        '"title":380',
      ),
    );
  });

  it("labels the retained previous-filter page when a changed query fails", async () => {
    render(<GkbCatalog />);
    await screen.findByText("Shoreline moved inland");
    vi.mocked(api.searchGkbArtifacts).mockRejectedValueOnce(
      new Error("503: projection required"),
    );

    fireEvent.change(screen.getByPlaceholderText("Search canonical text"), {
      target: { value: "new query" },
    });

    expect(await screen.findByRole("alert")).toHaveTextContent(
      "The last usable page remains visible.",
    );
    expect(screen.getByText("Shoreline moved inland")).toBeInTheDocument();
  });

  it("allows direct project entry when bounded suggestions are unavailable", async () => {
    vi.mocked(api.getGkbProjects).mockRejectedValueOnce(
      new Error("Project projection unavailable"),
    );
    render(<GkbCatalog />);
    await screen.findByText("Shoreline moved inland");

    expect(
      await screen.findByText(/Project suggestions are unavailable/),
    ).toBeInTheDocument();
    fireEvent.change(screen.getByPlaceholderText("All projects"), {
      target: { value: "direct-project" },
    });
    await waitFor(() =>
      expect(api.searchGkbArtifacts).toHaveBeenLastCalledWith(
        expect.objectContaining({ project_id: "direct-project" }),
        expect.any(AbortSignal),
      ),
    );
  });

  it("distinguishes initial loading, empty results, and an initial request failure", async () => {
    let resolveSearch: (value: GkbCatalogResponse) => void = () => {};
    vi.mocked(api.searchGkbArtifacts).mockReset().mockImplementationOnce(
      () =>
        new Promise((resolve) => {
          resolveSearch = resolve;
        }),
    );
    const { unmount } = render(<GkbCatalog />);
    expect(screen.getByRole("status")).toHaveTextContent("Loading catalog");
    await waitFor(() => expect(api.searchGkbArtifacts).toHaveBeenCalled());
    resolveSearch({ ...response, rows: [], next_cursor: null });
    expect(
      await screen.findByText("No artifacts match these indexed filters."),
    ).toBeInTheDocument();
    unmount();

    vi.mocked(api.searchGkbArtifacts)
      .mockReset()
      .mockRejectedValueOnce(new Error("Catalog unavailable."));
    render(<GkbCatalog />);
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("No catalog page has loaded yet.");
    expect(alert).not.toHaveTextContent("last usable page remains visible");
    expect(
      screen.queryByText("No artifacts match these indexed filters."),
    ).not.toBeInTheDocument();
  });

  it("prominently marks a degraded sample and unavailable derived counts", async () => {
    localStorage.setItem(
      "gkb.catalog.preferences.v1",
      JSON.stringify({
        visible: { relation_count: true, review_count: true },
      }),
    );
    vi.mocked(api.searchGkbArtifacts).mockResolvedValueOnce({
      ...response,
      access_path: "filesystem_fallback",
      next_cursor: null,
      capabilities: {
        ...response.capabilities,
        complete: false,
        pagination: false,
        relations: false,
        reviews: false,
      },
      warnings: ["PostgreSQL projection is unavailable."],
    });

    render(<GkbCatalog />);
    await screen.findByText("Shoreline moved inland");

    expect(screen.getByText("Degraded catalog.")).toBeInTheDocument();
    expect(
      screen.getByText(/This is an incomplete filesystem sample/),
    ).toBeInTheDocument();
    expect(screen.getAllByText("Unavailable")).toHaveLength(2);
    expect(screen.getAllByRole("button", { name: "Next" })[0]).toBeDisabled();
    expect(screen.getAllByRole("button", { name: "Previous" })[0]).toBeDisabled();
  });

  it("distinguishes an incomplete PostgreSQL projection from filesystem fallback", async () => {
    vi.mocked(api.searchGkbArtifacts).mockResolvedValueOnce({
      ...response,
      capabilities: { ...response.capabilities, complete: false },
    });

    render(<GkbCatalog />);
    await screen.findByText("Shoreline moved inland");

    expect(
      screen.getByText(/The PostgreSQL projection is incomplete or stale/),
    ).toBeInTheDocument();
    expect(
      screen.queryByText(/This is an incomplete filesystem sample/),
    ).not.toBeInTheDocument();
  });
});

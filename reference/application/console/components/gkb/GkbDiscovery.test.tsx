// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useEffect } from "react";
import { fireEvent, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { renderWithQueries as render } from "@/test-utils";
import { api } from "@/lib/api";
import type { GkbCatalogResponse } from "@/lib/types";
import { GkbMapExplorer } from "./GkbMapExplorer";
import { GkbTimelineView } from "./GkbTimelineView";
import { normalizeViewport } from "./navigation";
vi.mock("@/lib/api", async (original) => ({
  ...(await original<typeof import("@/lib/api")>()),
  api: {
    searchGkbMap: vi.fn(),
    getGkbTimelineOverview: vi.fn(),
    searchGkbArtifacts: vi.fn(),
  },
}));
vi.mock("./GkbMapView", () => ({
  GkbMapView: ({
    onViewportChange,
    data,
  }: {
    onViewportChange: (bounds: [number, number, number, number]) => void;
    data: { artifacts: { title: string }[] };
  }) => {
    useEffect(() => onViewportChange([170, -20, 190, 20]), [onViewportChange]);
    return (
      <>
        <button onClick={() => onViewportChange([0, 0, 10, 10])}>
          Move viewport
        </button>
        <div>{data.artifacts.map((a) => a.title).join(",")}</div>
      </>
    );
  },
}));
const page: GkbCatalogResponse = {
  rows: [
    {
      artifact_id: "gkb_viewport_only",
      title: "Outside catalog page",
      created_at: "2026-10-01T00:00:00Z",
      source: { name: "agent", version: null },
      valid_time: { from: null, to: null },
    } as GkbCatalogResponse["rows"][number],
  ],
  next_cursor: "next",
  previous_cursor: null,
  access_path: "postgres_projection",
  warnings: [],
  capabilities: {
    complete: true,
    pagination: true,
    supported_filters: [],
    supported_sorts: [],
    relations: false,
    reviews: false,
    diagnostics: false,
  },
};
beforeEach(() => {
  vi.resetAllMocks();
  window.history.replaceState({}, "", "/gkb");
  vi.mocked(api.searchGkbMap).mockResolvedValue(page);
  vi.mocked(api.searchGkbArtifacts).mockResolvedValue(page);
  vi.mocked(api.getGkbTimelineOverview).mockResolvedValue({
    matching_count: 10000,
    full_from: "2026-10-01T00:00:00Z",
    full_before: "2026-10-03T00:00:00Z",
    buckets: [
      {
        start: "2026-10-01T00:00:00Z",
        end: "2026-10-02T00:00:00Z",
        count: 100,
      },
      {
        start: "2026-10-02T00:00:00Z",
        end: "2026-10-03T00:00:00Z",
        count: 9900,
      },
    ],
    access_path: "postgres_projection",
    freshness: { snapshot: "test", complete: true },
    warnings: [],
  });
});
describe("independent GKB discovery", () => {
  it("normalizes date-line, world, shifted and polar viewports", () => {
    expect(normalizeViewport([170, -20, 190, 20])).toEqual([
      [170, -20, 180, 20],
      [-180, -20, -170, 20],
    ]);
    expect(normalizeViewport([530, -100, 550, 100])).toEqual([
      [170, -90, 180, 90],
      [-180, -90, -170, 90],
    ]);
    expect(normalizeViewport([-200, -90, 200, 90])).toEqual([
      [-180, -90, 180, 90],
    ]);
    expect(normalizeViewport([170, -20, -170, 20])).toHaveLength(2);
    expect(normalizeViewport([NaN, 0, 1, 1])).toEqual([]);
  });
  it("searches beyond the catalog page, warns and resets paging after movement", async () => {
    render(
      <GkbMapExplorer
        request={{ project_id: "coast", limit: 100 }}
        active
        onPageSize={() => {}}
      />,
    );
    expect(await screen.findByText("Outside catalog page")).toBeInTheDocument();
    expect(api.searchGkbMap).toHaveBeenCalledWith(
      expect.objectContaining({
        project_id: "coast",
        viewport_boxes: [
          [170, -20, 180, 20],
          [-180, -20, -170, 20],
        ],
      }),
      expect.any(AbortSignal),
    );
    expect(
      screen.getByText(/Showing 1 records in this area; more are available/),
    ).toBeInTheDocument();
    fireEvent.click(screen.getAllByRole("button", { name: "Next" })[0]);
    await waitFor(() =>
      expect(api.searchGkbMap).toHaveBeenLastCalledWith(
        expect.objectContaining({ cursor: "next" }),
        expect.any(AbortSignal),
      ),
    );
    fireEvent.click(screen.getByRole("button", { name: "Move viewport" }));
    await waitFor(() =>
      expect(api.searchGkbMap).toHaveBeenLastCalledWith(
        expect.objectContaining({
          cursor: null,
          viewport_boxes: [[0, 0, 10, 10]],
        }),
        expect.any(AbortSignal),
      ),
    );
    expect(api.searchGkbArtifacts).not.toHaveBeenCalled();
  });
  it("does not query an inactive map", async () => {
    render(
      <GkbMapExplorer
        request={{ limit: 100 }}
        active={false}
        onPageSize={() => {}}
      />,
    );
    fireEvent.click(screen.getByRole("button", { name: "Move viewport" }));
    expect(api.searchGkbMap).not.toHaveBeenCalled();
  });
  it("uses full-scope counts, half-open drill-down, event selection and reset", async () => {
    render(
      <GkbTimelineView
        request={{ project_id: "coast", limit: 100 }}
        onPageSize={() => {}}
      />,
    );
    expect(
      await screen.findByText(/10000 records in this interval/),
    ).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /100 records$/ }));
    await waitFor(() =>
      expect(api.searchGkbArtifacts).toHaveBeenLastCalledWith(
        expect.objectContaining({
          created_from: "2026-10-01T00:00:00Z",
          created_before: "2026-10-02T00:00:00Z",
          sort: "created_asc",
          cursor: null,
        }),
        expect.any(AbortSignal),
      ),
    );
    expect(window.location.search).toContain("timeline_before");
    fireEvent.click(
      screen
        .getByRole("group", { name: "Selectable report events" })
        .querySelector('[role="button"]')!,
    );
    expect(
      screen.getByRole("link", { name: "Open selected report" }),
    ).toHaveAttribute("href", "/gkb/gkb_viewport_only");
    fireEvent.click(
      screen.getByRole("button", { name: "Reset to full range" }),
    );
    await waitFor(() =>
      expect(window.location.search).not.toContain("timeline_before"),
    );
  });
});

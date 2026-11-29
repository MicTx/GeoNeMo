// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { CollectionGeometry, CollectionRecord } from "@/lib/collection-adapter";
import { collectionApi } from "@/lib/collection-adapter";
import { CatalogGlobeWorkspace } from "./CatalogGlobeWorkspace";

vi.mock("next/dynamic", () => ({
  default: () => ({ footprints, onSelect }: { footprints: { features: unknown[] }; onSelect(id: string): void }) => (
    <button data-testid="globe-canvas" onClick={() => onSelect("scene-1")}>Canvas with {footprints.features.length} boxes</button>
  ),
}));

vi.mock("@/lib/collection-adapter", () => ({
  collectionApi: {
    queryCollection: vi.fn(),
    getMediaCapability: vi.fn(),
    inspectCollectionMedia: vi.fn(),
    inspectCollectionCornerPixels: vi.fn(),
    collectionPreviewUrl: vi.fn(() => "/api/services/preview"),
  },
}));

const geometry: CollectionGeometry = {
  type: "Polygon" as const,
  coordinates: [[[-2, 1], [2, 1], [2, -1], [-2, -1], [-2, 1]]],
};

function record(id: string): CollectionRecord {
  return {
    id,
    collection: "imagery",
    geometry,
    path: id,
    src: `/preview/${id}`,
    filename: `${id}.tif`,
    width: null,
    height: null,
    caption: id,
    acquired_start: null,
    acquired_end: null,
    payload: {},
  };
}

const criteria = { query: "coast", filters: [], sort: { field: "source_id", direction: "asc" as const } };

describe("CatalogGlobeWorkspace", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(collectionApi.queryCollection)
      .mockResolvedValueOnce({
        records: [record("scene-1")], next_cursor: "page-2", total: 2,
        total_state: "exact", query_id: null, collection: "imagery",
      })
      .mockResolvedValueOnce({
        records: [record("scene-2")], next_cursor: null, total: 2,
        total_state: "exact", query_id: null, collection: "imagery",
      });
  });

  it("pages through the entire matching catalog in footprint-only mode", async () => {
    const onOpenDetails = vi.fn();
    render(<CatalogGlobeWorkspace active collection="imagery" criteria={criteria} onOpenDetails={onOpenDetails} />);

    expect(await screen.findByText("Entire matching catalog loaded")).toBeInTheDocument();
    expect(collectionApi.queryCollection).toHaveBeenCalledTimes(2);
    expect(collectionApi.queryCollection).toHaveBeenNthCalledWith(
      1,
      expect.objectContaining({ limit: 500, cursor: null, query: "coast" }),
      expect.any(AbortSignal),
    );
    expect(collectionApi.queryCollection).toHaveBeenNthCalledWith(
      2,
      expect.objectContaining({ limit: 500, cursor: "page-2" }),
      expect.any(AbortSignal),
    );
    expect(screen.getByText("2 loaded")).toBeInTheDocument();
    expect(screen.getByText("2 mapped")).toBeInTheDocument();
    expect(collectionApi.getMediaCapability).not.toHaveBeenCalled();
    fireEvent.click(screen.getByTestId("globe-canvas"));
    fireEvent.click(screen.getByRole("button", { name: /details/i }));
    expect(onOpenDetails).toHaveBeenCalledWith(expect.objectContaining({
      id: "scene-1", src: "", payload: { source_id: "scene-1" },
    }));
  });

  it("loads a bounded image only after an explicit request", async () => {
    vi.mocked(collectionApi.getMediaCapability).mockResolvedValue("available");
    vi.mocked(collectionApi.inspectCollectionMedia).mockResolvedValue({
      width: 20, height: 10, band_count: 1, band_names: ["VV"], dtypes: ["uint8"],
      nodata: null, crs: "EPSG:4326", geo_bbox: [-2, -1, 2, 1], tile_size: 256,
      max_level: 0, fingerprint: null, remote_rendered: false, native_values: true,
      tile_endpoint: "", pixel_endpoint: "", histogram_endpoint: "", download_endpoint: "",
      assets: [{ id: "vv", label: "VV", roles: ["inspection"], media_type: null, byte_size: null, polarization: "VV", spectral_band: null, resolution_m: null }],
      selected_asset_id: "vv", preview_asset_id: null, default_inspection_asset_id: "vv",
    });
    vi.mocked(collectionApi.inspectCollectionCornerPixels).mockResolvedValue({
      topLeft: { x: 0, y: 0, values: [], nodata: false, lonlat: [-2, 1] },
      topRight: { x: 19, y: 0, values: [], nodata: false, lonlat: [2, 1] },
      bottomRight: { x: 19, y: 9, values: [], nodata: false, lonlat: [2, -1] },
      bottomLeft: { x: 0, y: 9, values: [], nodata: false, lonlat: [-2, -1] },
    });
    render(<CatalogGlobeWorkspace active collection="imagery" criteria={criteria} onOpenDetails={vi.fn()} />);
    await screen.findByText("Entire matching catalog loaded");
    fireEvent.click(screen.getByTestId("globe-canvas"));
    fireEvent.click(screen.getByRole("button", { name: /load data/i }));

    await waitFor(() => expect(collectionApi.inspectCollectionCornerPixels).toHaveBeenCalledWith(
      "scene-1", 20, 10, "vv", expect.any(AbortSignal),
    ));
    expect(collectionApi.collectionPreviewUrl).toHaveBeenCalledWith("scene-1", "vv", 1024, 1024);
    expect(screen.getByText("Opacity 75%")).toBeInTheDocument();
  });
});

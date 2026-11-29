// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { collectionApi } from "@/lib/collection-adapter";
import type { CollectionInspect, CollectionRecord } from "@/lib/collection-adapter";
import { retrievalApi, type Artifact, type Result } from "@/lib/retrieval-api";
import { withCapabilities } from "@/test-utils";
import { CollectionInspector } from "./CollectionInspector";

vi.mock("@/lib/collection-adapter", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/lib/collection-adapter")>();
  return {
    ...actual,
    collectionApi: {
      ...actual.collectionApi,
      inspectCollectionRecord: vi.fn(),
      inspectCollectionPixel: vi.fn(),
      getCollectionHistogram: vi.fn(),
    },
  };
});

vi.mock("@/lib/retrieval-api", async load => ({ ...await load<typeof import("@/lib/retrieval-api")>(), retrievalApi: { contracts: vi.fn(), resolve: vi.fn(), corpora: vi.fn(), artifacts: vi.fn(), search: vi.fn() } }));
beforeEach(() => sessionStorage.clear());
vi.mock("openseadragon", () => ({
  default: vi.fn(() => ({
    addHandler: vi.fn(),
    destroy: vi.fn(),
    viewport: {
      pointFromPixel: vi.fn(),
      viewportToImageCoordinates: vi.fn(),
      viewportToImageZoom: vi.fn(() => 1),
      getZoom: vi.fn(() => 1),
      goHome: vi.fn(),
      imageToViewportZoom: vi.fn(() => 1),
      zoomTo: vi.fn(),
    },
  })),
}));

const record: CollectionRecord = {
  collection: "imagery",
  id: "/storage/missing/source/scene.tif",
  path: "/storage/missing/source/scene.tif",
  src: "/api/services/v1/media/records/imagery/scene/preview",
  filename: "scene.tif",
  width: null,
  height: null,
  caption: "scene.tif",
  acquired_start: null,
  acquired_end: null,
  payload: { product: "SOURCE_RGB" },
};

const inspection: CollectionInspect = { record, source: null };

function inspector(onInspectId = vi.fn()) {
  return (
    <CollectionInspector
      record={record}
      hasPrevious={false}
      hasNext={false}
      onPrevious={vi.fn()}
      onNext={vi.fn()}
      onClose={vi.fn()}
      onInspectId={onInspectId}
    />
  );
}

describe("CollectionInspector companion preview", () => {
  beforeEach(() => {
    vi.mocked(collectionApi.inspectCollectionRecord).mockResolvedValue(inspection);
  });

  it("shows the bounded companion without native controls", async () => {
    render(inspector());
    const image = await screen.findByRole("img", {
      name: "Same-scene companion preview for scene.tif",
    });
    expect(image).toHaveAttribute("src", record.src);
    expect(screen.getByText(/native SOURCE_RGB raster is unavailable/)).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Analyze" })).toBeNull();
    expect(screen.queryByTitle("Download original source")).toBeNull();
  });

  it("reports when the companion is also unavailable", async () => {
    render(inspector());
    fireEvent.error(
      await screen.findByRole("img", {
        name: "Same-scene companion preview for scene.tif",
      }),
    );
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Neither the native source nor a configured companion preview is available.",
    );
  });

  it("switches raw assets and downloads the selected asset", async () => {
    const source = {
      width: 1024,
      height: 512,
      band_count: 1,
      band_names: ["VV"],
      dtypes: ["uint16"],
      nodata: null,
      crs: "EPSG:4326",
      geo_bbox: [1, 2, 3, 4],
      tile_size: 256,
      max_level: 2,
      fingerprint: "one",
      remote_rendered: false,
      native_values: true,
      tile_endpoint: "/tiles",
      pixel_endpoint: "/pixel",
      histogram_endpoint: "/histogram",
      download_endpoint: "/download",
      assets: [
        { id: "quicklook", label: "Quicklook", roles: ["preview"], media_type: "image/png", byte_size: 42, polarization: null, spectral_band: null, resolution_m: null },
        { id: "vv", label: "VV polarization", roles: ["inspection"], media_type: "image/tiff", byte_size: 100, polarization: "VV", spectral_band: null, resolution_m: null },
        { id: "vh", label: "VH polarization", roles: ["inspection"], media_type: "image/tiff", byte_size: 100, polarization: "VH", spectral_band: null, resolution_m: null },
      ],
      selected_asset_id: "vv",
      preview_asset_id: "quicklook",
      default_inspection_asset_id: "vv",
    };
    vi.mocked(collectionApi.inspectCollectionRecord)
      .mockResolvedValueOnce({ record, source })
      .mockResolvedValueOnce({ record, source: { ...source, selected_asset_id: "vh", band_names: ["VH"], fingerprint: "two" } })
      .mockRejectedValueOnce(new Error("synthetic asset failure"));

    render(inspector());
    const selector = await screen.findByLabelText("Inspection asset");
    expect(selector).toHaveValue("vv");
    expect(screen.getByTitle("Download selected asset").closest("a")).toHaveAttribute(
      "href",
      expect.stringContaining("asset=vv"),
    );

    fireEvent.change(selector, { target: { value: "vh" } });
    await waitFor(() => expect(collectionApi.inspectCollectionRecord).toHaveBeenLastCalledWith(record.id, "vh"));
    await waitFor(() => expect(screen.getByLabelText("Inspection asset")).toHaveValue("vh"));
    expect(screen.getByTitle("Download selected asset").closest("a")).toHaveAttribute(
      "href",
      expect.stringContaining("asset=vh"),
    );
    expect(screen.getByRole("button", { name: "Download selected asset" })).toBeTruthy();

    fireEvent.change(screen.getByLabelText("Inspection asset"), { target: { value: "vv" } });
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "The previous asset remains active",
    );
    expect(screen.getByLabelText("Inspection asset")).toHaveValue("vh");
  });
});

const sharedSource = { authority: "catalog", source_id: JSON.stringify(["imagery", record.id]), revision: "1", media_type: "image/jpeg", metadata_json: '{"collection":"imagery"}' };
const retained = (id: string): Artifact => ({ artifact_id: id, representation_id: id, source: sharedSource, recipe_id: "recipe", space_id: "space-1", locator: { chip: id }, vector_digest: "a".repeat(64), dtype: "float32", origin: "geonemo" });
const sharedResult = (name?: string): Result => ({ items: name ? [{ id: name, score: 1, matches: [{ artifact_id: "match", representation_id: "match", source: { ...sharedSource, source_id: JSON.stringify(["imagery", name]) }, space_id: "space-1", locator: {}, rank: 1, score: 1, origin: "geonemo" }] }] : [], profile_id: "profile-1", manifest_id: "manifest", snapshot_id: null, historical: false, membership_revision: 1, source_watermark: null, coverage: { searchable_vectors: 2, eligible_sources: 1, missing_source_spaces: 0 }, partial: false, truncated: false, fusion: "reciprocal_rank_fusion" });

describe("Related shared retrieval", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(collectionApi.inspectCollectionRecord).mockResolvedValue(inspection);
    vi.mocked(retrievalApi.contracts).mockResolvedValue({ spaces: [{ id: "space-1", model: "Clay", dimension: 1024, output: "raw-cls", encoding_enabled: false, execution_profile_id: null }], profiles: [{ id: "profile-1", spaces: ["space-1"], group_by: "source" }] });
    vi.mocked(retrievalApi.resolve).mockResolvedValue({ source_key: "source-1", source: sharedSource });
    vi.mocked(retrievalApi.corpora).mockResolvedValue({ items: [{ id: "corpus", maintained: false, automatic: false, revision: 1, counts: { sources: 1 }, manifest_id: "manifest", source_watermark: null }] });
    vi.mocked(retrievalApi.artifacts).mockResolvedValue({ items: [retained("chip-1"), retained("chip-2")] });
    vi.mocked(retrievalApi.search).mockResolvedValue(sharedResult());
  });
  it("discovers containing corpora and queries exact artifacts without copying vectors", async () => {
    render(inspector()); fireEvent.click(await screen.findByRole("button", { name: "Related" }));
    await screen.findByLabelText("Retrieval results");
    expect(retrievalApi.corpora).toHaveBeenCalledWith(undefined, "source-1");
    expect(retrievalApi.search).toHaveBeenCalledWith(expect.objectContaining({ corpus_id: "corpus", queries: { "space-1": { kind: "artifact", artifact_id: "chip-1" } } }));
    fireEvent.change(screen.getByLabelText("Related query embedding"), { target: { value: "chip-2" } });
    await waitFor(() => expect(retrievalApi.search).toHaveBeenLastCalledWith(expect.objectContaining({ queries: { "space-1": { kind: "artifact", artifact_id: "chip-2" } } })));
  });
  it("links to the source's embeddings only when the deployment has Embeddings", async () => {
    const { unmount } = render(inspector(), { wrapper: withCapabilities() });
    fireEvent.click(await screen.findByRole("button", { name: "Related" }));
    expect(await screen.findByRole("link", { name: "Manage this source’s embeddings" })).toHaveAttribute(
      "href", expect.stringMatching(/^\/embeddings\?authority=catalog&/),
    );
    unmount();
    render(inspector(), { wrapper: withCapabilities(["catalog"]) });
    fireEvent.click(await screen.findByRole("button", { name: "Related" }));
    await screen.findByLabelText("Retrieval results");
    expect(screen.queryByRole("link", { name: "Manage this source’s embeddings" })).not.toBeInTheDocument();
  });
  it("shows backend failure separately from an empty result", async () => {
    vi.mocked(retrievalApi.search).mockRejectedValue(new Error("Shared index unavailable"));
    render(inspector()); fireEvent.click(await screen.findByRole("button", { name: "Related" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Shared index unavailable");
    expect(screen.queryByText("No searchable matches in this response.")).not.toBeInTheDocument();
    expect(retrievalApi.search).toHaveBeenCalledTimes(1);
  });
  it("ignores a late result after selecting another chip", async () => {
    let finishOld!: (value: Result) => void;
    vi.mocked(retrievalApi.search).mockImplementationOnce(() => new Promise(resolve => { finishOld = resolve; })).mockResolvedValueOnce(sharedResult("New neighbor"));
    render(inspector()); fireEvent.click(await screen.findByRole("button", { name: "Related" }));
    await waitFor(() => expect(retrievalApi.search).toHaveBeenCalledTimes(1));
    fireEvent.change(screen.getByLabelText("Related query embedding"), { target: { value: "chip-2" } });
    await screen.findByText("imagery / New neighbor");
    finishOld(sharedResult("Old neighbor"));
    await waitFor(() => expect(screen.queryByText("imagery / Old neighbor")).not.toBeInTheDocument());
    expect(screen.getByText("imagery / New neighbor")).toBeVisible();
  });
  it("navigates using the catalog source identity returned by shared retrieval", async () => {
    vi.mocked(retrievalApi.search).mockResolvedValue(sharedResult("neighbor-record"));
    const inspect = vi.fn(); render(inspector(inspect));
    fireEvent.click(await screen.findByRole("button", { name: "Related" }));
    fireEvent.click(await screen.findByRole("button", { name: "Inspect source" }));
    expect(inspect).toHaveBeenCalledWith("neighbor-record");
  });
});

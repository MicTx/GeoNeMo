// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { beforeEach, describe, expect, it, vi } from "vitest";

import { collectionApi } from "./collection-adapter";

function jsonResponse(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

describe("collection service adapter", () => {
  beforeEach(async () => {
    vi.restoreAllMocks();
    await collectionApi.setActiveCollection("imagery");
  });

  it("preserves lexical metadata pagination and combines range conditions", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValue(
      jsonResponse({ items: [], next_cursor: "next", total: 42 }),
    );

    const result = await collectionApi.queryCollection({
      query: "coast",
      cursor: "current",
      limit: 24,
      filters: [
        { field: "cloud_cover", op: "gte", value: 0.1 },
        { field: "cloud_cover", op: "lte", value: 0.5 },
        { field: "nested.region", op: "contains", value: "coast" },
        { field: "platform", op: "one_of", value: "Platform-A, Platform-B" },
      ],
    });

    const init = fetchMock.mock.calls[0][1] as RequestInit;
    expect(JSON.parse(String(init.body))).toEqual({
      collection: "imagery",
      text: "coast",
      filters: {
        cloud_cover: { gte: 0.1, lte: 0.5 },
        "nested.region": { contains: "coast" },
        platform: { one_of: ["Platform-A", "Platform-B"] },
      },
      cursor: "current",
      limit: 24,
      sort_by: "source_id",
      sort_order: "asc",
    });
    expect(result.next_cursor).toBe("next");
    expect(result.total).toBe(42);
  });

  it("supports 500-record footprint pages, typed geometry, and cancellation", async () => {
    const controller = new AbortController();
    const geometry = {
      type: "Polygon",
      coordinates: [[[-77.1, 38.8], [-77, 38.8], [-77, 38.9], [-77.1, 38.8]]],
    };
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValue(
      jsonResponse({
        items: [{ id: "scene-1", collection: "imagery", geometry, metadata: {} }],
        next_cursor: null,
        total: 1,
      }),
    );

    const result = await collectionApi.queryCollection({ limit: 500 }, controller.signal);

    const init = fetchMock.mock.calls[0][1] as RequestInit;
    expect(init.signal).toBe(controller.signal);
    expect(JSON.parse(String(init.body)).limit).toBe(500);
    expect(result.records[0]).toMatchObject({ collection: "imagery", geometry });
  });

  it("caps oversized catalog pages at the service maximum", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValue(
      jsonResponse({ items: [], next_cursor: null, total: 0 }),
    );

    await collectionApi.queryCollection({ limit: 5_000 });

    const init = fetchMock.mock.calls[0][1] as RequestInit;
    expect(JSON.parse(String(init.body)).limit).toBe(500);
  });

  it("keeps metadata available when optional media inspection is disabled", async () => {
    vi.spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(
        jsonResponse({
          id: "scene-1",
          collection: "imagery",
          source_uri: "catalog://imagery/scene-1",
          metadata: { sensor: "Sensor-A" },
          geometry: null,
        }),
      )
      .mockResolvedValueOnce(jsonResponse({ detail: "media capability is disabled" }, 404));

    const result = await collectionApi.inspectCollectionRecord("scene-1");
    expect(result.record.id).toBe("scene-1");
    expect(result.record.payload.sensor).toBe("Sensor-A");
    expect(result.source).toBeNull();
  });

  it("labels service-rendered histogram channels as display values", async () => {
    vi.spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(
        jsonResponse({
          id: "scene-1",
          collection: "imagery",
          source_uri: "catalog://imagery/scene-1",
          metadata: {},
          geometry: null,
        }),
      )
      .mockResolvedValueOnce(
        jsonResponse({ width: 32, height: 24, bands: ["R", "G", "B"], mode: "RGB" }),
      )
      .mockResolvedValueOnce(
        jsonResponse({
          bins: 2,
          channels: ["red", "green", "blue"],
          values: [[1, 2], [2, 1], [0, 3]],
          value_kind: "display_rgb_uint8",
          sampled: true,
        }),
      );

    const inspection = await collectionApi.inspectCollectionRecord("scene-1");
    const histogram = await collectionApi.getCollectionHistogram("scene-1", "all");
    expect(inspection.source?.native_values).toBe(false);
    expect(histogram.value_kind).toBe("display_rgb_uint8");
    expect(histogram.channel_names).toEqual(["red", "green", "blue"]);
  });

  it("preserves native geospatial inspection, pixel, histogram, and filenames", async () => {
    vi.spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(
        jsonResponse({
          id: "/storage/example/scene.tif",
          collection: "imagery",
          source_uri: "catalog://imagery/%2Fstorage%2Fexample%2Fscene.tif",
          metadata: { filename: "scene.tif" },
          geometry: null,
        }),
      )
      .mockResolvedValueOnce(
        jsonResponse({
          width: 2048,
          height: 1024,
          band_count: 1,
          band_names: ["amplitude"],
          dtypes: ["float32"],
          nodata: -9999,
          crs: "EPSG:32618",
          geo_bbox: [-77.1, 38.8, -77, 38.9],
          tile_size: 256,
          max_level: 3,
          fingerprint: "1:2",
          native_values: true,
        }),
      )
      .mockResolvedValueOnce(
        jsonResponse({ x: 4, y: 5, values: [12.5], nodata: false, lonlat: [-77.05, 38.85] }),
      )
      .mockResolvedValueOnce(
        jsonResponse({
          sampled: true,
          sample_size: 100,
          value_kind: "native",
          channel_names: ["amplitude"],
          bands: [{ band: 1, min: 1, max: 20, mean: 8, stddev: 2, counts: [1, 2], edges: [1, 10, 20] }],
        }),
      );

    const inspection = await collectionApi.inspectCollectionRecord("/storage/example/scene.tif");
    const pixel = await collectionApi.inspectCollectionPixel("/storage/example/scene.tif", 4, 5);
    const histogram = await collectionApi.getCollectionHistogram(
      "/storage/example/scene.tif",
      "all",
    );

    expect(inspection.record.filename).toBe("scene.tif");
    expect(inspection.source).toMatchObject({
      band_names: ["amplitude"],
      dtypes: ["float32"],
      crs: "EPSG:32618",
      native_values: true,
    });
    expect(pixel).toMatchObject({ values: [12.5], lonlat: [-77.05, 38.85] });
    expect(histogram).toMatchObject({ value_kind: "native", sample_size: 100 });
  });

  it("maps sanitized assets and propagates the selected asset", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(
        jsonResponse({ id: "scene-1", collection: "imagery", metadata: {}, geometry: null }),
      )
      .mockResolvedValueOnce(
        jsonResponse({
          width: 4096,
          height: 2048,
          band_count: 1,
          band_names: ["VV"],
          selected_asset_id: "s1-vv",
          preview_asset_id: "quicklook",
          default_inspection_asset_id: "s1-vv",
          assets: [
            { id: "quicklook", label: "Quicklook", roles: ["preview"], media_type: "image/png", byte_size: 42 },
            { id: "s1-vv", label: "VV polarization", roles: ["inspection"], media_type: "image/tiff", byte_size: 2048, polarization: "VV" },
          ],
        }),
      )
      .mockResolvedValueOnce(jsonResponse({ x: 3, y: 7, values: [4], nodata: false }))
      .mockResolvedValueOnce(
        jsonResponse({ sampled: true, sample_size: 1, value_kind: "native", channel_names: ["VV"], bands: [] }),
      );

    const inspection = await collectionApi.inspectCollectionRecord("scene-1", "s1-vv");
    await collectionApi.inspectCollectionPixel("scene-1", 3, 7, "s1-vv");
    await collectionApi.getCollectionHistogram("scene-1", "1", "s1-vv");

    expect(inspection.source).toMatchObject({
      selected_asset_id: "s1-vv",
      preview_asset_id: "quicklook",
      default_inspection_asset_id: "s1-vv",
      assets: [
        expect.objectContaining({ id: "quicklook", roles: ["preview"] }),
        expect.objectContaining({ id: "s1-vv", polarization: "VV" }),
      ],
    });
    expect(String(fetchMock.mock.calls[1][0])).toContain("/inspect?asset=s1-vv");
    expect(String(fetchMock.mock.calls[2][0])).toContain("/pixel?x=3&y=7&asset=s1-vv");
    expect(String(fetchMock.mock.calls[3][0])).toContain("bands=1&asset=s1-vv");
    expect(collectionApi.collectionDownloadUrl("scene-1", "s1-vv")).toContain("/download?asset=s1-vv");
  });

  it("discovers media capability without treating discovery failure as disabled", async () => {
    vi.spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(jsonResponse({ capabilities: [{ name: "media", available: false }] }))
      .mockResolvedValueOnce(jsonResponse({ detail: "not available" }, 503));

    await expect(collectionApi.getMediaCapability()).resolves.toBe("unavailable");
    await expect(collectionApi.getMediaCapability()).resolves.toBe("unknown");
  });

  it("inspects media directly and reads all four image corners for one asset", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(jsonResponse({
        width: 20,
        height: 10,
        band_names: ["VV"],
        selected_asset_id: "vv",
      }))
      .mockResolvedValueOnce(jsonResponse({ x: 0, y: 0, values: [1], lonlat: [-2, 1] }))
      .mockResolvedValueOnce(jsonResponse({ x: 19, y: 0, values: [2], lonlat: [2, 1] }))
      .mockResolvedValueOnce(jsonResponse({ x: 19, y: 9, values: [3], lonlat: [2, -1] }))
      .mockResolvedValueOnce(jsonResponse({ x: 0, y: 9, values: [4], lonlat: [-2, -1] }));

    const source = await collectionApi.inspectCollectionMedia("scene-1", "vv");
    const corners = await collectionApi.inspectCollectionCornerPixels("scene-1", source.width, source.height, "vv");

    expect(source).toMatchObject({ width: 20, height: 10, selected_asset_id: "vv" });
    expect(corners).toMatchObject({
      topLeft: { x: 0, y: 0, lonlat: [-2, 1] },
      topRight: { x: 19, y: 0, lonlat: [2, 1] },
      bottomRight: { x: 19, y: 9, lonlat: [2, -1] },
      bottomLeft: { x: 0, y: 9, lonlat: [-2, -1] },
    });
    expect(fetchMock.mock.calls.slice(1).map(call => String(call[0]))).toEqual([
      expect.stringContaining("/pixel?x=0&y=0&asset=vv"),
      expect.stringContaining("/pixel?x=19&y=0&asset=vv"),
      expect.stringContaining("/pixel?x=19&y=9&asset=vv"),
      expect.stringContaining("/pixel?x=0&y=9&asset=vv"),
    ]);
  });

  it("builds same-origin preview URLs bounded to 1024 pixels", () => {
    expect(collectionApi.collectionPreviewUrl("scene-1", "vv", 4_096, 12)).toBe(
      "/api/services/v1/media/records/imagery/b64.c2NlbmUtMQ/preview?max_width=1024&max_height=32&asset=vv",
    );
  });

});

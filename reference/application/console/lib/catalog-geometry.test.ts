// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from "vitest";

import {
  imageEdgePixels,
  normalizeCatalogFootprint,
  normalizeCatalogFootprints,
  parseWgs84Geometry,
  validateClockwiseImageCorners,
} from "./catalog-geometry";

const polygon = (coordinates: number[][]) => ({
  type: "Polygon",
  coordinates: [coordinates],
});

describe("catalog footprint geometry", () => {
  it("validates finite, closed WGS84 Polygon and MultiPolygon geometry", () => {
    expect(parseWgs84Geometry(polygon([
      [-10, 20], [0, 20], [0, 10], [-10, 10], [-10, 20],
    ]))).not.toBeNull();
    expect(parseWgs84Geometry({
      type: "MultiPolygon",
      coordinates: [
        [[[-10, 20], [0, 20], [0, 10], [-10, 10], [-10, 20]]],
        [[[30, 50], [40, 50], [40, 40], [30, 40], [30, 50]]],
      ],
    })).not.toBeNull();
    expect(parseWgs84Geometry(polygon([[0, 0], [1, 0], [1, 1], [0, 1]]))).toBeNull();
    expect(parseWgs84Geometry(polygon([[0, 0], [181, 0], [1, 1], [0, 0]]))).toBeNull();
    expect(parseWgs84Geometry(polygon([[0, 0], [1, 0], [1, Number.NaN], [0, 0]]))).toBeNull();
    expect(parseWgs84Geometry({ type: "Point", coordinates: [0, 0] })).toBeNull();
  });

  it("derives one bounding outline per polygon component", () => {
    const result = normalizeCatalogFootprint({
      id: "multi",
      geometry: {
        type: "MultiPolygon",
        coordinates: [
          [[[1, 4], [3, 4], [3, 2], [1, 2], [1, 4]]],
          [[[-20, -5], [-10, -5], [-10, -8], [-20, -8], [-20, -5]]],
        ],
      },
    });
    expect(result.usable).toBe(true);
    if (!result.usable) return;
    expect(result.footprint.source).toBe("geometry");
    expect(result.footprint.parts.map((part) => part.bounds)).toEqual([
      [1, 2, 3, 4],
      [-20, -8, -10, -5],
    ]);
    expect(result.footprint.parts[0].ring).toEqual([
      [1, 4], [3, 4], [3, 2], [1, 2], [1, 4],
    ]);
  });

  it("splits antimeridian-crossing geometry and explicit fallback bounds", () => {
    const geometryResult = normalizeCatalogFootprint({
      id: "dateline",
      geometry: polygon([[179, 10], [-178, 10], [-178, -2], [179, -2], [179, 10]]),
    });
    expect(geometryResult.usable && geometryResult.footprint.parts.map((part) => part.bounds)).toEqual([
      [179, -2, 180, 10],
      [-180, -2, -178, 10],
    ]);

    const bboxResult = normalizeCatalogFootprint({
      id: "bbox",
      geometry: null,
      bbox: [170, -5, -175, 5],
    });
    expect(bboxResult.usable && bboxResult.footprint.source).toBe("bbox");
    expect(bboxResult.usable && bboxResult.footprint.parts.map((part) => part.bounds)).toEqual([
      [170, -5, 180, 5],
      [-180, -5, -175, 5],
    ]);
  });

  it("uses a valid bbox after invalid geometry and counts unusable records", () => {
    const normalized = normalizeCatalogFootprints([
      { id: "fallback", geometry: { type: "Point", coordinates: [0, 0] }, bbox: [-2, -1, 2, 1] },
      { id: "missing" },
      { id: "bad", geometry: polygon([[0, 0], [999, 0], [1, 1], [0, 0]]), bbox: [0, -100, 1, 1] },
    ]);
    expect(normalized.footprints).toHaveLength(1);
    expect(normalized.footprints[0]).toMatchObject({ recordId: "fallback", source: "bbox" });
    expect(normalized.unusableCount).toBe(2);
  });
});

describe("image corner placement", () => {
  it("accepts clockwise corners, including across the antimeridian", () => {
    expect(validateClockwiseImageCorners([
      [-10, 10], [10, 10], [10, -10], [-10, -10],
    ])).toEqual([
      [-10, 10], [10, 10], [10, -10], [-10, -10],
    ]);
    expect(validateClockwiseImageCorners([
      [179, 10], [-179, 10], [-179, -10], [179, -10],
    ])).not.toBeNull();
  });

  it("rejects counter-clockwise, repeated, self-intersecting, and invalid corners", () => {
    expect(validateClockwiseImageCorners([
      [-10, 10], [-10, -10], [10, -10], [10, 10],
    ])).toBeNull();
    expect(validateClockwiseImageCorners([[0, 1], [1, 1], [1, 0], [1, 0]])).toBeNull();
    expect(validateClockwiseImageCorners([[0, 1], [1, 0], [0, 0], [1, 1]])).toBeNull();
    expect(validateClockwiseImageCorners([[0, 1], [1, 1], [1, -91], [0, 0]])).toBeNull();
  });

  it("returns pixel coordinates in MapLibre image-corner order", () => {
    expect(imageEdgePixels(1024, 512)).toEqual([
      { x: 0, y: 0, corner: "top-left" },
      { x: 1023, y: 0, corner: "top-right" },
      { x: 1023, y: 511, corner: "bottom-right" },
      { x: 0, y: 511, corner: "bottom-left" },
    ]);
    expect(imageEdgePixels(0, 512)).toEqual([]);
    expect(imageEdgePixels(12.5, 10)).toEqual([]);
  });
});

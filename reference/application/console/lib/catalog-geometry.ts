// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

export type GeoPosition = readonly [longitude: number, latitude: number];

export type GeoBounds = readonly [
  west: number,
  south: number,
  east: number,
  north: number,
];

export type FootprintPart = {
  key: string;
  bounds: GeoBounds;
  ring: readonly [
    GeoPosition,
    GeoPosition,
    GeoPosition,
    GeoPosition,
    GeoPosition,
  ];
};

export type CatalogFootprint = {
  recordId: string;
  source: "geometry" | "bbox";
  parts: readonly FootprintPart[];
};

export type FootprintInput = {
  id: string;
  geometry?: unknown;
  bbox?: unknown;
};

export type FootprintResult =
  | { usable: true; footprint: CatalogFootprint }
  | { usable: false; recordId: string; reason: "invalid-geometry" | "missing-geometry" };

export type FootprintCollection = {
  footprints: CatalogFootprint[];
  unusableCount: number;
};

export type ImageCornerCoordinates = readonly [
  GeoPosition,
  GeoPosition,
  GeoPosition,
  GeoPosition,
];

export type ImageEdgePixel = {
  x: number;
  y: number;
  corner: "top-left" | "top-right" | "bottom-right" | "bottom-left";
};

type PolygonGeometry = {
  type: "Polygon";
  coordinates: GeoPosition[][];
};

type MultiPolygonGeometry = {
  type: "MultiPolygon";
  coordinates: GeoPosition[][][];
};

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isGeoPosition(value: unknown): value is GeoPosition {
  return (
    Array.isArray(value) &&
    value.length >= 2 &&
    typeof value[0] === "number" &&
    Number.isFinite(value[0]) &&
    value[0] >= -180 &&
    value[0] <= 180 &&
    typeof value[1] === "number" &&
    Number.isFinite(value[1]) &&
    value[1] >= -90 &&
    value[1] <= 90
  );
}

function positionsEqual(left: GeoPosition, right: GeoPosition) {
  return left[0] === right[0] && left[1] === right[1];
}

function parseRing(value: unknown): GeoPosition[] | null {
  if (!Array.isArray(value) || value.length < 4 || !value.every(isGeoPosition)) {
    return null;
  }
  const positions = value.map((position) => [position[0], position[1]] as GeoPosition);
  return positionsEqual(positions[0], positions[positions.length - 1])
    ? positions
    : null;
}

function parsePolygonCoordinates(value: unknown): GeoPosition[][] | null {
  if (!Array.isArray(value) || value.length === 0) return null;
  const rings = value.map(parseRing);
  return rings.every((ring): ring is GeoPosition[] => ring !== null) ? rings : null;
}

export function parseWgs84Geometry(
  value: unknown,
): PolygonGeometry | MultiPolygonGeometry | null {
  if (!isRecord(value) || typeof value.type !== "string") return null;
  if (value.type === "Polygon") {
    const coordinates = parsePolygonCoordinates(value.coordinates);
    return coordinates ? { type: "Polygon", coordinates } : null;
  }
  if (value.type === "MultiPolygon" && Array.isArray(value.coordinates)) {
    const coordinates = value.coordinates.map(parsePolygonCoordinates);
    if (
      coordinates.length > 0 &&
      coordinates.every((polygon): polygon is GeoPosition[][] => polygon !== null)
    ) {
      return { type: "MultiPolygon", coordinates };
    }
  }
  return null;
}

function longitudeBounds(
  positions: readonly GeoPosition[],
  crossesAntimeridian: boolean,
): readonly [number, number] {
  const longitudes = positions.map((position) => position[0]);
  if (!crossesAntimeridian) {
    return [Math.min(...longitudes), Math.max(...longitudes)];
  }

  const normalized = [...new Set(longitudes.map((longitude) =>
    longitude < 0 ? longitude + 360 : longitude,
  ))].sort((left, right) => left - right);
  if (normalized.length === 1) {
    const longitude = normalized[0] > 180 ? normalized[0] - 360 : normalized[0];
    return [longitude, longitude];
  }

  let largestGapIndex = 0;
  let largestGap = -1;
  for (let index = 0; index < normalized.length; index += 1) {
    const next = index === normalized.length - 1 ? normalized[0] + 360 : normalized[index + 1];
    const gap = next - normalized[index];
    if (gap > largestGap) {
      largestGap = gap;
      largestGapIndex = index;
    }
  }
  const westValue = normalized[(largestGapIndex + 1) % normalized.length];
  const eastValue = normalized[largestGapIndex];
  return [
    westValue > 180 ? westValue - 360 : westValue,
    eastValue > 180 ? eastValue - 360 : eastValue,
  ];
}

function splitBounds(bounds: GeoBounds): GeoBounds[] {
  const [west, south, east, north] = bounds;
  return west <= east
    ? [bounds]
    : [
        [west, south, 180, north],
        [-180, south, east, north],
      ];
}

function boundsForPolygon(polygon: readonly GeoPosition[][]): GeoBounds[] {
  const positions = polygon.flat();
  const crossesAntimeridian = polygon.some((ring) =>
    ring.some((position, index) =>
      index > 0 && Math.abs(position[0] - ring[index - 1][0]) > 180,
    ),
  );
  const [west, east] = longitudeBounds(positions, crossesAntimeridian);
  const latitudes = positions.map((position) => position[1]);
  return splitBounds([west, Math.min(...latitudes), east, Math.max(...latitudes)]);
}

function parseBbox(value: unknown): GeoBounds | null {
  if (
    !Array.isArray(value) ||
    value.length !== 4 ||
    !value.every((coordinate) => typeof coordinate === "number" && Number.isFinite(coordinate))
  ) {
    return null;
  }
  const [west, south, east, north] = value;
  if (
    west < -180 ||
    west > 180 ||
    east < -180 ||
    east > 180 ||
    south < -90 ||
    north > 90 ||
    south > north
  ) {
    return null;
  }
  return [west, south, east, north];
}

export function boundsRing(bounds: GeoBounds): FootprintPart["ring"] {
  const [west, south, east, north] = bounds;
  return [
    [west, north],
    [east, north],
    [east, south],
    [west, south],
    [west, north],
  ];
}

function makeFootprint(
  recordId: string,
  source: CatalogFootprint["source"],
  bounds: readonly GeoBounds[],
): CatalogFootprint {
  return {
    recordId,
    source,
    parts: bounds.map((partBounds, index) => ({
      key: `${recordId}:${index}`,
      bounds: partBounds,
      ring: boundsRing(partBounds),
    })),
  };
}

export function normalizeCatalogFootprint(input: FootprintInput): FootprintResult {
  const geometry = parseWgs84Geometry(input.geometry);
  if (geometry) {
    const polygons = geometry.type === "Polygon" ? [geometry.coordinates] : geometry.coordinates;
    return {
      usable: true,
      footprint: makeFootprint(input.id, "geometry", polygons.flatMap(boundsForPolygon)),
    };
  }

  const fallback = parseBbox(input.bbox);
  if (fallback) {
    return {
      usable: true,
      footprint: makeFootprint(input.id, "bbox", splitBounds(fallback)),
    };
  }
  return {
    usable: false,
    recordId: input.id,
    reason: input.geometry == null ? "missing-geometry" : "invalid-geometry",
  };
}

export function normalizeCatalogFootprints(
  inputs: readonly FootprintInput[],
): FootprintCollection {
  const footprints: CatalogFootprint[] = [];
  let unusableCount = 0;
  for (const input of inputs) {
    const result = normalizeCatalogFootprint(input);
    if (result.usable) footprints.push(result.footprint);
    else unusableCount += 1;
  }
  return { footprints, unusableCount };
}

function unwrapLongitudes(corners: ImageCornerCoordinates): number[] {
  const result = [corners[0][0]];
  for (let index = 1; index < corners.length; index += 1) {
    let longitude = corners[index][0];
    while (longitude - result[index - 1] > 180) longitude -= 360;
    while (longitude - result[index - 1] < -180) longitude += 360;
    result.push(longitude);
  }
  return result;
}

function orientation(
  first: readonly [number, number],
  second: readonly [number, number],
  third: readonly [number, number],
) {
  return (
    (second[0] - first[0]) * (third[1] - first[1]) -
    (second[1] - first[1]) * (third[0] - first[0])
  );
}

function segmentsIntersect(
  first: readonly [number, number],
  second: readonly [number, number],
  third: readonly [number, number],
  fourth: readonly [number, number],
) {
  const firstSide = orientation(first, second, third);
  const secondSide = orientation(first, second, fourth);
  const thirdSide = orientation(third, fourth, first);
  const fourthSide = orientation(third, fourth, second);
  return firstSide * secondSide <= 0 && thirdSide * fourthSide <= 0;
}

export function validateClockwiseImageCorners(value: unknown): ImageCornerCoordinates | null {
  if (!Array.isArray(value) || value.length !== 4 || !value.every(isGeoPosition)) return null;
  const corners = value.map((corner) => [corner[0], corner[1]] as GeoPosition) as unknown as ImageCornerCoordinates;
  if (corners.some((corner, index) => corners.some(
    (candidate, candidateIndex) => candidateIndex !== index && positionsEqual(corner, candidate),
  ))) return null;

  const longitudes = unwrapLongitudes(corners);
  const points = corners.map((corner, index) => [longitudes[index], corner[1]] as const);
  if (segmentsIntersect(points[0], points[1], points[2], points[3])) return null;
  if (segmentsIntersect(points[1], points[2], points[3], points[0])) return null;

  const turns = points.map((point, index) =>
    orientation(point, points[(index + 1) % points.length], points[(index + 2) % points.length]),
  );
  if (turns.some((turn) => turn >= -Number.EPSILON)) return null;

  const signedArea = points.reduce((area, point, index) => {
    const next = points[(index + 1) % points.length];
    return area + point[0] * next[1] - next[0] * point[1];
  }, 0) / 2;
  return signedArea < -Number.EPSILON ? corners : null;
}

export function imageEdgePixels(width: number, height: number): readonly ImageEdgePixel[] {
  if (!Number.isInteger(width) || width <= 0 || !Number.isInteger(height) || height <= 0) {
    return [];
  }
  return [
    { x: 0, y: 0, corner: "top-left" },
    { x: width - 1, y: 0, corner: "top-right" },
    { x: width - 1, y: height - 1, corner: "bottom-right" },
    { x: 0, y: height - 1, corner: "bottom-left" },
  ];
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

export type GeoPosition = [number, number];

export type GeoMapTile = {
  key: string;
  href: string;
  x: number;
  y: number;
};

export type GeoMapViewport = {
  center: GeoPosition;
  zoom: number;
  project: (position: GeoPosition) => GeoPosition;
  unproject: (position: GeoPosition) => GeoPosition;
  tiles: GeoMapTile[];
  scaleLabel: string;
  scaleWidth: number;
};

export const GEO_MAP_TILE_SIZE = 256;
const WEB_MERCATOR_LIMIT = 85.05112878;

function worldX(longitude: number, zoom: number) {
  return ((longitude + 180) / 360) * GEO_MAP_TILE_SIZE * 2 ** zoom;
}

function worldY(latitude: number, zoom: number) {
  const clamped = Math.max(
    -WEB_MERCATOR_LIMIT,
    Math.min(WEB_MERCATOR_LIMIT, latitude),
  );
  const radians = (clamped * Math.PI) / 180;
  return (
    ((1 - Math.log(Math.tan(radians) + 1 / Math.cos(radians)) / Math.PI) /
      2) *
    GEO_MAP_TILE_SIZE *
    2 ** zoom
  );
}

function longitudeAt(world: number, zoom: number) {
  return (world / (GEO_MAP_TILE_SIZE * 2 ** zoom)) * 360 - 180;
}

function latitudeAt(world: number, zoom: number) {
  const normalized =
    1 - (2 * world) / (GEO_MAP_TILE_SIZE * 2 ** zoom);
  return (Math.atan(Math.sinh(Math.PI * normalized)) * 180) / Math.PI;
}

function niceScale(meters: number) {
  const power = 10 ** Math.floor(Math.log10(Math.max(meters, 1)));
  const normalized = meters / power;
  const factor = normalized >= 5 ? 5 : normalized >= 2 ? 2 : 1;
  return factor * power;
}

export function paddedGeoBounds(
  bounds: readonly [number, number, number, number],
): readonly [number, number, number, number] {
  const [minLongitude, minLatitude, maxLongitude, maxLatitude] = bounds;
  const longitudePadding = Math.max(
    (maxLongitude - minLongitude) * 0.35,
    0.015,
  );
  const latitudePadding = Math.max(
    (maxLatitude - minLatitude) * 0.35,
    0.015,
  );
  return [
    Math.max(-180, minLongitude - longitudePadding),
    Math.max(-WEB_MERCATOR_LIMIT, minLatitude - latitudePadding),
    Math.min(180, maxLongitude + longitudePadding),
    Math.min(WEB_MERCATOR_LIMIT, maxLatitude + latitudePadding),
  ];
}

export function createGeoMapViewport(
  bounds: readonly [number, number, number, number],
  width: number,
  height: number,
): GeoMapViewport {
  const [minLongitude, minLatitude, maxLongitude, maxLatitude] = bounds;
  const center: GeoPosition = [
    (minLongitude + maxLongitude) / 2,
    (minLatitude + maxLatitude) / 2,
  ];
  let zoom = 1;
  for (let candidate = 16; candidate >= 1; candidate -= 1) {
    const projectedWidth = Math.abs(
      worldX(maxLongitude, candidate) - worldX(minLongitude, candidate),
    );
    const projectedHeight = Math.abs(
      worldY(maxLatitude, candidate) - worldY(minLatitude, candidate),
    );
    if (projectedWidth <= width * 0.68 && projectedHeight <= height * 0.64) {
      zoom = candidate;
      break;
    }
  }

  const centerX = worldX(center[0], zoom);
  const centerY = worldY(center[1], zoom);
  const topLeftX = centerX - width / 2;
  const topLeftY = centerY - height / 2;
  const project = ([longitude, latitude]: GeoPosition): GeoPosition => [
    worldX(longitude, zoom) - topLeftX,
    worldY(latitude, zoom) - topLeftY,
  ];
  const unproject = ([x, y]: GeoPosition): GeoPosition => [
    longitudeAt(x + topLeftX, zoom),
    latitudeAt(y + topLeftY, zoom),
  ];

  const tiles: GeoMapTile[] = [];
  const tileCount = 2 ** zoom;
  const firstX = Math.floor(topLeftX / GEO_MAP_TILE_SIZE);
  const lastX = Math.floor((topLeftX + width) / GEO_MAP_TILE_SIZE);
  const firstY = Math.max(0, Math.floor(topLeftY / GEO_MAP_TILE_SIZE));
  const lastY = Math.min(
    tileCount - 1,
    Math.floor((topLeftY + height) / GEO_MAP_TILE_SIZE),
  );
  for (let tileY = firstY; tileY <= lastY; tileY += 1) {
    for (let tileX = firstX; tileX <= lastX; tileX += 1) {
      const wrappedX = ((tileX % tileCount) + tileCount) % tileCount;
      tiles.push({
        key: `${zoom}-${wrappedX}-${tileY}-${tileX}`,
        href: `https://tile.openstreetmap.org/${zoom}/${wrappedX}/${tileY}.png`,
        x: tileX * GEO_MAP_TILE_SIZE - topLeftX,
        y: tileY * GEO_MAP_TILE_SIZE - topLeftY,
      });
    }
  }

  const metersPerPixel =
    (156543.03392 * Math.cos((center[1] * Math.PI) / 180)) / 2 ** zoom;
  const scaleMeters = niceScale(metersPerPixel * 120);
  const scaleKilometers = scaleMeters / 1000;
  return {
    center,
    zoom,
    project,
    unproject,
    tiles,
    scaleWidth: scaleMeters / metersPerPixel,
    scaleLabel:
      scaleMeters >= 1000
        ? `${
            Number.isInteger(scaleKilometers)
              ? scaleKilometers
              : scaleKilometers.toFixed(1)
          } km`
        : `${Math.round(scaleMeters)} m`,
  };
}

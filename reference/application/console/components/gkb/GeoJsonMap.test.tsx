// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { GeoJsonMap } from "./GeoJsonMap";

const geometries = [
  { type: "Point", coordinates: [0, 0] },
  { type: "MultiPoint", coordinates: [[0, 0], [1, 1]] },
  { type: "LineString", coordinates: [[0, 0], [1, 1]] },
  { type: "MultiLineString", coordinates: [[[0, 0], [1, 1]]] },
  { type: "Polygon", coordinates: [[[0, 0], [1, 0], [1, 1], [0, 0]]] },
  {
    type: "MultiPolygon",
    coordinates: [[[[0, 0], [1, 0], [1, 1], [0, 0]]]],
  },
];

describe("GeoJSON map", () => {
  it.each(geometries)("renders $type over geographic context", (geometry) => {
    render(<GeoJsonMap geometry={geometry} />);
    expect(
      screen.getByRole("img", { name: `Artifact geometry: ${geometry.type}` }),
    ).toBeInTheDocument();
    expect(screen.getByText(/OpenStreetMap contributors/)).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /OpenStreetMap contributors/ })).toHaveAttribute(
      "href", "https://www.openstreetmap.org/copyright",
    );
    expect(
      screen.getByRole("link", { name: /Open in OpenStreetMap/ }),
    ).toHaveAttribute("rel", "noopener noreferrer");
  });

  it("anchors the reported Florida artifact to its Web Mercator tiles", () => {
    const { container } = render(
      <GeoJsonMap
        geometry={{
          type: "Polygon",
          coordinates: [[
            [-80.69153013728067, 28.54592762155847],
            [-80.64915183392998, 28.54592762155847],
            [-80.64915183392998, 28.55066913732691],
            [-80.69153013728067, 28.55066913732691],
            [-80.69153013728067, 28.54592762155847],
          ]],
        }}
      />,
    );

    expect(
      container.querySelector(
        'image[href="https://tile.openstreetmap.org/13/2260/3417.png"]',
      ),
    ).not.toBeNull();
    expect(
      screen.getByText(/Center: 28\.54830°, -80\.67034°/),
    ).toBeInTheDocument();
    expect(
      screen.getByRole("link", { name: /Open in OpenStreetMap/ }),
    ).toHaveAttribute(
      "href",
      "https://www.openstreetmap.org/#map=13/28.54830/-80.67034",
    );
  });

  it("keeps geometry and a labelled grid when the basemap is hidden", () => {
    const { container } = render(
      <GeoJsonMap
        geometry={{
          type: "LineString",
          coordinates: [[-80.69, 28.54], [-80.65, 28.55]],
        }}
      />,
    );

    fireEvent.click(
      screen.getByRole("button", { name: "Toggle geographic basemap" }),
    );

    expect(container.querySelector("image")).toBeNull();
    expect(
      container.querySelector('[data-geometry-kind="line"]'),
    ).not.toBeNull();
    expect(screen.getByText(/labelled geographic grid/)).toBeInTheDocument();
  });

  it.each([
    [{ type: "Point", coordinates: [0, 0] }, "point", 1],
    [{ type: "MultiPoint", coordinates: [[0, 0], [1, 1]] }, "point", 2],
    [{ type: "LineString", coordinates: [[0, 0], [1, 1]] }, "line", 1],
    [
      { type: "MultiLineString", coordinates: [[[0, 0], [1, 1]]] },
      "line",
      1,
    ],
    [
      { type: "Polygon", coordinates: [[[0, 0], [1, 0], [0, 0]]] },
      "polygon",
      1,
    ],
    [
      {
        type: "MultiPolygon",
        coordinates: [[[[0, 0], [1, 0], [0, 0]]]],
      },
      "polygon",
      1,
    ],
  ] as const)(
    "renders every coordinate in %s as finite projected %s primitives",
    (geometry, primitive, count) => {
      const { container } = render(<GeoJsonMap geometry={geometry} />);
      const nodes = container.querySelectorAll(
        `[data-geometry-kind="${primitive}"]`,
      );
      expect(nodes).toHaveLength(count);
      for (const node of nodes) {
        expect(node.outerHTML).not.toMatch(/NaN|Infinity/);
      }
    },
  );

  it("renders polygon holes with the even-odd fill rule", () => {
    const { container } = render(
      <GeoJsonMap
        geometry={{
          type: "Polygon",
          coordinates: [
            [[0, 0], [4, 0], [4, 4], [0, 4], [0, 0]],
            [[1, 1], [1, 2], [2, 2], [2, 1], [1, 1]],
          ],
        }}
      />,
    );

    const polygon = container.querySelector('path[fill-rule="evenodd"]');
    expect(polygon).not.toBeNull();
    expect(polygon?.getAttribute("d")?.match(/M /g)).toHaveLength(2);
  });

  it.each([
    { type: "Point", coordinates: [] },
    { type: "Point", coordinates: [181, 20] },
    { type: "GeometryCollection", geometries: [] },
  ])("renders a clear inert state for unusable geometry", (geometry) => {
    render(<GeoJsonMap geometry={geometry} />);

    expect(
      screen.getByRole("status"),
    ).toHaveTextContent("No supported artifact geometry is available.");
    expect(screen.queryByRole("img")).not.toBeInTheDocument();
  });

  it("does not mislabel non-WGS84 canonical coordinates", () => {
    render(
      <GeoJsonMap
        geometry={{
          type: "Point",
          coordinates: [500000, 3200000],
          crs: "EPSG:32617",
        }}
      />,
    );

    expect(screen.getByRole("status")).toHaveTextContent(
      "Geographic preview is unavailable",
    );
    expect(screen.getByText("EPSG:32617")).toBeInTheDocument();
    expect(screen.queryByRole("img")).not.toBeInTheDocument();
  });
});

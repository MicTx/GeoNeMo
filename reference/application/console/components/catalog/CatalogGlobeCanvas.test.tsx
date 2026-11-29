// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { createRef } from "react";
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import {
  CatalogGlobeCanvas,
  type CatalogGlobeCanvasHandle,
  type CatalogGlobeFootprints,
} from "./CatalogGlobeCanvas";

const mapState = vi.hoisted(() => ({
  instances: [] as any[],
  resizeObservers: [] as any[],
  workerUrls: [] as string[],
}));

vi.mock("maplibre-gl", () => {
  class FakeMap {
    handlers = new Map<string, Array<(event?: any) => void>>();
    sources = new Map<string, any>();
    layers = new Map<string, any>();
    canvas = document.createElement("canvas");
    styleLoaded = false;
    setProjection = vi.fn(() => {
      if (!this.styleLoaded) throw new Error("Style is not done loading");
    });
    setFilter = vi.fn();
    fitBounds = vi.fn();
    easeTo = vi.fn();
    zoomIn = vi.fn();
    zoomOut = vi.fn();
    getVerticalFieldOfView = vi.fn(() => 36.87);
    resize = vi.fn();
    remove = vi.fn();
    addSource = vi.fn((id: string, source: any) => this.sources.set(id, source));
    removeSource = vi.fn((id: string) => this.sources.delete(id));
    addLayer = vi.fn((layer: any) => this.layers.set(layer.id, layer));
    removeLayer = vi.fn((id: string) => this.layers.delete(id));

    constructor(public options: any) {
      for (const [id, source] of Object.entries(options.style.sources) as Array<[string, any]>) {
        this.sources.set(id, id === "catalog-footprints" ? { ...source, setData: vi.fn() } : source);
      }
      for (const layer of options.style.layers) this.layers.set(layer.id, layer);
      options.container.appendChild(this.canvas);
      mapState.instances.push(this);
    }

    eventKey(name: string, layer?: string) { return layer ? `${name}:${layer}` : name; }
    on(name: string, layerOrCallback: string | ((event?: any) => void), callback?: (event?: any) => void) {
      const layer = typeof layerOrCallback === "string" ? layerOrCallback : undefined;
      const handler = typeof layerOrCallback === "function" ? layerOrCallback : callback!;
      const key = this.eventKey(name, layer);
      this.handlers.set(key, [...(this.handlers.get(key) ?? []), handler]);
      return this;
    }
    once(name: string, callback: (event?: any) => void) {
      const wrapped = (event?: any) => {
        callback(event);
        this.handlers.set(name, (this.handlers.get(name) ?? []).filter((item) => item !== wrapped));
      };
      this.handlers.set(name, [...(this.handlers.get(name) ?? []), wrapped]);
      return this;
    }
    emit(name: string, event?: any, layer?: string) {
      if (name === "style.load") this.styleLoaded = true;
      for (const handler of [...(this.handlers.get(this.eventKey(name, layer)) ?? [])]) handler(event);
    }
    getSource(id: string) { return this.sources.get(id); }
    getLayer(id: string) { return this.layers.get(id); }
    getCanvas() { return this.canvas; }
  }
  return {
    Map: FakeMap,
    setWorkerUrl: (url: string) => mapState.workerUrls.push(url),
  };
});

const firstFootprints: CatalogGlobeFootprints = {
  type: "FeatureCollection",
  features: [{
    type: "Feature",
    properties: { recordId: "scene-1" },
    geometry: {
      type: "Polygon",
      coordinates: [[[-10, 5], [15, 5], [15, 20], [-10, 20], [-10, 5]]],
    },
  }],
};

const secondFootprints: CatalogGlobeFootprints = {
  type: "FeatureCollection",
  features: [{
    type: "Feature",
    properties: { recordId: "scene-2" },
    geometry: {
      type: "Polygon",
      coordinates: [[[20, 30], [25, 30], [25, 35], [20, 35], [20, 30]]],
    },
  }],
};

describe("CatalogGlobeCanvas", () => {
  beforeEach(() => {
    mapState.instances.length = 0;
    mapState.resizeObservers.length = 0;
    mapState.workerUrls.length = 0;
    vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue({} as never);
    vi.stubGlobal("ResizeObserver", class {
      disconnect = vi.fn();
      observe = vi.fn();
      constructor() { mapState.resizeObservers.push(this); }
    });
  });

  it("sets up the local globe style and selects clicked footprints", async () => {
    const onSelect = vi.fn();
    const onStatus = vi.fn();
    render(
      <CatalogGlobeCanvas
        footprints={firstFootprints}
        selectedId={null}
        onSelect={onSelect}
        onRendererStatusChange={onStatus}
      />,
    );
    const map = mapState.instances[0];
    expect(mapState.workerUrls).toEqual(["/vendor/maplibre/maplibre-gl-worker.mjs"]);
    expect(map.options.style.sources["catalog-basemap"].data).toBe("/maps/ne_110m_land.geojson");
    expect(map.options.style.sources["catalog-footprints"].data).toBe(firstFootprints);
    expect(map.options.style.layers.map((layer: any) => layer.id)).toEqual(
      expect.arrayContaining([
        "catalog-footprint-outlines",
        "catalog-selected-footprint",
        "catalog-footprint-hit-targets",
      ]),
    );
    expect(map.options.style.projection).toBeUndefined();
    expect(map.setProjection).not.toHaveBeenCalled();
    expect(map.options.zoom).toBe(2.2);
    expect(map.options.minZoom).toBe(2);
    expect(map.options.renderWorldCopies).toBeUndefined();

    act(() => map.emit("style.load"));
    expect(map.setProjection).toHaveBeenCalledWith({ type: "vertical-perspective" });
    act(() => map.emit("load"));
    await waitFor(() => expect(onStatus).toHaveBeenCalledWith("ready"));
    expect(map.getSource("catalog-footprints").setData).toHaveBeenCalledWith(firstFootprints);
    expect(map.fitBounds).toHaveBeenCalledWith(
      [[-10, 5], [15, 20]],
      expect.objectContaining({ maxZoom: 8 }),
    );

    act(() => map.emit(
      "click",
      { features: [{ properties: { recordId: "scene-1" } }] },
      "catalog-footprint-hit-targets",
    ));
    expect(onSelect).toHaveBeenCalledWith("scene-1");
  });

  it("updates one footprint source, selection, overlays, and focus without rebuilding", () => {
    const ref = createRef<CatalogGlobeCanvasHandle>();
    const rendered = render(
      <CatalogGlobeCanvas
        ref={ref}
        footprints={firstFootprints}
        selectedId={null}
        onSelect={vi.fn()}
      />,
    );
    const map = mapState.instances[0];
    act(() => map.emit("load"));
    const source = map.getSource("catalog-footprints");

    rendered.rerender(
      <CatalogGlobeCanvas
        ref={ref}
        footprints={secondFootprints}
        selectedId="scene-2"
        focusRequest={{ bounds: [20, 30, 25, 35], token: 1 }}
        overlays={[{
          id: "scene-2",
          url: "/api/services/v1/media/preview?width=1024",
          coordinates: [[20, 35], [25, 35], [25, 30], [20, 30]],
          opacity: 0.6,
        }]}
        onSelect={vi.fn()}
      />,
    );

    expect(mapState.instances).toHaveLength(1);
    expect(source.setData).toHaveBeenLastCalledWith(secondFootprints);
    expect(map.setFilter).toHaveBeenLastCalledWith(
      "catalog-selected-footprint",
      ["==", ["get", "recordId"], "scene-2"],
    );
    expect(map.addSource).toHaveBeenCalledWith(
      "catalog-image-source-scene-2",
      expect.objectContaining({ type: "image", url: expect.stringContaining("width=1024") }),
    );
    expect(map.addLayer).toHaveBeenCalledWith(
      expect.objectContaining({
        id: "catalog-image-layer-scene-2",
        paint: { "raster-opacity": 0.6 },
      }),
      "catalog-footprint-outlines",
    );
    expect(map.fitBounds).toHaveBeenCalledWith(
      [[20, 30], [25, 35]],
      expect.objectContaining({ padding: 64 }),
    );

    act(() => ref.current?.fitFootprints());
    expect(map.fitBounds).toHaveBeenLastCalledWith(
      [[20, 30], [25, 35]],
      expect.objectContaining({ maxZoom: 8 }),
    );
  });

  it("supports a full world camera, zoom controls, and feature colors for GKB", () => {
    const ref = createRef<CatalogGlobeCanvasHandle>();
    render(<CatalogGlobeCanvas ref={ref} footprints={firstFootprints} selectedId={null}
      startAtWorld featureColors reducedMotion onSelect={vi.fn()}
      ariaLabel="Interactive GKB artifact globe" />);
    const map = mapState.instances[0];
    const panel = screen.getByRole("application");
    Object.defineProperty(panel, "clientWidth", { value: 720 });
    Object.defineProperty(panel, "clientHeight", { value: 384 });
    expect(map.options.minZoom).toBe(-2);
    expect(map.options.style.layers.find((layer: any) => layer.id === "catalog-footprint-outlines").paint["line-color"])
      .toEqual(["get", "color"]);
    act(() => map.emit("style.load"));
    act(() => map.emit("load"));
    expect(map.fitBounds).not.toHaveBeenCalled();
    expect(map.easeTo).toHaveBeenCalledWith(expect.objectContaining({
      center: [0, 12], bearing: 0, pitch: 0, duration: 0,
    }));
    expect(map.easeTo.mock.calls[0][0].zoom).toBeGreaterThan(1);
    expect(map.easeTo.mock.calls[0][0].zoom).toBeLessThan(2);
    act(() => { ref.current?.zoomIn(); ref.current?.zoomOut(); ref.current?.worldOverview(); });
    expect(map.zoomIn).toHaveBeenCalledWith({ duration: 0 });
    expect(map.zoomOut).toHaveBeenCalledWith({ duration: 0 });
    expect(map.easeTo).toHaveBeenCalledTimes(2);
  });

  it("limits image overlays to eight and cleans up MapLibre resources", () => {
    const overlays = Array.from({ length: 10 }, (_, index) => ({
      id: `scene-${index}`,
      url: `/preview/${index}`,
      coordinates: [[0, 1], [1, 1], [1, 0], [0, 0]] as [
        [number, number], [number, number], [number, number], [number, number],
      ],
      visible: index !== 1,
    }));
    const rendered = render(
      <CatalogGlobeCanvas
        footprints={firstFootprints}
        selectedId={null}
        overlays={overlays}
        onSelect={vi.fn()}
      />,
    );
    const map = mapState.instances[0];
    act(() => map.emit("load"));
    expect(map.addSource).toHaveBeenCalledTimes(8);
    expect(map.addLayer).toHaveBeenCalledTimes(8);
    expect(map.addLayer.mock.calls[1][0].layout.visibility).toBe("none");

    rendered.unmount();
    expect(map.remove).toHaveBeenCalledTimes(1);
    expect(mapState.resizeObservers[0].disconnect).toHaveBeenCalled();
  });

  it("removes a failed image overlay without taking down the footprint globe", () => {
    const onOverlayError = vi.fn();
    render(
      <CatalogGlobeCanvas
        footprints={firstFootprints}
        selectedId={null}
        overlays={[{
          id: "scene-1",
          url: "/broken-preview",
          coordinates: [[0, 1], [1, 1], [1, 0], [0, 0]],
        }]}
        onSelect={vi.fn()}
        onOverlayError={onOverlayError}
      />,
    );
    const map = mapState.instances[0];
    act(() => map.emit("load"));
    act(() => map.emit("error", {
      sourceId: "catalog-image-source-scene-1",
      error: new Error("preview failed"),
    }));

    expect(onOverlayError).toHaveBeenCalledWith("scene-1", expect.any(Error));
    expect(map.removeLayer).toHaveBeenCalledWith("catalog-image-layer-scene-1");
    expect(map.removeSource).toHaveBeenCalledWith("catalog-image-source-scene-1");
    expect(map.remove).not.toHaveBeenCalled();
  });

  it("turns context loss into an accessible fallback", async () => {
    const onStatus = vi.fn();
    render(
      <CatalogGlobeCanvas
        footprints={firstFootprints}
        selectedId={null}
        onSelect={vi.fn()}
        onRendererStatusChange={onStatus}
      />,
    );
    const map = mapState.instances[0];
    act(() => map.emit("load"));
    fireEvent(map.canvas, new Event("webglcontextlost", { cancelable: true }));
    expect(await screen.findByRole("alert")).toHaveTextContent("WebGL rendering context was lost");
    expect(onStatus).toHaveBeenLastCalledWith("error", expect.any(Error));
    expect(map.remove).toHaveBeenCalledTimes(1);
  });
});

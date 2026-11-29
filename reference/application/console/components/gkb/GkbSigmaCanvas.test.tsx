// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { createRef } from "react";
import { act, render, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { GkbVisualizationResponse } from "@/lib/types";
import { buildGkbGraphModel } from "./gkb-graph-model";
import { GkbSigmaCanvas, type GkbSigmaCanvasHandle } from "./GkbSigmaCanvas";

const sigmaState = vi.hoisted(() => ({ instances: [] as any[], throwOnConstruct: false }));

vi.mock("sigma", () => {
  class FakeSigma {
    handlers = new Map<string, (payload?: any) => void>();
    canvases = { nodes: document.createElement("canvas"), edges: document.createElement("canvas") };
    camera = {
      ratio: 1,
      disable: vi.fn(),
      enable: vi.fn(),
      getState: vi.fn(() => ({ x: 0.5, y: 0.5, ratio: 1, angle: 0 })),
      setState: vi.fn(),
      animate: vi.fn(() => Promise.resolve()),
    };
    kill = vi.fn();
    setSettings = vi.fn();
    refresh = vi.fn();
    scheduleRefresh = vi.fn();
    resize = vi.fn();
    customBBox: any = null;
    constructor(public graph: any, public container: HTMLElement, public settings: any) {
      if (sigmaState.throwOnConstruct) throw new Error("No WebGL context");
      Object.values(this.canvases).forEach((canvas) => container.appendChild(canvas));
      sigmaState.instances.push(this);
    }
    on(name: string, callback: (payload?: any) => void) { this.handlers.set(name, callback); return this; }
    getCamera() { return this.camera; }
    getCanvases() { return this.canvases; }
    getBBox() { return { x: [0, 1], y: [0, 1] }; }
    getCustomBBox() { return this.customBBox; }
    setCustomBBox(value: any) { this.customBBox = value; return this; }
    graphToViewport(value: { x: number; y: number }) { return value; }
    getViewportZoomedState(value: { x: number; y: number }, ratio: number) { return { ...value, ratio }; }
    viewportToGraph() { return { x: 7, y: 8 }; }
  }
  return { default: FakeSigma };
});

vi.mock("sigma/rendering", () => ({ NodeCircleProgram: class {} }));
vi.mock("@sigma/node-square", () => ({ NodeSquareProgram: class {} }));
vi.mock("@sigma/edge-curve", () => ({ EdgeCurvedArrowProgram: class {} }));

const data: GkbVisualizationResponse = {
  artifacts: [{
    artifact_id: "gkb_a", project_id: "p", title: "A", summary: "", kind: "finding",
    document_type: "finding", producer: null, agent: null, run: null, confidence: 1,
    review_state: "unreviewed", lifecycle_state: "current",
    locator: { kind: "unknown", segments: [] }, created_at: null, committed_at: null,
    valid_time: { from: null, to: null }, geometry_bounds: null,
    incoming_relation_count: 0, outgoing_relation_count: 0,
  }],
  relations: [], access_path: "postgres_projection", complete: true,
  capabilities: { incoming_counts: true, complete_hub_ranking: true, relations: true,
    storage_hierarchy: true, provenance_hierarchy: true, timeline: true, map: true },
  warnings: [], selected_count: 1,
  truncated: { artifacts: false, relations: false, payload: false },
};

const visibility = {
  relationType: "all", minimumDegree: 0, showMissing: true,
  selectedNodeId: null, hoveredNodeId: null, selectedEdgeId: null, hoveredEdgeId: null,
};

describe("GkbSigmaCanvas adapter", () => {
  beforeEach(() => {
    sigmaState.instances.length = 0;
    sigmaState.throwOnConstruct = false;
    vi.stubGlobal("ResizeObserver", class {
      observe() {}
      disconnect() {}
    });
  });

  it("wires node, stage, drag, camera, and cleanup behavior", async () => {
    const model = buildGkbGraphModel(data, "document_type");
    const onNodeClick = vi.fn();
    const onStatus = vi.fn();
    const ref = createRef<GkbSigmaCanvasHandle>();
    const rendered = render(<GkbSigmaCanvas ref={ref} model={model} colorVersion="document_type"
      visibility={visibility} reducedMotion={false} onNodeClick={onNodeClick}
      onNodeDoubleClick={vi.fn()} onNodeHover={vi.fn()} onEdgeClick={vi.fn()}
      onEdgeHover={vi.fn()} onRendererStatusChange={onStatus} />);
    await waitFor(() => expect(onStatus).toHaveBeenCalledWith("ready"));
    const instance = sigmaState.instances[0];
    expect(instance.setSettings).toHaveBeenCalled();
    expect(instance.settings.defaultDrawNodeHover).toEqual(expect.any(Function));
    expect(instance.settings.nodeProgramClasses.square.name).toBe("ThemedSquareNodeProgram");
    const squareProgram = new instance.settings.nodeProgramClasses.square();
    expect(squareProgram.drawHover).toBe(instance.settings.defaultDrawNodeHover);
    const fillColors: string[] = [];
    let fillStyle = "";
    const hoverContext = {
      font: "", shadowOffsetX: 0, shadowOffsetY: 0, shadowBlur: 0, shadowColor: "",
      beginPath: vi.fn(), roundRect: vi.fn(),
      measureText: vi.fn(() => ({ width: 80 })), fillText: vi.fn(),
      fill: vi.fn(() => fillColors.push(fillStyle)),
      get fillStyle() { return fillStyle; },
      set fillStyle(value: string) { fillStyle = value; },
    };
    instance.settings.defaultDrawNodeHover(hoverContext, {
      x: 20, y: 20, size: 8, label: "Missing target",
    }, {
      labelSize: 14, labelFont: "Arial", labelWeight: "normal",
      labelColor: { color: "rgb(248, 250, 252)" },
    });
    expect(fillColors).toEqual(["rgba(9, 12, 16, 0.94)"]);
    expect(hoverContext.fillText).toHaveBeenCalled();
    instance.settings.defaultDrawNodeHover(hoverContext, {
      x: 20, y: 20, size: 8, label: "Missing target",
    }, {
      labelSize: 14, labelFont: "Arial", labelWeight: "normal",
      labelColor: { color: "rgba(15, 23, 42, 1)" },
    });
    expect(fillColors).toEqual([
      "rgba(9, 12, 16, 0.94)",
      "rgba(255, 255, 255, 0.94)",
    ]);
    const reducerSettings = instance.setSettings.mock.calls
      .map((call: any[]) => call[0])
      .find((settings: any) => typeof settings.nodeReducer === "function");
    const reducedNode = reducerSettings.nodeReducer("gkb_a", model.graph.getNodeAttributes("gkb_a"));
    expect(reducedNode).toEqual(expect.objectContaining({ x: expect.any(Number), y: expect.any(Number), type: "circle" }));

    act(() => instance.handlers.get("clickNode")?.({ node: "gkb_a" }));
    expect(onNodeClick).toHaveBeenCalledWith("gkb_a");
    act(() => instance.handlers.get("clickStage")?.({}));
    expect(onNodeClick).toHaveBeenCalledWith("");

    act(() => instance.handlers.get("downNode")?.({
      node: "gkb_a", event: { preventSigmaDefault: vi.fn() },
    }));
    expect(instance.camera.disable).toHaveBeenCalled();
    act(() => window.dispatchEvent(new MouseEvent("pointermove", { clientX: 10, clientY: 20 })));
    expect(model.graph.getNodeAttributes("gkb_a")).toEqual(expect.objectContaining({ x: 7, y: 8 }));
    act(() => window.dispatchEvent(new MouseEvent("pointerup")));
    expect(instance.camera.enable).toHaveBeenCalled();

    act(() => ref.current?.zoomIn());
    expect(instance.camera.animate).toHaveBeenCalled();
    expect(instance.customBBox).not.toBeNull();
    act(() => ref.current?.fit());
    expect(instance.customBBox).toBeNull();
    rendered.unmount();
    expect(instance.kill).toHaveBeenCalledTimes(1);
  });

  it("reports context loss once and tears down WebGL resources", async () => {
    const onStatus = vi.fn();
    render(<GkbSigmaCanvas model={buildGkbGraphModel(data, "document_type")} colorVersion="document_type"
      visibility={visibility} reducedMotion onNodeClick={vi.fn()} onNodeDoubleClick={vi.fn()}
      onNodeHover={vi.fn()} onEdgeClick={vi.fn()} onEdgeHover={vi.fn()}
      onRendererStatusChange={onStatus} />);
    await waitFor(() => expect(onStatus).toHaveBeenCalledWith("ready"));
    const instance = sigmaState.instances[0];
    expect(instance.settings).toEqual(expect.objectContaining({
      zoomDuration: 1,
      doubleClickZoomingDuration: 1,
      inertiaDuration: 1,
    }));
    act(() => instance.canvases.nodes.dispatchEvent(new Event("webglcontextlost", { cancelable: true })));
    expect(onStatus).toHaveBeenCalledWith("error", expect.any(Error));
    expect(instance.kill).toHaveBeenCalledTimes(1);
  });

  it("turns constructor failure into a blocking renderer status", async () => {
    sigmaState.throwOnConstruct = true;
    const onStatus = vi.fn();
    render(<GkbSigmaCanvas model={buildGkbGraphModel(data, "document_type")} colorVersion="document_type"
      visibility={visibility} reducedMotion onNodeClick={vi.fn()} onNodeDoubleClick={vi.fn()}
      onNodeHover={vi.fn()} onEdgeClick={vi.fn()} onEdgeHover={vi.fn()}
      onRendererStatusChange={onStatus} />);
    await waitFor(() => expect(onStatus).toHaveBeenCalledWith("error", expect.objectContaining({
      message: "No WebGL context",
    })));
    expect(sigmaState.instances).toHaveLength(0);
  });
});

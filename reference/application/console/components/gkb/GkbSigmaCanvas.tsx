// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import {
  forwardRef,
  useEffect,
  useImperativeHandle,
  useRef,
} from "react";
import Sigma from "sigma";
import { NodeCircleProgram } from "sigma/rendering";
import { NodeSquareProgram } from "@sigma/node-square";
import { EdgeCurvedArrowProgram } from "@sigma/edge-curve";
import type { GkbVisualizationRelation } from "@/lib/types";
import type { GraphModel } from "./gkb-graph-model";

export type RendererStatus = "initializing" | "ready" | "error";

export type GkbGraphVisibility = {
  relationType: string;
  minimumDegree: number;
  showMissing: boolean;
  selectedNodeId: string | null;
  hoveredNodeId: string | null;
  selectedEdgeId: string | null;
  hoveredEdgeId: string | null;
};

export type GkbSigmaCanvasHandle = {
  zoomIn(): void;
  zoomOut(): void;
  fit(): void;
  resetCamera(): void;
  focusNode(nodeId: string): void;
};

type Props = {
  active?: boolean;
  model: GraphModel;
  colorVersion: string;
  visibility: GkbGraphVisibility;
  reducedMotion: boolean;
  onNodeClick(nodeId: string): void;
  onNodeDoubleClick(nodeId: string): void;
  onNodeHover(nodeId: string | null): void;
  onEdgeClick(edgeId: string | null, relation: GkbVisualizationRelation | null): void;
  onEdgeHover(edgeId: string | null, relation: GkbVisualizationRelation | null): void;
  onRendererStatusChange(status: RendererStatus, error?: Error): void;
};

const CAMERA_DURATION = 260;

type HoverDrawingSettings = {
  labelSize: number;
  labelFont: string;
  labelWeight: string;
  labelColor: { attribute?: string; color?: string };
};

type HoverDrawingData = {
  x: number;
  y: number;
  size: number;
  label?: unknown;
  [key: string]: unknown;
};

function isLightColor(color: string): boolean {
  const hex = color.match(/^#([0-9a-f]{6})(?:[0-9a-f]{2})?$/i);
  const rgb = color.match(
    /^rgba?\(\s*([\d.]+)\s*[, ]\s*([\d.]+)\s*[, ]\s*([\d.]+)(?:\s*[,/]\s*[\d.]+%?)?\s*\)$/i,
  );
  if (!hex && !rgb) return false;
  const value = hex ? Number.parseInt(hex[1], 16) : 0;
  const red = rgb ? Number(rgb[1]) : value >> 16;
  const green = rgb ? Number(rgb[2]) : (value >> 8) & 0xff;
  const blue = rgb ? Number(rgb[3]) : value & 0xff;
  return (red * 299 + green * 587 + blue * 114) / 1000 >= 160;
}

/** Keep Sigma's hover label legible in both UI themes. */
function drawThemedNodeHover(
  context: CanvasRenderingContext2D,
  data: HoverDrawingData,
  settings: HoverDrawingSettings,
) {
  const { labelSize: size, labelFont: font, labelWeight: weight } = settings;
  const labelColor = settings.labelColor.attribute
    ? String(data[settings.labelColor.attribute] ?? settings.labelColor.color ?? "#111827")
    : settings.labelColor.color ?? "#111827";
  context.font = `${weight} ${size}px ${font}`;
  context.fillStyle = isLightColor(labelColor) ? "rgba(9, 12, 16, 0.94)" : "rgba(255, 255, 255, 0.94)";
  context.shadowOffsetX = 0;
  context.shadowOffsetY = 0;
  context.shadowBlur = 8;
  context.shadowColor = "rgba(0, 0, 0, 0.55)";
  const padding = 3;
  const radius = Math.max(data.size, size / 2) + padding;
  const label = typeof data.label === "string" ? data.label : "";
  const boxWidth = label ? Math.round(context.measureText(label).width + 8) : 0;
  const boxHeight = Math.round(size + 2 * padding);
  context.beginPath();
  context.roundRect(
    data.x - radius,
    data.y - Math.max(radius, boxHeight / 2),
    radius * 2 + boxWidth,
    Math.max(radius * 2, boxHeight),
    4,
  );
  context.fill();
  context.shadowBlur = 0;
  context.fillStyle = labelColor;
  if (label) context.fillText(label, data.x + radius + 3, data.y + size / 3);
}

class ThemedSquareNodeProgram extends NodeSquareProgram {
  drawHover = drawThemedNodeHover;
}

function applyGraphVisibility(
  renderer: Sigma,
  model: GraphModel,
  state: GkbGraphVisibility,
) {
  const visibleEdges = new Set<string>();
  model.graph.forEachEdge((edge, attributes, source, target) => {
    const sourceData = model.graph.getNodeAttributes(source);
    const targetData = model.graph.getNodeAttributes(target);
    if (
      !attributes.hidden &&
      (state.relationType === "all" || attributes.relationType === state.relationType) &&
      sourceData.degree >= state.minimumDegree &&
      (targetData.loaded ? targetData.degree >= state.minimumDegree : state.showMissing)
    ) visibleEdges.add(edge);
  });
  const visibleStubs = new Set<string>();
  visibleEdges.forEach((edge) => {
    const target = model.graph.target(edge);
    if (!model.graph.getNodeAttribute(target, "loaded")) visibleStubs.add(target);
  });
  const selectedNeighbors = new Set<string>();
  if (state.selectedNodeId && model.graph.hasNode(state.selectedNodeId)) {
    model.graph.edges(state.selectedNodeId).forEach((edge) => {
      if (!visibleEdges.has(edge)) return;
      const source = model.graph.source(edge);
      const target = model.graph.target(edge);
      selectedNeighbors.add(source === state.selectedNodeId ? target : source);
    });
  }
  renderer.setSettings({
    nodeReducer: (node, attributes) => {
      const hidden = attributes.loaded
        ? attributes.degree < state.minimumDegree
        : !visibleStubs.has(node);
      const dimmed = Boolean(
        state.selectedNodeId && node !== state.selectedNodeId && !selectedNeighbors.has(node),
      );
      const focused = node === state.selectedNodeId || node === state.hoveredNodeId;
      return {
        ...attributes,
        hidden,
        color: dimmed ? "#94a3b855" : attributes.color,
        highlighted: focused,
        forceLabel: focused || model.topHubIds.has(node),
        zIndex: focused ? 4 : attributes.zIndex ?? 1,
      };
    },
    edgeReducer: (edge, attributes) => {
      const source = model.graph.source(edge);
      const target = model.graph.target(edge);
      const hidden = !visibleEdges.has(edge);
      const incident = state.selectedNodeId === source || state.selectedNodeId === target;
      const emphasized = edge === state.selectedEdgeId || edge === state.hoveredEdgeId ||
        state.hoveredNodeId === source || state.hoveredNodeId === target;
      const dimmed = Boolean(state.selectedNodeId && !incident);
      return {
        ...attributes,
        hidden,
        color: dimmed ? "#94a3b833" : attributes.color,
        size: emphasized ? 3 : dimmed ? 0.7 : attributes.size,
        forceLabel: emphasized,
        zIndex: emphasized ? 3 : 0,
      };
    },
  });
  renderer.refresh();
}

export const GkbSigmaCanvas = forwardRef<GkbSigmaCanvasHandle, Props>(
  function GkbSigmaCanvas(
    {
      active = true,
      model,
      colorVersion,
      visibility,
      reducedMotion,
      onNodeClick,
      onNodeDoubleClick,
      onNodeHover,
      onEdgeClick,
      onEdgeHover,
      onRendererStatusChange,
    },
    forwardedRef,
  ) {
    const containerRef = useRef<HTMLDivElement>(null);
    const rendererRef = useRef<Sigma | null>(null);
    const visibilityRef = useRef(visibility);
    const reducedMotionRef = useRef(reducedMotion);
    const activeRef = useRef(active);
    activeRef.current = active;

    visibilityRef.current = visibility;
    reducedMotionRef.current = reducedMotion;

    useEffect(() => {
      const renderer = rendererRef.current;
      if (!renderer) return;
      if (active) { renderer.getCamera().enable(); renderer.resize(); renderer.refresh(); }
      else renderer.getCamera().disable();
    }, [active]);

    function animateCamera(state: { x?: number; y?: number; ratio?: number; angle?: number }) {
      const renderer = rendererRef.current;
      if (!renderer) return;
      if (reducedMotionRef.current) renderer.getCamera().setState(state);
      else void renderer.getCamera().animate(state, { duration: CAMERA_DURATION });
    }

    useImperativeHandle(forwardedRef, () => ({
      zoomIn() {
        const renderer = rendererRef.current;
        if (!renderer) return;
        const ratio = renderer.getCamera().getState().ratio / 1.5;
        animateCamera({ ratio });
      },
      zoomOut() {
        const renderer = rendererRef.current;
        if (!renderer) return;
        const ratio = renderer.getCamera().getState().ratio * 1.5;
        animateCamera({ ratio });
      },
      fit() {
        const renderer = rendererRef.current;
        if (!renderer) return;
        renderer.setCustomBBox(null);
        renderer.refresh();
        animateCamera({ x: 0.5, y: 0.5, ratio: 1, angle: 0 });
      },
      resetCamera() {
        animateCamera({ x: 0.5, y: 0.5, ratio: 1, angle: 0 });
      },
      focusNode(nodeId: string) {
        const renderer = rendererRef.current;
        if (!renderer || !model.graph.hasNode(nodeId)) return;
        const viewport = renderer.graphToViewport(model.graph.getNodeAttributes(nodeId));
        const state = renderer.getViewportZoomedState(viewport, Math.min(renderer.getCamera().ratio, 0.45));
        animateCamera({ ...state, angle: 0 });
      },
    }), [model]);

    useEffect(() => {
      const renderer = rendererRef.current;
      if (!renderer) return;
      applyGraphVisibility(renderer, model, visibility);
    }, [colorVersion, model, visibility]);

    useEffect(() => {
      const renderer = rendererRef.current;
      if (!renderer) return;
      renderer.setSettings({
        zoomDuration: reducedMotion ? 1 : 250,
        doubleClickZoomingDuration: reducedMotion ? 1 : 200,
        inertiaDuration: reducedMotion ? 1 : 200,
      });
    }, [reducedMotion]);

    useEffect(() => {
      const container = containerRef.current;
      if (!container) return;
      let renderer: Sigma | null = null;
      let failed = false;
      let draggingNode: string | null = null;
      let resizeObserver: ResizeObserver | null = null;
      let themeObserver: MutationObserver | null = null;
      let initialFocusFrame: number | null = null;
      const contextCanvases = new Set<HTMLCanvasElement>();

      const fail = (error: Error) => {
        if (failed) return;
        failed = true;
        if (initialFocusFrame !== null) window.cancelAnimationFrame(initialFocusFrame);
        resizeObserver?.disconnect();
        themeObserver?.disconnect();
        window.removeEventListener("pointermove", moveDraggedNode);
        window.removeEventListener("pointerup", stopDragging);
        window.removeEventListener("pointercancel", stopDragging);
        window.removeEventListener("blur", stopDragging);
        contextCanvases.forEach((canvas) => canvas.removeEventListener("webglcontextlost", onContextLost));
        const failedRenderer = renderer;
        draggingNode = null;
        renderer = null;
        failedRenderer?.kill();
        container.replaceChildren();
        rendererRef.current = null;
        onRendererStatusChange("error", error);
      };
      const onContextLost = (event: Event) => {
        event.preventDefault();
        fail(new Error("The WebGL rendering context was lost."));
      };
      const stopDragging = () => {
        if (!draggingNode) return;
        draggingNode = null;
        renderer?.getCamera().enable();
      };
      const moveDraggedNode = (event: PointerEvent) => {
        if (!renderer || !draggingNode) return;
        const bounds = container.getBoundingClientRect();
        const position = renderer.viewportToGraph({
          x: event.clientX - bounds.left,
          y: event.clientY - bounds.top,
        });
        model.graph.mergeNodeAttributes(draggingNode, position);
      };

      onRendererStatusChange("initializing");
      try {
        renderer = new Sigma(model.graph, container, {
          allowInvalidContainer: true,
          enableEdgeEvents: true,
          renderEdgeLabels: true,
          labelDensity: 0.07,
          labelGridCellSize: 160,
          labelRenderedSizeThreshold: 15,
          hideLabelsOnMove: false,
          hideEdgesOnMove: false,
          zIndex: true,
          minCameraRatio: 0.08,
          maxCameraRatio: 8,
          zoomDuration: reducedMotionRef.current ? 1 : 250,
          doubleClickZoomingDuration: reducedMotionRef.current ? 1 : 200,
          inertiaDuration: reducedMotionRef.current ? 1 : 200,
          defaultDrawNodeHover: drawThemedNodeHover,
          nodeProgramClasses: { circle: NodeCircleProgram, square: ThemedSquareNodeProgram },
          edgeProgramClasses: { curve: EdgeCurvedArrowProgram },
        });
        rendererRef.current = renderer;
        if (!activeRef.current) renderer.getCamera().disable();
        applyGraphVisibility(renderer, model, visibilityRef.current);
        const initialNode = visibilityRef.current.selectedNodeId;
        if (initialNode && model.graph.hasNode(initialNode)) {
          initialFocusFrame = window.requestAnimationFrame(() => {
            if (!renderer) return;
            const viewport = renderer.graphToViewport(model.graph.getNodeAttributes(initialNode));
            const state = renderer.getViewportZoomedState(
              viewport,
              Math.min(renderer.getCamera().ratio, 0.45),
            );
            if (reducedMotionRef.current) renderer.getCamera().setState({ ...state, angle: 0 });
            else void renderer.getCamera().animate({ ...state, angle: 0 }, { duration: CAMERA_DURATION });
          });
        }
        const applyTheme = () => {
          const labelColor = getComputedStyle(container).color || "#111827";
          renderer?.setSettings({ labelColor: { color: labelColor }, edgeLabelColor: { color: labelColor } });
          renderer?.scheduleRefresh({ layoutUnchange: true });
        };
        applyTheme();
        themeObserver = new MutationObserver(applyTheme);
        themeObserver.observe(document.documentElement, { attributes: true, attributeFilter: ["class", "style"] });

        renderer.on("clickNode", ({ node }) => onNodeClick(node));
        renderer.on("doubleClickNode", ({ node, event }) => {
          event.preventSigmaDefault();
          onNodeDoubleClick(node);
        });
        renderer.on("enterNode", ({ node }) => onNodeHover(node));
        renderer.on("leaveNode", () => onNodeHover(null));
        renderer.on("clickEdge", ({ edge }) => onEdgeClick(edge, model.relationByEdge.get(edge) ?? null));
        renderer.on("enterEdge", ({ edge }) => onEdgeHover(edge, model.relationByEdge.get(edge) ?? null));
        renderer.on("leaveEdge", () => onEdgeHover(null, null));
        renderer.on("clickStage", () => {
          onNodeClick("");
          onEdgeClick(null, null);
          onEdgeHover(null, null);
        });
        renderer.on("downNode", ({ node, event }) => {
          event.preventSigmaDefault();
          draggingNode = node;
          if (!renderer?.getCustomBBox()) renderer?.setCustomBBox(renderer.getBBox());
          renderer?.getCamera().disable();
        });
        renderer.on("upNode", stopDragging);

        Object.values(renderer.getCanvases()).forEach((canvas) => {
          contextCanvases.add(canvas);
          canvas.addEventListener("webglcontextlost", onContextLost);
        });
        window.addEventListener("pointermove", moveDraggedNode);
        window.addEventListener("pointerup", stopDragging);
        window.addEventListener("pointercancel", stopDragging);
        window.addEventListener("blur", stopDragging);
        resizeObserver = new ResizeObserver(() => {
          if (activeRef.current && container.clientWidth > 0) renderer?.resize();
        });
        resizeObserver.observe(container);
        onRendererStatusChange("ready");
      } catch (caught) {
        fail(caught instanceof Error ? caught : new Error("WebGL initialization failed."));
      }

      return () => {
        resizeObserver?.disconnect();
        themeObserver?.disconnect();
        if (initialFocusFrame !== null) window.cancelAnimationFrame(initialFocusFrame);
        window.removeEventListener("pointermove", moveDraggedNode);
        window.removeEventListener("pointerup", stopDragging);
        window.removeEventListener("pointercancel", stopDragging);
        window.removeEventListener("blur", stopDragging);
        contextCanvases.forEach((canvas) => canvas.removeEventListener("webglcontextlost", onContextLost));
        stopDragging();
        if (!failed) renderer?.kill();
        if (rendererRef.current === renderer) rendererRef.current = null;
      };
    }, [model, onEdgeClick, onEdgeHover, onNodeClick, onNodeDoubleClick, onNodeHover, onRendererStatusChange]);

    return (
      <div
        ref={containerRef}
        data-testid="gkb-graph-canvas"
        data-renderer-status={rendererRef.current ? "ready" : "initializing"}
        className="h-[34rem] min-h-[22rem] w-full touch-none"
        aria-hidden="true"
      />
    );
  },
);

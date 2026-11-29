// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useState } from "react";
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { GkbVisualizationArtifact, GkbVisualizationResponse } from "@/lib/types";
import { GkbGraphView } from "./GkbGraphView";
import {
  buildGkbGraphModel,
  graphNodePaletteFromTheme,
  GRAPH_CATEGORY_LIMIT,
} from "./gkb-graph-model";
import { buildHierarchy, GkbHierarchyView } from "./GkbHierarchyView";
import { GkbMapView, globeBounds, tightLongitudeDomain } from "./GkbMapView";
import { GkbTimelineView } from "./GkbTimelineView";

const globeControl = vi.hoisted(() => ({
  fail: false,
  focusBounds: vi.fn(), worldOverview: vi.fn(), zoomIn: vi.fn(), zoomOut: vi.fn(),
  footprints: null as any,
}));

vi.mock("../catalog/CatalogGlobeCanvas", async () => {
  const React = await import("react");
  return {
    CatalogGlobeCanvas: React.forwardRef(function FakeGlobe(props: any, ref) {
      globeControl.footprints = props.footprints;
      React.useImperativeHandle(props.controlsRef ?? ref, () => globeControl);
      React.useEffect(() => {
        props.onRendererStatusChange(globeControl.fail ? "error" : "ready");
      }, [props.onRendererStatusChange]);
      return globeControl.fail ? <p role="alert">{props.fallbackDetails}</p> : (
        <div role="application" aria-label={props.ariaLabel}>
          <button onClick={() => props.onSelect("gkb_b")}>Mock artifact footprint</button>
        </div>
      );
    }),
  };
});

const rendererControl = vi.hoisted(() => ({ fail: false }));

vi.mock("./GkbSigmaCanvas", async () => {
  const React = await import("react");
  return {
    GkbSigmaCanvas: React.forwardRef(function FakeCanvas(props: any, ref) {
      const { model, onEdgeClick, onEdgeHover, onRendererStatusChange } = props;
      const firstEdge = model.graph.edges()[0];
      const firstRelation = model.relationByEdge.get(firstEdge);
      React.useImperativeHandle(ref, () => ({
        zoomIn: vi.fn(), zoomOut: vi.fn(), fit: vi.fn(), resetCamera: vi.fn(), focusNode: vi.fn(),
      }));
      React.useEffect(() => {
        if (rendererControl.fail) onRendererStatusChange("error", new Error("mock WebGL failure"));
        else onRendererStatusChange("ready");
      }, [onRendererStatusChange]);
      return (
        <div data-testid="gkb-graph-canvas" data-renderer-status="ready">
          <button
            type="button"
            onMouseEnter={() => onEdgeHover(firstEdge, firstRelation)}
            onMouseLeave={() => onEdgeHover(null, null)}
            onClick={() => onEdgeClick(firstEdge, firstRelation)}
          >Mock relation edge</button>
        </div>
      );
    }),
  };
});

const artifact = (
  artifactId: string,
  patch: Partial<GkbVisualizationArtifact> = {},
): GkbVisualizationArtifact => ({
  artifact_id: artifactId,
  project_id: "coast",
  title: artifactId === "gkb_a" ? "Shoreline change" : "Storm evidence",
  summary: "A bounded summary.",
  kind: "observation",
  document_type: "finding",
  producer: "coast-producer",
  agent: "agent-one",
  run: "run-7",
  confidence: 0.9,
  review_state: "reviewed",
  lifecycle_state: "current",
  locator: {
    kind: "loose_file",
    segments: ["projects", "coast", `${artifactId}.md`],
  },
  created_at: "2026-07-30T12:00:00Z",
  committed_at: "2026-07-30T12:01:00Z",
  valid_time: { from: "2026-07-01T00:00:00Z", to: "2026-07-31T00:00:00Z" },
  geometry_bounds: {
    boxes: [[-20, 30, -10, 40]],
    crosses_antimeridian: false,
  },
  incoming_relation_count: artifactId === "gkb_a" ? 4 : 1,
  outgoing_relation_count: artifactId === "gkb_a" ? 2 : 1,
  ...patch,
});

const response: GkbVisualizationResponse = {
  artifacts: [
    artifact("gkb_a"),
    artifact("gkb_b", {
      agent: null,
      run: null,
      locator: { kind: "pack_range", segments: ["packs", "2026", "coast.pack"], offset: 64, length: 120 },
      geometry_bounds: {
        boxes: [[170, -10, 180, 10], [-180, -10, -175, 10]],
        crosses_antimeridian: true,
      },
    }),
  ],
  relations: [
    {
      source_artifact_id: "gkb_a",
      target_artifact_id: "gkb_b",
      relation_type: "supports",
      confidence: 0.9,
      target_loaded: true,
      target_title: "Storm evidence",
    },
    {
      source_artifact_id: "gkb_a",
      target_artifact_id: "gkb_missing",
      relation_type: "references",
      confidence: 0.8,
      target_loaded: false,
      target_title: null,
    },
  ],
  access_path: "postgres_projection",
  complete: true,
  capabilities: {
    incoming_counts: true,
    complete_hub_ranking: true,
    relations: true,
    storage_hierarchy: true,
    provenance_hierarchy: true,
    timeline: true,
    map: true,
  },
  warnings: [],
  selected_count: 2,
  truncated: { artifacts: false, relations: false, payload: false },
};

function ControlledGraph({ data = response }: { data?: GkbVisualizationResponse }) {
  const [selected, setSelected] = useState<string | null>(null);
  return <GkbGraphView data={data} selectedNodeId={selected} onSelectedNodeChange={setSelected} />;
}

describe("GKB relationship views", () => {
  beforeEach(() => {
    globeControl.fail = false;
    globeControl.focusBounds.mockClear();
    globeControl.worldOverview.mockClear();
    globeControl.zoomIn.mockClear();
    globeControl.zoomOut.mockClear();
    rendererControl.fail = false;
  });
  it("builds a deterministic fixed-pass multigraph for reordered input", () => {
    const first = buildGkbGraphModel(response, "document_type");
    const second = buildGkbGraphModel({
      ...response,
      artifacts: [...response.artifacts].reverse(),
      relations: [...response.relations].reverse(),
    }, "document_type");
    expect(first.graph.nodes()).toEqual(second.graph.nodes());
    expect(first.graph.edges()).toEqual(second.graph.edges());
    first.graph.forEachNode((node, attrs) => {
      const other = second.graph.getNodeAttributes(node);
      expect(attrs.x).toBeCloseTo(other.x, 10);
      expect(attrs.y).toBeCloseTo(other.y, 10);
    });
    expect(first.graph.getNodeAttribute("gkb_missing", "type")).toBe("square");
  });

  it("retains parallel, directed, and self relations with deterministic curvature", () => {
    const relations = [
      response.relations[0],
      { ...response.relations[0], relation_type: "corroborates", confidence: 0.7 },
      { ...response.relations[0], source_artifact_id: "gkb_b", target_artifact_id: "gkb_a" },
      { ...response.relations[0], target_artifact_id: "gkb_a" },
    ];
    const model = buildGkbGraphModel({ ...response, relations }, "document_type");
    expect(model.graph.size).toBe(4);
    expect(model.relationByEdge.size).toBe(4);
    expect(new Set(model.graph.edges().map((edge) => model.graph.getEdgeAttribute(edge, "curvature"))).size).toBeGreaterThan(1);
    const selfEdge = model.graph.edges("gkb_a", "gkb_a")[0];
    expect(selfEdge).toBeDefined();
    expect(model.graph.getEdgeAttribute(selfEdge, "hidden")).toBe(true);
    const forwardCurves = model.graph.edges().filter((edge) =>
      model.graph.source(edge) === "gkb_a" && model.graph.target(edge) === "gkb_b")
      .map((edge) => model.graph.getEdgeAttribute(edge, "curvature"));
    const reverseCurve = model.graph.edges().find((edge) =>
      model.graph.source(edge) === "gkb_b" && model.graph.target(edge) === "gkb_a");
    expect(reverseCurve).toBeDefined();
    expect(forwardCurves).toContain(model.graph.getEdgeAttribute(reverseCurve!, "curvature"));
    expect(forwardCurves.every((value) => (value ?? 0) > 0)).toBe(true);
  });

  it("groups high-cardinality and missing provenance into a bounded stable legend", () => {
    const artifacts = Array.from({ length: 20 }, (_, index) => artifact(`gkb_${index}`, {
      producer: index === 0 ? null : `producer-${index}`,
    }));
    const first = buildGkbGraphModel({ ...response, artifacts, relations: [] }, "producer");
    const second = buildGkbGraphModel({ ...response, artifacts: [...artifacts].reverse(), relations: [] }, "producer");
    expect(first.nodeLegend).toEqual(second.nodeLegend);
    expect(first.nodeLegend.length).toBeLessThanOrEqual(GRAPH_CATEGORY_LIMIT);
    expect(first.nodeLegend.map((entry) => entry.label)).toContain("Not recorded");
    expect(first.nodeLegend.map((entry) => entry.label)).toContain("Other");
  });

  it("derives stable translucent node colors from light and dark UI theme tokens", () => {
    const dark = graphNodePaletteFromTheme("83 100% 36%", "0 0% 63%", "83 100% 45%", true);
    const light = graphNodePaletteFromTheme("222 47% 11%", "215 16% 47%", "222 47% 11%", false);

    expect(dark).toEqual(
      graphNodePaletteFromTheme("83 100% 36%", "0 0% 63%", "83 100% 45%", true),
    );
    expect(dark.categories).toHaveLength(GRAPH_CATEGORY_LIMIT);
    expect(dark.categories.every((color) => /^#[0-9a-f]{8}$/.test(color))).toBe(true);
    expect(dark.categories.every((color) => color.endsWith("cc"))).toBe(true);
    expect(dark.categories).not.toEqual(light.categories);
    expect(dark.missing.endsWith("9e")).toBe(true);
  });

  it("provides loaded-set graph ranking and accessible persisted-link controls", async () => {
    const { container } = render(<ControlledGraph />);
    expect(screen.getByText(/Ranking is among loaded primary artifacts/)).toBeInTheDocument();
    expect(container.querySelector('[data-testid="gkb-graph-canvas"] svg')).toBeNull();
    expect(await screen.findByTestId("gkb-graph-canvas")).toBeInTheDocument();
    expect(screen.getByText(/squares are explicit targets/)).toBeInTheDocument();
    const ranking = screen.getByText("Loaded artifact ranking").parentElement!;
    expect(within(ranking).getByText(/1. Shoreline change/)).toBeInTheDocument();
    const rankedItem = within(ranking).getByRole("button", {
      name: /1. Shoreline change/,
    });
    rankedItem.focus();
    expect(rankedItem).toHaveFocus();
    expect(rankedItem.className).toContain("focus-visible:ring-2");
    fireEvent.click(rankedItem);
    expect(screen.getByText("Selected")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /Open artifact/ })).toHaveAttribute("href", "/gkb/gkb_a");
    const relations = screen.getByText("Visible persisted relations").parentElement!;
    const missingRelation = within(relations).getByRole("button", {
      name: /references.*gkb_missing/,
    });
    expect(missingRelation).toBeInTheDocument();
    fireEvent.click(missingRelation);
    expect(screen.getByText("Selected missing target")).toBeInTheDocument();
  });

  it("shows transient hover relation details over the graph without changing the inspector column", async () => {
    render(<ControlledGraph />);
    const edge = await screen.findByRole("button", { name: "Mock relation edge" });

    fireEvent.mouseEnter(edge);
    const popup = screen.getByTestId("gkb-edge-hover-popup");
    expect(popup).toHaveTextContent("Hovered relation");
    expect(popup).toHaveTextContent("supports");
    expect(popup.parentElement).toContainElement(screen.getByTestId("gkb-graph-canvas"));
    expect(screen.queryByTestId("gkb-edge-inspector")).not.toBeInTheDocument();

    fireEvent.mouseLeave(edge);
    expect(screen.queryByTestId("gkb-edge-hover-popup")).not.toBeInTheDocument();

    fireEvent.click(edge);
    expect(screen.getByTestId("gkb-edge-inspector")).toHaveTextContent("Selected relation");
  });

  it("clears selected and hovered relation details when controls hide the edge", async () => {
    render(<ControlledGraph />);
    const edge = await screen.findByRole("button", { name: "Mock relation edge" });

    fireEvent.mouseEnter(edge);
    fireEvent.click(edge);
    expect(screen.getByTestId("gkb-edge-hover-popup")).toBeInTheDocument();
    expect(screen.getByTestId("gkb-edge-inspector")).toBeInTheDocument();

    fireEvent.change(screen.getByLabelText("Relation type"), {
      target: { value: "references" },
    });
    await waitFor(() => {
      expect(screen.queryByTestId("gkb-edge-hover-popup")).not.toBeInTheDocument();
      expect(screen.queryByTestId("gkb-edge-inspector")).not.toBeInTheDocument();
    });
  });

  it("ignores a stale degree threshold for partial data and keeps nodes selectable", () => {
    const { rerender } = render(<ControlledGraph data={response} />);
    fireEvent.change(screen.getByLabelText("Minimum total degree"), {
      target: { value: "99" },
    });
    expect(screen.getByText(/No loaded artifacts meet/)).toBeInTheDocument();

    const partial = {
      ...response,
      complete: false,
      capabilities: {
        ...response.capabilities,
        incoming_counts: false,
        complete_hub_ranking: false,
      },
      artifacts: response.artifacts.map((item) => ({
        ...item,
        incoming_relation_count: null,
      })),
    };
    rerender(<ControlledGraph data={partial} />);
    expect(screen.getByLabelText("Minimum total degree")).toHaveValue(0);
    const unranked = screen.getByText(/Unranked because/).parentElement!;
    const node = within(unranked).getByRole("button", { name: /Shoreline change/ });
    fireEvent.click(node);
    expect(node).toHaveAttribute("aria-pressed", "true");
    expect(node).toHaveAccessibleName(/Incoming unavailable.*2 out/);
    expect(screen.getByRole("button", { name: "Focus top loaded hub" })).toBeDisabled();
    expect(screen.getByText(/Complete incoming counts/)).toBeInTheDocument();
  });

  it("normalizes graph controls and selection when a new response removes their values", () => {
    const { rerender } = render(<ControlledGraph data={response} />);
    fireEvent.change(screen.getByLabelText("Relation type"), {
      target: { value: "references" },
    });
    fireEvent.click(
      screen.getByRole("button", { name: /references.*gkb_missing/ }),
    );
    expect(screen.getByText("Selected missing target")).toBeInTheDocument();

    rerender(
      <ControlledGraph
        data={{
          ...response,
          relations: [response.relations[0]],
        }}
      />,
    );
    expect(screen.getByLabelText("Relation type")).toHaveValue("all");
    expect(screen.queryByText("Selected missing target")).not.toBeInTheDocument();
  });

  it("exposes keyboard-equivalent camera, search, color, and selection controls", () => {
    render(<ControlledGraph />);
    expect(screen.getByLabelText("Color by")).toHaveValue("document_type");
    expect(screen.getByLabelText("Search loaded artifacts")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Zoom in" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Zoom out" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Fit graph" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Reset camera" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Reset layout" })).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("Search loaded artifacts"), { target: { value: "gkb_b" } });
    fireEvent.click(screen.getByRole("button", { name: "Select" }));
    expect(screen.getByTestId("gkb-graph-inspector")).toHaveTextContent("Storm evidence");
  });

  it("blocks the whole graph surface after WebGL failure and offers retry", async () => {
    rendererControl.fail = true;
    render(<ControlledGraph />);
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent(/hardware acceleration/i);
    expect(alert).toHaveTextContent(/graphics driver/i);
    expect(screen.getByRole("button", { name: "Retry initialization" })).toBeInTheDocument();
    expect(screen.queryByLabelText("Relation type")).not.toBeInTheDocument();
    expect(screen.queryByText("Loaded artifact ranking")).not.toBeInTheDocument();
    expect(screen.queryByText("Visible persisted relations")).not.toBeInTheDocument();
    expect(screen.queryByTestId("gkb-graph-canvas")).not.toBeInTheDocument();
  });

  it("builds separate stable storage and provenance trees with explicit missing groups", () => {
    const storage = buildHierarchy(response.artifacts, "storage");
    const provenance = buildHierarchy(response.artifacts, "provenance");
    expect(storage.id).toBe("storage-root");
    expect(JSON.stringify(storage)).toContain("Range 64–184 — Storm evidence");
    expect(JSON.stringify(storage)).not.toContain('"label":"gkb_a.md","type":"group"');
    expect(JSON.stringify(storage)).not.toContain('"label":"Loose file"');
    expect(JSON.stringify(provenance)).toContain("Agent: agent not recorded");
    expect(JSON.stringify(provenance)).toContain("Run: run not recorded");
    expect(buildHierarchy([...response.artifacts].reverse(), "provenance")).toEqual(provenance);
  });

  it("supports hierarchy mode, bounded search, and keyboard expansion", () => {
    render(<GkbHierarchyView data={response} />);
    const tree = screen.getByRole("tree", { name: /Storage hierarchy/ });
    const root = within(tree).getByRole("treeitem", { name: /Repository-relative storage/ });
    fireEvent.keyDown(root, { key: "ArrowRight" });
    fireEvent.click(screen.getByRole("button", { name: "Expand all" }));
    expect(screen.getByRole("link", { name: /gkb_a.md — Shoreline change/ })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Collapse all" }));
    expect(screen.queryByRole("link", { name: /Shoreline change/ })).not.toBeInTheDocument();
    fireEvent.change(screen.getByPlaceholderText(/Folder, producer/), {
      target: { value: "Storm evidence" },
    });
    expect(screen.getByRole("link", { name: /Storm evidence/ })).toHaveAttribute("href", "/gkb/gkb_b");
    fireEvent.change(screen.getByLabelText("Hierarchy"), { target: { value: "provenance" } });
    expect(screen.getByText("Agent: agent not recorded")).toBeInTheDocument();
  });

  it("uses sibling-relative tree positions and standard child/parent navigation", async () => {
    const animationFrame = vi
      .spyOn(window, "requestAnimationFrame")
      .mockImplementation((callback) => {
        act(() => callback(0));
        return 1;
      });
    render(<GkbHierarchyView data={response} />);
    fireEvent.click(screen.getByRole("button", { name: "Expand all" }));
    const tree = screen.getByRole("tree");
    const root = within(tree).getByRole("treeitem", { name: /Repository-relative storage/ });
    expect(root).toHaveAttribute("aria-posinset", "1");
    expect(root).toHaveAttribute("aria-setsize", "1");
    const firstChild = within(tree).getByRole("treeitem", { name: /^packs/ });
    expect(firstChild).toHaveAttribute("aria-posinset", "1");
    expect(firstChild).toHaveAttribute("aria-setsize", "2");
    act(() => root.focus());
    fireEvent.keyDown(root, { key: "ArrowRight" });
    await waitFor(() => expect(firstChild).toHaveFocus());
    fireEvent.keyDown(firstChild, { key: "ArrowLeft" });
    expect(firstChild).toHaveAttribute("aria-expanded", "false");
    fireEvent.keyDown(firstChild, { key: "ArrowLeft" });
    await waitFor(() => expect(root).toHaveFocus());
    animationFrame.mockRestore();
  });

  it("uses one roving tree focus target and activates a leaf's real link by keyboard", () => {
    const anchorClick = vi
      .spyOn(HTMLAnchorElement.prototype, "click")
      .mockImplementation(() => {});
    render(<GkbHierarchyView data={response} />);
    fireEvent.click(screen.getByRole("button", { name: "Expand all" }));
    const tree = screen.getByRole("tree");
    const treeItems = within(tree).getAllByRole("treeitem");
    expect(treeItems.filter((item) => item.tabIndex === 0)).toHaveLength(1);
    const link = within(tree).getByRole("link", {
      name: /gkb_a.md — Shoreline change/,
    });
    expect(link).toHaveAttribute("tabindex", "-1");
    const leaf = link.closest('[role="treeitem"]')!;
    fireEvent.keyDown(leaf, { key: "Enter" });
    expect(anchorClick).toHaveBeenCalledTimes(1);
    anchorClick.mockRestore();
  });

  it("keeps hierarchy IDs deterministic and distinct for separator-like path segments", () => {
    const first = artifact("gkb_sep_1", {
      locator: { kind: "loose_file", segments: ["a/b", "leaf.md"] },
    });
    const second = artifact("gkb_sep_2", {
      locator: { kind: "loose_file", segments: ["a", "b", "leaf.md"] },
    });
    const collect = (node: ReturnType<typeof buildHierarchy>): string[] => [
      node.id,
      ...node.children.flatMap((child) => collect(child)),
    ];
    const ids = collect(buildHierarchy([first, second], "storage"));
    expect(new Set(ids).size).toBe(ids.length);
    expect(ids.some((id) => id.includes("a%2Fb"))).toBe(true);
  });

  it("shows clickable UTC generation events and canonical alternate timestamps in details", () => {
    render(<GkbTimelineView data={response} />);
    expect(screen.getByRole("group", {name:"Selectable report events"})).toBeInTheDocument();
    expect(screen.getByText("Chronological artifact list")).toBeInTheDocument();
    const list=screen.getByRole("list", {name:"Selectable chronological artifacts"});
    const item=within(list).getByRole("button", {name:/Shoreline change/});
    item.focus();expect(item).toHaveFocus();fireEvent.click(item);
    expect(item).toHaveAttribute("aria-pressed","true");
    expect(screen.getByRole("complementary",{name:"Selected report"})).toHaveTextContent("Committed:");
    expect(within(list).getAllByRole("link",{name:"Open artifact"})[0]).toHaveAttribute("href","/gkb/gkb_a");
  });

  it("clears timeline selection when the selected artifact leaves the response", async () => {
    const { rerender } = render(<GkbTimelineView data={response} />);
    fireEvent.click(
      within(
        screen.getByRole("list", { name: "Selectable chronological artifacts" }),
      ).getByRole("button", { name: /Shoreline change/ }),
    );
    rerender(<GkbTimelineView data={{ ...response, artifacts: [response.artifacts[1]] }} />);
    await waitFor(() =>
      expect(
        within(
          screen.getByRole("list", { name: "Selectable chronological artifacts" }),
        ).getByRole("button", { name: /Storm evidence/ }),
      ).toHaveAttribute("aria-pressed", "false"),
    );
    rerender(<GkbTimelineView data={response} />);
    await waitFor(() =>
      expect(
        within(
          screen.getByRole("list", { name: "Selectable chronological artifacts" }),
        ).getByRole("button", { name: /Shoreline change/ }),
      ).toHaveAttribute("aria-pressed", "false"),
    );
  });

  it("renders an interactive globe and an equivalent antimeridian-aware list", async () => {
    render(<GkbMapView data={response} />);
    expect(await screen.findByRole("application", { name: "Interactive GKB artifact globe" })).toBeVisible();
    expect(globeControl.footprints.features).toHaveLength(3);
    expect(globeControl.footprints.features[1].geometry.coordinates[0]).toEqual(
      [[170, -10], [180, -10], [180, 10], [170, 10], [170, -10]],
    );
    expect(screen.getByText("2 with usable geometry")).toBeInTheDocument();
    expect(screen.getByText("0 without usable geometry")).toBeInTheDocument();
    expect(screen.getByText("Crosses antimeridian")).toBeInTheDocument();
    const list = screen.getByRole("list", { name: "Selectable mapped artifacts" });
    const item = within(list).getByRole("button", { name: /Storm evidence/ });
    item.focus();
    expect(item).toHaveFocus();
    expect(item.className).toContain("focus-visible:ring-2");
    fireEvent.click(item);
    expect(item).toHaveAttribute("aria-pressed", "true");
    expect(within(list).getAllByRole("link", { name: "Open artifact" })[1]).toHaveAttribute("href", "/gkb/gkb_b");
  });

  it("fits date-line extents to the shortest longitude arc", async () => {
    const boxes: Array<[number, number, number, number]> = [
      [170, -10, 180, 10], [-180, -10, -175, 10],
    ];
    expect(tightLongitudeDomain(boxes)).toEqual({ start: 170, span: 15 });
    expect(globeBounds(boxes)).toEqual([170, -10, 185, 10]);
    expect(globeBounds([])).toBeNull();
    expect(globeBounds([[-180, -90, 180, 90]])).toEqual([-180, -90, 180, 90]);
    render(<GkbMapView data={{ ...response, artifacts: [response.artifacts[1]] }} />);
    await waitFor(() => expect(screen.getByRole("button", { name: "Fit loaded extents" })).toBeEnabled());
    fireEvent.click(screen.getByRole("button", { name: "Fit loaded extents" }));
    expect(globeControl.focusBounds).toHaveBeenLastCalledWith([170, -10, 185, 10]);
  });

  it("wires world overview, zoom, category colors, and footprint selection", async () => {
    render(<GkbMapView data={response} />);
    await waitFor(() => expect(screen.getByRole("button", { name: "World overview" })).toBeEnabled());
    fireEvent.click(screen.getByRole("button", { name: "World overview" }));
    fireEvent.click(screen.getByRole("button", { name: "Zoom in" }));
    fireEvent.click(screen.getByRole("button", { name: "Zoom out" }));
    expect(globeControl.worldOverview).toHaveBeenCalledOnce();
    expect(globeControl.zoomIn).toHaveBeenCalledOnce();
    expect(globeControl.zoomOut).toHaveBeenCalledOnce();
    fireEvent.click(screen.getByRole("button", { name: "Mock artifact footprint" }));
    expect(screen.getByRole("button", { name: /Storm evidence/ })).toHaveAttribute("aria-pressed", "true");
    const projectColor = globeControl.footprints.features[0].properties.color;
    fireEvent.change(screen.getByRole("combobox", { name: "Color by" }), { target: { value: "kind" } });
    expect(globeControl.footprints.features[0].properties.color).not.toBe(projectColor);
  });

  it("shows the world with no usable geometry and disables fitting", async () => {
    render(<GkbMapView data={{ ...response, artifacts: [artifact("gkb_a", { geometry_bounds: null })] }} />);
    expect(await screen.findByRole("application")).toBeVisible();
    expect(screen.getByRole("button", { name: "Fit loaded extents" })).toBeDisabled();
    expect(screen.getByText("None of the loaded artifacts has usable canonical WGS84 geometry.")).toBeVisible();
  });

  it("keeps numeric bounds and artifact selection available when WebGL fails", async () => {
    globeControl.fail = true;
    render(<GkbMapView data={response} />);
    expect(await screen.findByRole("alert")).toHaveTextContent("Artifact details and numeric bounds remain available");
    expect(screen.getByRole("button", { name: "Zoom in" })).toBeDisabled();
    const item = screen.getByRole("button", { name: /Shoreline change/ });
    fireEvent.click(item);
    expect(item).toHaveAttribute("aria-pressed", "true");
    expect(screen.getAllByRole("link", { name: "Open artifact" })).toHaveLength(2);
  });

  it("clears map selection when the selected artifact leaves the response", async () => {
    const { rerender } = render(<GkbMapView data={response} />);
    fireEvent.click(
      within(screen.getByRole("list", { name: "Selectable mapped artifacts" }))
        .getByRole("button", { name: /Shoreline change/ }),
    );
    rerender(<GkbMapView data={{ ...response, artifacts: [response.artifacts[1]] }} />);
    await waitFor(() =>
      expect(
        within(screen.getByRole("list", { name: "Selectable mapped artifacts" }))
          .getByRole("button", { name: /Storm evidence/ }),
      ).toHaveAttribute("aria-pressed", "false"),
    );
    rerender(<GkbMapView data={response} />);
    await waitFor(() =>
      expect(
        within(screen.getByRole("list", { name: "Selectable mapped artifacts" }))
          .getByRole("button", { name: /Shoreline change/ }),
      ).toHaveAttribute("aria-pressed", "false"),
    );
  });
});

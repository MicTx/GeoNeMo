// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { api } from "@/lib/api";
import { findingExport, ShipFindingView, type Candidate } from "./ShipFindingView";

vi.mock("@/lib/api", () => ({ api: vi.fn() }));
const osd = vi.hoisted(() => {
  const handlers = new Map<string, () => void>();
  const viewport = {getZoom: () => Infinity, viewportToImageZoom: (v: number) => v, imageToViewportCoordinates: vi.fn((x, y) => ({x,y})), panTo: vi.fn(), zoomTo: vi.fn(), imageToViewportZoom: (v: number) => v, zoomBy: vi.fn(), goHome: vi.fn()};
  const viewer = {viewport, addHandler: vi.fn((name, handler) => handlers.set(name, handler)), destroy: vi.fn()};
  return {handlers, viewport, viewer, create: vi.fn((_options: unknown) => viewer)};
});
vi.mock("openseadragon", () => ({default: osd.create}));
const candidates: Candidate[] = Array.from({length: 478}, (_, i) => ({id: `candidate-${i}`, classification: "vessel_candidate", confidence: .8, score_type: "detector_score", calibrated: false, geometry: {type: "Point", coordinates: [4, 51]}}));
const metadata = {project_id: "ships", extensions: {"geonemo.ship-detection/v4": {total: 478, detections: candidates}}};
beforeEach(() => { osd.handlers.clear(); vi.clearAllMocks(); vi.mocked(api).mockResolvedValue({artifact_id: "gkb_saved", content_hash: "a".repeat(64), status: "failed", error: {message: "Imagery unavailable"}}); });
describe("Saved Ship finding", () => {
  it("retains every export and searchable row during visualization failure", async () => {
    render(<ShipFindingView artifactId="gkb_saved" contentHash={"a".repeat(64)} metadata={metadata} />);
    await screen.findByRole("alert");
    expect(screen.getByRole("status").textContent).toContain("incomplete");
    expect(screen.queryByText("candidate-477")).toBeNull();
    expect(screen.getAllByRole("row").length).toBeLessThan(26);
    fireEvent.change(screen.getByLabelText("Search ship findings"), {target: {value: "candidate-477"}});
    expect(screen.getByText("1 of 478 candidates")).toBeDefined();
    expect(screen.getByText("candidate-477")).toBeDefined();
    expect(findingExport(candidates, "csv").trim().split("\n")).toHaveLength(479);
    expect(JSON.parse(findingExport(candidates, "geojson")).features).toHaveLength(478);
    expect(screen.getByText("Scores are uncalibrated detector scores. Geometry describes the source footprint.")).toBeDefined();
  });
  const ready = () => ({artifact_id: "gkb_saved", content_hash: "a".repeat(64), renderer_revision: "c".repeat(64), status: "ready", visualization_complete: true, tile_source: {
    artifact_id: "gkb_saved", content_hash: "a".repeat(64), renderer_revision: "c".repeat(64), width: 10980, height: 10980, tile_size: 256, max_level: 6, revision: "b".repeat(64),
    tile_endpoint: `/v1/gkb/artifacts/gkb_saved/ship-visualization/tiles/${"b".repeat(64)}`,
    candidate_pixels: Object.fromEntries(candidates.map(item => [item.id, [9876, 5432]])),
  }});
  it("loads bounded tiles, keeps zoom finite and navigates the last canonical row", async () => {
    const job = ready();
    vi.mocked(api).mockImplementation(async path => path.endsWith("/tile-source") ? job.tile_source : job);
    render(<ShipFindingView artifactId="gkb_saved" contentHash={"a".repeat(64)} metadata={metadata} />);
    await waitFor(() => expect(osd.create).toHaveBeenCalled());
    expect(document.querySelector("iframe")).toBeNull();
    expect(screen.getByRole("status").textContent).toContain("incomplete");
    const options = osd.create.mock.calls[0][0] as unknown as {tileSources: {getTileUrl: (z: number, x: number, y: number) => string}, imageLoaderLimit: number};
    expect(options.imageLoaderLimit).toBe(4);
    expect(options.tileSources.getTileUrl(6, 2, 1)).toMatch(/tiles\/[b]{64}\/6\/2\/1$/);
    act(() => { osd.handlers.get("open")?.(); osd.handlers.get("tile-loaded")?.(); });
    expect(screen.getByRole("status").textContent).toBe("Visualization complete");
    expect(document.body.textContent).not.toContain("Infinity");
    fireEvent.change(screen.getByLabelText("Search ship findings"), {target: {value: "candidate-477"}});
    fireEvent.click(screen.getByRole("button", {name: "candidate-477"}));
    expect(osd.viewport.panTo).toHaveBeenCalledWith({x: 9876, y: 5432});
    expect(osd.viewport.zoomTo).toHaveBeenCalledWith(4);
    fireEvent.click(screen.getByRole("button", {name: "1:1"}));
    expect(osd.viewport.zoomTo).toHaveBeenLastCalledWith(1);
  });
  it("shows tile failures and permits retry without losing the table", async () => {
    const job = ready();
    vi.mocked(api).mockImplementation(async path => path.endsWith("/tile-source") ? job.tile_source : job);
    render(<ShipFindingView artifactId="gkb_saved" contentHash={"a".repeat(64)} metadata={metadata} />);
    await waitFor(() => expect(osd.create).toHaveBeenCalled());
    act(() => osd.handlers.get("tile-load-failed")?.());
    expect(screen.getByRole("alert").textContent).toContain("could not load");
    expect(screen.getByRole("status").textContent).toContain("incomplete");
    expect(screen.getByText("candidate-0")).toBeDefined();
    fireEvent.click(screen.getByRole("button", {name: "Retry image"}));
    await waitFor(() => expect(osd.create).toHaveBeenCalledTimes(2));
    act(() => osd.handlers.get("tile-loaded")?.());
    expect(screen.queryByRole("alert")).toBeNull();
    expect(screen.getByRole("status").textContent).toBe("Visualization complete");
  });
  it("rejects mismatched image identity or incomplete candidate mappings", async () => {
    const job = ready(); delete job.tile_source.candidate_pixels["candidate-477"];
    vi.mocked(api).mockImplementation(async path => path.endsWith("/tile-source") ? job.tile_source : job);
    render(<ShipFindingView artifactId="gkb_saved" contentHash={"a".repeat(64)} metadata={metadata} />);
    expect((await screen.findByRole("alert")).textContent).toContain("do not match");
    expect(osd.create).not.toHaveBeenCalled();
    fireEvent.change(screen.getByLabelText("Search ship findings"), {target: {value: "candidate-477"}});
    expect(screen.getByText("candidate-477")).toBeDefined();
  });
});

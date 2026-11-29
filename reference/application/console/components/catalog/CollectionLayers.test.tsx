// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { fireEvent, render, screen } from "@testing-library/react";
import { beforeEach, expect, it, vi } from "vitest";
import { CollectionLayers } from "./CollectionLayers";

const request = vi.hoisted(() => vi.fn());
vi.mock("@/lib/api", () => ({ api: request }));
beforeEach(() => { request.mockReset(); });

it("browses unfamiliar layer metadata without requiring images or embeddings", async () => {
  request.mockResolvedValue({ items: [{ id: "custom", collection_id: "existing", name: "Samples",
    data_kind: "user-defined-samples", schema_version: "v1", capabilities: [],
    data_schema: { type: "object" }, extensions: { "custom/v1": { note: "preserved" } } }], next_cursor: null });
  const { container } = render(<CollectionLayers collectionId="existing" />);
  expect(request).not.toHaveBeenCalled();
  const details = container.querySelector<HTMLDetailsElement>("details:last-child")!;
  details.open = true;
  fireEvent(details, new Event("toggle"));
  await screen.findByRole("option", { name: "Samples (user-defined-samples)" });
  fireEvent.change(screen.getByLabelText("Collection layer"), { target: { value: "custom" } });
  expect(await screen.findByText("This layer provides metadata only. Record browsing is unavailable.")).toBeTruthy();
  expect(screen.getByText(/Available operations: metadata only/)).toBeTruthy();
  expect(request).toHaveBeenCalledTimes(1);
  expect(container.querySelector("img")).toBeNull();
});

it("shows unavailable capabilities without presenting an empty collection as success", async () => {
  request.mockRejectedValue(new Error("layer capability is not configured"));
  const { container } = render(<CollectionLayers collectionId="existing" />);
  const details = container.querySelector<HTMLDetailsElement>("details:last-child")!;
  details.open = true;
  fireEvent(details, new Event("toggle"));
  expect(await screen.findByRole("alert")).toHaveTextContent("not configured");
  expect(screen.queryByText("No layers registered in this collection.")).toBeNull();
});

it("clears record loading when the layer is deselected before records arrive", async () => {
  request.mockImplementation((path: string) => path.includes("/records")
    ? new Promise(() => undefined)
    : Promise.resolve({ items: [{ id: "custom", collection_id: "existing", name: "Samples",
      data_kind: "samples", schema_version: "v1", capabilities: ["enumerate"],
      data_schema: { type: "object" } }], next_cursor: null }));
  const { container } = render(<CollectionLayers collectionId="existing" />);
  const details = container.querySelector<HTMLDetailsElement>("details:last-child")!;
  details.open = true;
  fireEvent(details, new Event("toggle"));
  await screen.findByRole("option", { name: "Samples (samples)" });
  fireEvent.change(screen.getByLabelText("Collection layer"), { target: { value: "custom" } });
  expect(await screen.findByText("Loading records…")).toBeTruthy();
  fireEvent.change(screen.getByLabelText("Collection layer"), { target: { value: "" } });
  expect(screen.queryByText("Loading records…")).toBeNull();
  expect(screen.queryByText("Loading layers…")).toBeNull();
});

function layer(id: string) {
  return { id, collection_id: "existing", name: `Layer ${id}`, data_kind: "samples", schema_version: "v1",
    capabilities: ["enumerate"], data_schema: { type: "object" } };
}

function openLayers(container: HTMLElement) {
  const details = container.querySelector<HTMLDetailsElement>("details:last-child")!;
  details.open = true;
  fireEvent(details, new Event("toggle"));
}

it("returns to earlier record pages with the cursor that loaded them", async () => {
  request.mockImplementation((path: string) => {
    if (!path.includes("/records")) return Promise.resolve({ items: [layer("custom")], next_cursor: null });
    const after = new URL(path, "http://x").searchParams.get("after");
    const id = after === "r1" ? "record-2" : after === "r2" ? "record-3" : "record-1";
    return Promise.resolve({ items: [{ id, source_revision: "v1" }], partial: false,
      next_cursor: after === "r2" ? null : after === "r1" ? "r2" : "r1" });
  });
  const { container } = render(<CollectionLayers collectionId="existing" />);
  openLayers(container);
  await screen.findByRole("option", { name: "Layer custom (samples)" });
  fireEvent.change(screen.getByLabelText("Collection layer"), { target: { value: "custom" } });
  await screen.findByText(/record-1 ·/);
  expect(screen.queryByRole("button", { name: "Previous records" })).toBeNull();
  fireEvent.click(screen.getByRole("button", { name: "Next records" }));
  await screen.findByText(/record-2 ·/);
  fireEvent.click(screen.getByRole("button", { name: "Next records" }));
  await screen.findByText(/record-3 ·/);
  fireEvent.click(screen.getByRole("button", { name: "Previous records" }));
  await screen.findByText(/record-2 ·/);
  expect(request).toHaveBeenLastCalledWith(expect.stringContaining("/records?limit=20&after=r1"), expect.anything());
  fireEvent.click(screen.getByRole("button", { name: "Previous records" }));
  await screen.findByText(/record-1 ·/);
  expect(request).toHaveBeenLastCalledWith(expect.stringMatching(/\/records\?limit=20&after=$/), expect.anything());
  expect(screen.queryByRole("button", { name: "Previous records" })).toBeNull();
});

it("returns to earlier layer pages and disables paging while records load", async () => {
  request.mockImplementation((path: string) => {
    if (path.includes("/records")) return new Promise(() => undefined);
    const after = new URL(path, "http://x").searchParams.get("after");
    return Promise.resolve(after === "l1"
      ? { items: [layer("second")], next_cursor: null }
      : { items: [layer("first")], next_cursor: "l1" });
  });
  const { container } = render(<CollectionLayers collectionId="existing" />);
  openLayers(container);
  await screen.findByRole("option", { name: "Layer first (samples)" });
  expect(screen.queryByRole("button", { name: "Previous layers" })).toBeNull();
  fireEvent.click(screen.getByRole("button", { name: "Next layers" }));
  await screen.findByRole("option", { name: "Layer second (samples)" });
  fireEvent.change(screen.getByLabelText("Collection layer"), { target: { value: "second" } });
  await screen.findByText("Loading records…");
  expect(screen.getByRole("button", { name: "Previous layers" })).toBeDisabled();
  fireEvent.change(screen.getByLabelText("Collection layer"), { target: { value: "" } });
  fireEvent.click(screen.getByRole("button", { name: "Previous layers" }));
  await screen.findByRole("option", { name: "Layer first (samples)" });
  expect(screen.queryByRole("option", { name: "Layer second (samples)" })).toBeNull();
  expect(request).toHaveBeenLastCalledWith(expect.stringMatching(/\/layers\?limit=100&after=$/), expect.anything());
  expect(screen.queryByRole("button", { name: "Previous layers" })).toBeNull();
});

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, expect, it, vi } from "vitest";
import { CollectionOntology } from "./CollectionOntology";

const request = vi.hoisted(() => vi.fn());
vi.mock("@/lib/api", () => ({ api: request }));
beforeEach(() => { request.mockReset(); });

function version(id: string) {
  return { version_id: id, document: { name: `Ontology ${id}`, concepts: [],
    mappings: [{ concept_id: "c", property_id: "p", collection_id: "existing", layer_id: "l", field: "f" }] } };
}

it("does not duplicate a later ontology page when the panel is reopened", async () => {
  request.mockImplementation((path: string) => Promise.resolve(path.includes("after=page-2")
    ? { items: [version("b")], next_cursor: null }
    : { items: [version("a")], next_cursor: "page-2" }));
  const { container } = render(<CollectionOntology collectionId="existing" />);
  const details = container.querySelector<HTMLDetailsElement>("details")!;
  details.open = true;
  fireEvent(details, new Event("toggle"));
  fireEvent.click(await screen.findByRole("button", { name: "More ontologies" }));
  await screen.findByRole("option", { name: "Ontology b" });
  details.open = false;
  fireEvent(details, new Event("toggle"));
  details.open = true;
  fireEvent(details, new Event("toggle"));
  // "Ontology b" is already rendered from the first load, so wait for the
  // reopened page request itself to settle before counting options.
  await waitFor(() => expect(request).toHaveBeenCalledTimes(3));
  await waitFor(() => expect(screen.queryByText("Loading ontology results…")).toBeNull());
  expect(screen.getAllByRole("option", { name: "Ontology b" })).toHaveLength(1);
  expect(screen.getAllByRole("option", { name: "Ontology a" })).toHaveLength(1);
});

const reviewed = { version_id: "v1", reviewed_by: "reviewer", document: { name: "Reviewed",
  concepts: [{ id: "a", name: "Concept A", description: "first" }, { id: "b", name: "Concept B", description: "second" }],
  mappings: ["a", "b"].map(id => ({ concept_id: id, property_id: "code", collection_id: "existing", layer_id: "l", layer_version: "x", field: "f" })),
  relationships: [] } };

function result(id: string) {
  return { evidence: [{ id, collection_id: "existing", layer_id: "l", source_revision: "r" }], scanned: 1,
    partial: false, truncated: false, warnings: [], related_evidence: [] };
}

async function openConcept(concept: string) {
  const { container } = render(<CollectionOntology collectionId="existing" />);
  const details = container.querySelector<HTMLDetailsElement>("details")!;
  details.open = true;
  fireEvent(details, new Event("toggle"));
  await screen.findByRole("option", { name: "Reviewed" });
  fireEvent.change(screen.getByLabelText("Reviewed ontology"), { target: { value: "v1" } });
  fireEvent.change(screen.getByLabelText("Ontology concept"), { target: { value: concept } });
}

function searchBody() {
  const call = request.mock.calls.find(([path]) => path === "/v1/ontology/search")!;
  return JSON.parse(call[1].body);
}

it("keeps exact-match text literal unless a number is chosen", async () => {
  request.mockImplementation((path: string) => Promise.resolve(path === "/v1/ontology/search"
    ? result("hit") : { items: [reviewed], next_cursor: null }));
  await openConcept("a");
  fireEvent.change(screen.getByLabelText("Concept property"), { target: { value: "code" } });
  fireEvent.change(screen.getByLabelText("Property value"), { target: { value: "123" } });
  fireEvent.click(screen.getByRole("button", { name: "Search concept" }));
  await screen.findByLabelText("Semantic results");
  expect(searchBody().predicates).toEqual([{ property_id: "code", op: "eq", value: "123" }]);

  request.mockClear();
  fireEvent.change(screen.getByLabelText("Property value type"), { target: { value: "number" } });
  fireEvent.click(screen.getByRole("button", { name: "Search concept" }));
  await waitFor(() => expect(request).toHaveBeenCalled());
  expect(searchBody().predicates[0].value).toBe(123);

  request.mockClear();
  fireEvent.change(screen.getByLabelText("Property value"), { target: { value: "abc" } });
  fireEvent.click(screen.getByRole("button", { name: "Search concept" }));
  expect(await screen.findByRole("alert")).toHaveTextContent("Enter a number");
  expect(request).not.toHaveBeenCalled();
});

it("discards a search result that arrives after the concept changed", async () => {
  let resolveA: (value: unknown) => void = () => undefined;
  let searchSignal: AbortSignal | undefined;
  request.mockImplementation((path: string, init?: RequestInit) => {
    if (path !== "/v1/ontology/search") return Promise.resolve({ items: [reviewed], next_cursor: null });
    searchSignal = init?.signal ?? undefined;
    return new Promise(resolve => { resolveA = resolve; });
  });
  await openConcept("a");
  fireEvent.click(screen.getByRole("button", { name: "Search concept" }));
  await screen.findByText("Loading ontology results…");
  fireEvent.change(screen.getByLabelText("Ontology concept"), { target: { value: "b" } });
  expect(searchSignal?.aborted).toBe(true);
  expect(screen.queryByText("Loading ontology results…")).toBeNull();
  resolveA(result("stale-a"));
  await new Promise(resolve => setTimeout(resolve, 0));
  expect(screen.queryByLabelText("Semantic results")).toBeNull();
  expect(screen.queryByText(/stale-a/)).toBeNull();
  expect(screen.getByRole("button", { name: "Search concept" })).toBeEnabled();
});

it("shows the empty state when loaded ontologies map only other collections", async () => {
  request.mockResolvedValue({ items: [version("other")], next_cursor: null });
  const { container } = render(<CollectionOntology collectionId="elsewhere" />);
  const details = container.querySelector<HTMLDetailsElement>("details")!;
  details.open = true;
  fireEvent(details, new Event("toggle"));
  expect(await screen.findByText("No reviewed ontologies available.")).toBeInTheDocument();
  expect(screen.queryByRole("option", { name: "Ontology other" })).toBeNull();
});

const filtered = { ...reviewed, document: { ...reviewed.document,
  relationships: [{ id: "rel", description: "supports", source_concept: "a", source_property: "code", target_property: "code" }] } };

const filterEdits: [string, () => void][] = [
  ["property", () => fireEvent.change(screen.getByLabelText("Concept property"), { target: { value: "" } })],
  ["comparison", () => fireEvent.change(screen.getByLabelText("Property comparison"), { target: { value: "gte" } })],
  ["value", () => fireEvent.change(screen.getByLabelText("Property value"), { target: { value: "x" } })],
  ["value type", () => fireEvent.change(screen.getByLabelText("Property value type"), { target: { value: "boolean" } })],
  ["relationship", () => fireEvent.change(screen.getByLabelText("Concept relationship"), { target: { value: "rel" } })],
];

it.each(filterEdits)("clears the shown result when the %s filter changes", async (_name, edit) => {
  request.mockImplementation((path: string) => Promise.resolve(path === "/v1/ontology/search"
    ? result("shown") : { items: [filtered], next_cursor: null }));
  await openConcept("a");
  fireEvent.change(screen.getByLabelText("Concept property"), { target: { value: "code" } });
  fireEvent.click(screen.getByRole("button", { name: "Search concept" }));
  await screen.findByLabelText("Semantic results");
  edit();
  expect(screen.queryByLabelText("Semantic results")).toBeNull();
});

it.each(filterEdits)("discards a pending search when the %s filter changes", async (_name, edit) => {
  let resolveSearch: (value: unknown) => void = () => undefined;
  let searchSignal: AbortSignal | undefined;
  request.mockImplementation((path: string, init?: RequestInit) => {
    if (path !== "/v1/ontology/search") return Promise.resolve({ items: [filtered], next_cursor: null });
    searchSignal = init?.signal ?? undefined;
    return new Promise(resolve => { resolveSearch = resolve; });
  });
  await openConcept("a");
  fireEvent.change(screen.getByLabelText("Concept property"), { target: { value: "code" } });
  fireEvent.click(screen.getByRole("button", { name: "Search concept" }));
  await screen.findByText("Loading ontology results…");
  edit();
  expect(searchSignal?.aborted).toBe(true);
  expect(screen.queryByText("Loading ontology results…")).toBeNull();
  resolveSearch(result("stale"));
  await new Promise(resolve => setTimeout(resolve, 0));
  expect(screen.queryByLabelText("Semantic results")).toBeNull();
  expect(screen.getByRole("button", { name: "Search concept" })).toBeEnabled();
});

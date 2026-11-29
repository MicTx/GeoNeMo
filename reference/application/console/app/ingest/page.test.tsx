// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { streamJson } from "@/lib/stream";
import { withCapabilities } from "@/test-utils";
import IngestPage from "./page";

vi.mock("@/lib/stream", () => ({ streamJson: vi.fn() }));

describe("Ingest page", () => {
  it("uses factual catalog ingest and directs embedding work to shared retrieval", async () => {
    vi.mocked(streamJson).mockImplementation(async (_url, _body, onEvent) => {
      onEvent({ type: "progress", current: 1, total: 2, pct: 50 });
      onEvent({
        type: "done",
        stats: {
          discovered: 2,
          upserted: 1,
          skipped: 0,
          skipped_existing: 1,
          errors: 0,
          collection: "imagery",
        },
      });
    });
    render(<IngestPage />, { wrapper: withCapabilities() });
    fireEvent.change(screen.getByPlaceholderText("data/images"), {
      target: { value: "preview" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Ingest" }));

    await waitFor(() => expect(streamJson).toHaveBeenCalledWith(
      "/api/services/v1/catalog/ingest-directory",
      { path: "preview", batch_size: 16, replace_existing: false },
      expect.any(Function),
    ));
    expect(await screen.findByText("Ingest complete")).toBeVisible();
    expect(screen.getByText((_, element) =>
      element?.tagName === "P" && element.textContent?.includes("50.0%") === true,
    )).toBeVisible();
    expect(screen.getByText("imagery")).toBeVisible();
    expect(screen.getByRole("link", { name: "Embeddings" })).toHaveAttribute("href", "/embeddings");
    expect(screen.queryByText("Embedded")).not.toBeInTheDocument();
    expect(screen.queryByText("Re-embed existing")).not.toBeInTheDocument();
  });
  it("replaces existing catalog records without sending a retired embedding option", async () => {
    vi.mocked(streamJson).mockResolvedValue(undefined);
    render(<IngestPage />);
    fireEvent.change(screen.getByPlaceholderText("data/images"), { target: { value: "preview" } });
    fireEvent.click(screen.getByRole("checkbox", { name: "Replace existing catalog records" }));
    fireEvent.click(screen.getByRole("button", { name: "Ingest" }));
    await waitFor(() => expect(streamJson).toHaveBeenLastCalledWith(
      "/api/services/v1/catalog/ingest-directory",
      { path: "preview", batch_size: 16, replace_existing: true },
      expect.any(Function),
    ));
  });
  it("does not point to Embeddings when the deployment has no retrieval", () => {
    render(<IngestPage />, { wrapper: withCapabilities(["catalog"]) });
    expect(screen.getByText("Ingest records catalog facts.")).toBeVisible();
    expect(screen.queryByRole("link", { name: "Embeddings" })).not.toBeInTheDocument();
  });
});

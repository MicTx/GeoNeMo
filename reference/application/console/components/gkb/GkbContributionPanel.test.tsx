// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { renderWithQueries as render } from "@/test-utils";
import { fireEvent, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { gkbApi, idempotencyKey } from "@/lib/api";
import { GkbContributionPanel } from "./GkbContributionPanel";

vi.mock("@/lib/api", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/lib/api")>();
  return {
    ...actual,
    idempotencyKey: vi.fn().mockResolvedValue("stable-contribution-key"),
    gkbApi: { ...actual.gkbApi, contribute: vi.fn() },
  };
});

describe("GKB contribution panel", () => {
  beforeEach(() => {
    vi.mocked(gkbApi.contribute).mockReset();
    vi.mocked(idempotencyKey).mockClear();
  });

  it("retries the identical artifact and idempotency key after an uncertain failure", async () => {
    vi.mocked(gkbApi.contribute)
      .mockRejectedValueOnce(new Error("connection lost"))
      .mockResolvedValueOnce({
        artifact_id: "gkb_retry",
        artifact_uri: "gkb://artifact/gkb_retry",
        content_hash: "a".repeat(64),
        durability: "committed",
        projection_state: "pending",
        event_sequence: 1,
        duplicate: true,
        warnings: [],
      });
    render(<GkbContributionPanel />);
    fireEvent.click(screen.getByText("Contribute knowledge"));
    fireEvent.change(screen.getByLabelText("Project ID"), { target: { value: "coast" } });
    fireEvent.change(screen.getByLabelText("Title"), { target: { value: "Coast changed" } });
    fireEvent.change(screen.getByLabelText("Summary"), { target: { value: "A bounded observation." } });
    fireEvent.change(screen.getByLabelText("Finding"), { target: { value: "The coast changed." } });
    fireEvent.click(screen.getByRole("button", { name: "Contribute artifact" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("connection lost");

    const first = vi.mocked(gkbApi.contribute).mock.calls[0];
    fireEvent.click(screen.getByRole("button", { name: "Retry identical contribution" }));
    await waitFor(() => expect(gkbApi.contribute).toHaveBeenCalledTimes(2));
    expect(vi.mocked(gkbApi.contribute).mock.calls[1]).toEqual(first);
    expect(await screen.findByRole("status")).toHaveTextContent("Existing idempotent receipt recovered");
  });
});

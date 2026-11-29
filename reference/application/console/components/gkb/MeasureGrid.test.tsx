// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { fireEvent, render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { MeasureGrid } from "./MeasureGrid";

describe("GKB measure grid", () => {
  beforeEach(() => {
    Object.defineProperty(navigator, "clipboard", {
      value: { writeText: vi.fn() },
      configurable: true,
    });
  });

  it("turns canonical overlap measures into a scannable quantitative dashboard", () => {
    render(
      <MeasureGrid
        measures={{
          source_acquisition_depth: {
            value: 32,
            unit: "count",
            method: "scene_id with source_id fallback",
          },
          catalog_record_count: { value: 76, unit: "count" },
          footprint_group_count: { value: 12, unit: "count" },
          inferred_derived_product_count: { value: 44, unit: "count" },
          common_area_km2: { value: 2.179288023651123, unit: "km2" },
          core_metadata_completeness: { value: 1, unit: "fraction" },
          horizontal_accuracy_coverage: { value: 0, unit: "fraction" },
          reported_temporal_span_days: {
            value: 5083.657962962963,
            unit: "day",
          },
        }}
      />,
    );

    expect(screen.getByText("Source acquisition depth")).toBeInTheDocument();
    expect(screen.getByText("32")).toBeInTheDocument();
    expect(screen.getByText("76")).toBeInTheDocument();
    expect(screen.getByText("12")).toBeInTheDocument();
    expect(screen.getByText("44")).toBeInTheDocument();
    expect(screen.getByText("2.179 km²")).toBeInTheDocument();
    expect(screen.getByText("100%")).toBeInTheDocument();
    expect(screen.getByText("0%")).toBeInTheDocument();
    expect(screen.getByText("5,083.7 days")).toBeInTheDocument();
    expect(
      screen.getByText(
        (_, element) =>
          element?.tagName === "DIV" &&
          element.textContent ===
            "Method · scene_id with source_id fallback",
      ),
    ).toBeInTheDocument();
    expect(
      screen.getByRole("progressbar", {
        name: "Core metadata completeness",
      }),
    ).toHaveAttribute("aria-valuenow", "100");
  });

  it("preserves scalar, unknown-unit, and structured values without inventing meaning", () => {
    render(
      <MeasureGrid
        measures={{
          analyst_note: "bounded sample",
          signal_strength: { value: 4.25, unit: "qux" },
          structured_result: {
            value: { status: "partial" },
            unit: "record",
            method: "producer-defined",
          },
        }}
      />,
    );

    expect(screen.getByText("bounded sample")).toBeInTheDocument();
    expect(screen.getByText("4.25 qux")).toBeInTheDocument();
    expect(
      screen.getByText('{"status":"partial"} record'),
    ).toBeInTheDocument();
    expect(
      screen.getByText(
        (_, element) =>
          element?.tagName === "DIV" &&
          element.textContent === "Method · producer-defined",
      ),
    ).toBeInTheDocument();
  });

  it("copies the exact canonical measure value", () => {
    const measure = {
      value: 2.179288023651123,
      unit: "km2",
      method: "geodesic area",
    };
    render(<MeasureGrid measures={{ common_area_km2: measure }} />);

    fireEvent.click(
      screen.getByRole("button", { name: "Copy Common area km2" }),
    );

    expect(navigator.clipboard.writeText).toHaveBeenCalledWith(
      JSON.stringify(measure),
    );
  });

  it("retains the explicit empty state", () => {
    render(<MeasureGrid measures={{}} />);

    expect(screen.getByText("No measures are recorded.")).toBeInTheDocument();
  });
});

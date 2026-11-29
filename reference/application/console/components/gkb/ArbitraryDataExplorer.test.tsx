// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { ArbitraryDataExplorer } from "./ArbitraryDataExplorer";

describe("arbitrary artifact data", () => {
  it("keeps unknown values inert and searches by JSON path", () => {
    const writeText = vi.fn();
    Object.assign(navigator, { clipboard: { writeText } });
    render(
      <ArbitraryDataExplorer
        data={{
          known: { agent_id: "agent-1" },
          unknown: { mystery_id: "<script>alert(1)</script>" },
          external: "https://example.test/reference",
          mixed: [null, "text", { nested: true }],
        }}
        references={[
          {
            path: '$["known"]["agent_id"]',
            value: "agent-1",
            kind: "agent",
            href: "/agents?agent=agent-1",
            external: false,
            available: true,
          },
          {
            path: '$["external"]',
            value: "https://example.test/reference",
            kind: "external",
            href: "https://example.test/reference",
            external: true,
            available: true,
          },
        ]}
      />,
    );

    expect(screen.getByText("<script>alert(1)</script>")).toBeInTheDocument();
    expect(screen.queryByRole("script")).not.toBeInTheDocument();
    const external = screen.getByRole("link", { name: "Open External" });
    expect(external).toHaveAttribute("target", "_blank");
    expect(external).toHaveAttribute("rel", "noopener noreferrer");
    fireEvent.click(screen.getByRole("button", { name: "Copy subtree at $" }));
    expect(writeText).toHaveBeenCalledWith(expect.stringContaining('"mystery_id"'));
    fireEvent.change(screen.getByLabelText("Search arbitrary artifact data"), {
      target: { value: "mystery_id" },
    });
    expect(screen.getByText('$["unknown"]["mystery_id"]')).toBeInTheDocument();
  });

  it("pages arrays in groups of 100", () => {
    render(
      <ArbitraryDataExplorer
        data={Array.from({ length: 125 }, (_, index) => `value-${index}`)}
        references={[]}
      />,
    );
    expect(screen.getByText("value-99")).toBeInTheDocument();
    expect(screen.queryByText("value-100")).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Show next 25" }));
    expect(screen.getByText("value-124")).toBeInTheDocument();
  });

  it("announces deep or oversized traversal limits while retaining raw JSON", () => {
    let deep: unknown = "leaf";
    for (let index = 0; index < 40; index += 1) deep = { child: deep };
    render(<ArbitraryDataExplorer data={deep} references={[]} />);

    expect(screen.getByText(/Interactive traversal stopped at depth 32/)).toBeInTheDocument();
    expect(
      screen.getByText(/Interactive tree unavailable within the bounded explorer limits/),
    ).toBeInTheDocument();
    const rawSummary = screen.getByText("Raw JSON fallback");
    expect(rawSummary).toBeInTheDocument();
    const rawDetails = rawSummary.closest("details");
    expect(rawDetails).not.toBeNull();
    Object.defineProperty(rawDetails, "open", { value: true, configurable: true });
    fireEvent(rawDetails as HTMLElement, new Event("toggle", { bubbles: true }));
    expect(screen.getByText(/"leaf"/)).toBeInTheDocument();
  });

  it("bounds oversized array inspection and searches only inspected scalar values", () => {
    render(
      <ArbitraryDataExplorer
        data={Array.from({ length: 10_050 }, (_, index) => `value-${index}`)}
        references={[]}
      />,
    );

    expect(screen.getByText("10,000 interactive nodes · arrays page by 100")).toBeInTheDocument();
    const search = screen.getByLabelText("Search arbitrary artifact data");
    fireEvent.change(search, { target: { value: "value-10020" } });
    expect(screen.getByText("No matches.")).toBeInTheDocument();
    fireEvent.change(search, { target: { value: "value-9998" } });
    expect(screen.getByText("value-9998")).toBeInTheDocument();
  });
});

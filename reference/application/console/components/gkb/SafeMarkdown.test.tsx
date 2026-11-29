// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { SafeMarkdown } from "./SafeMarkdown";

describe("safe GKB Markdown", () => {
  it("allows marked HTTP links and descriptor-allowlisted internal destinations", () => {
    render(
      <SafeMarkdown
        availableInternalHrefs={
          new Set([
            "/gkb/gkb_01J00000000000000000000000",
            "/agents?agent=agent-1",
          ])
        }
      >
        {
          "[safe](https://example.test) [artifact](gkb://artifact/gkb_01J00000000000000000000000) [agent](/agents?agent=agent-1) [unresolved](/runs?run_id=missing) [unsafe](javascript:alert(1)) [protocol-relative](//example.test) [backslash](/\\\\example.test) <script>alert(2)</script>"
        }
      </SafeMarkdown>,
    );
    const external = screen.getByRole("link", { name: "safe External" });
    expect(external).toHaveAttribute(
      "href",
      "https://example.test",
    );
    expect(external).toHaveAttribute("target", "_blank");
    expect(external).toHaveAttribute("rel", "noopener noreferrer");
    expect(screen.getByText("External")).toBeVisible();
    expect(screen.queryByRole("link", { name: "unsafe" })).not.toBeInTheDocument();
    expect(screen.getByRole("link", { name: "artifact" })).toHaveAttribute(
      "href",
      "/gkb/gkb_01J00000000000000000000000",
    );
    expect(screen.getByRole("link", { name: "agent" })).toHaveAttribute(
      "href",
      "/agents?agent=agent-1",
    );
    expect(screen.queryByRole("link", { name: "unresolved" })).not.toBeInTheDocument();
    expect(
      screen.queryByRole("link", { name: "protocol-relative" }),
    ).not.toBeInTheDocument();
    expect(screen.queryByRole("link", { name: "backslash" })).not.toBeInTheDocument();
    expect(screen.queryByRole("script")).not.toBeInTheDocument();
  });

  it("keeps a missing GKB target as inert text", () => {
    render(
      <SafeMarkdown availableInternalHrefs={new Set()}>
        [missing](gkb://artifact/gkb_01J00000000000000000000099)
      </SafeMarkdown>,
    );

    expect(screen.getByText("missing")).toBeInTheDocument();
    expect(screen.queryByRole("link", { name: "missing" })).not.toBeInTheDocument();
  });

  it("linkifies descriptor-approved plain and inline-code GKB URIs", () => {
    const artifactId = "gkb_01J00000000000000000000077";
    const destination = `/gkb/${artifactId}`;
    const title = "Resolved shoreline artifact";
    render(
      <SafeMarkdown
        availableInternalHrefs={new Set([destination])}
        internalLinkLabels={new Map([[destination, title]])}
      >
        {[
          `Plain gkb://artifact/${artifactId} — source.`,
          `\`gkb://artifact/${artifactId}\``,
          "`gkb://artifact/gkb_01J00000000000000000000999`",
        ].join(" ")}
      </SafeMarkdown>,
    );

    const links = screen.getAllByRole("link", {
      name: title,
    });
    expect(links).toHaveLength(2);
    expect(links[0]).toHaveAttribute("href", destination);
    expect(links[0]).toHaveAttribute(
      "title",
      `gkb://artifact/${artifactId}`,
    );
    expect(links[1]).toHaveAttribute("href", destination);
    expect(
      screen.queryByRole("link", {
        name: "gkb://artifact/gkb_01J00000000000000000000999",
      }),
    ).not.toBeInTheDocument();
  });
});

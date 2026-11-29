// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import SkillsToolsPage from "./page";

const inventory = {
  status: "ready",
  catalog: { digest: "sha256:future", skill_count: 2, tool_count: 1, resource_template_count: 1 },
  resources: [
    { name: "existing-skill", title: "Existing skill", uri: "skill://existing-skill/SKILL.md", mimeType: "text/markdown" },
    { name: "future-skill", title: "A newly published skill", uri: "skill://future-skill/SKILL.md", description: "Added without a Console change." },
  ],
  resource_templates: [{ name: "skill-files", uriTemplate: "skill://{skill}/{+path}", description: "Supporting files" }],
  tools: [{ name: "future_tool", title: "Future tool", description: "A newly registered tool.", inputSchema: { type: "object", properties: { record_id: { type: "string" } } }, annotations: { readOnlyHint: true, idempotentHint: true } }],
};

describe("Skills & Tools page", () => {
  beforeEach(() => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue({ ok: true, json: async () => inventory }));
  });

  it("renders arbitrary live catalog entries without a skill allowlist", async () => {
    render(<SkillsToolsPage />);

    expect(await screen.findByText("A newly published skill")).toBeInTheDocument();
    expect(screen.getByText("Future tool")).toBeInTheDocument();
    expect(screen.getByText("skill://{skill}/{+path}")).toBeInTheDocument();
    expect(screen.getByText("sha256:future")).toBeInTheDocument();
    expect(screen.getByText("read only")).toBeInTheDocument();
    await waitFor(() => expect(fetch).toHaveBeenCalledWith(
      "/api/services/v1/console/mcp/catalog",
      expect.objectContaining({ cache: "no-store" }),
    ));
  });
});

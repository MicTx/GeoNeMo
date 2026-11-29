// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { fireEvent, render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { ALL_CAPABILITIES, TOOLKIT_CAPABILITIES, discoveryWith } from "@/lib/capability-fixtures";
import { PageLink, useDeployment } from "./capability-gate";
import { Shell } from "./shell";

const navigation = vi.hoisted(() => ({ pathname: "/status" }));
vi.mock("next/navigation", () => ({ usePathname: () => navigation.pathname }));
vi.mock("next/image", () => ({ default: () => <span data-testid="brand-image" /> }));

function services(...discoveries: Array<unknown | null>) {
  return vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
    const url = String(input);
    if (url === "/api/config") {
      return new Response(JSON.stringify({ label: "Production" }), { status: 200 });
    }
    if (url === "/api/services/v1/console/discovery") {
      const discovery = discoveries.length > 1 ? discoveries.shift() : discoveries[0];
      return discovery === null
        ? new Response(null, { status: 503 })
        : new Response(JSON.stringify(discovery), { status: 200 });
    }
    return new Response(null, { status: 401 });
  });
}

function DeploymentStatus() {
  return <p>Discovery {useDeployment().status}</p>;
}

function linkNames() {
  return new Set(screen.queryAllByRole("link").map((link) => link.textContent?.trim()));
}

describe("services console navigation", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    navigation.pathname = "/status";
  });

  it("shows discovered browser UIs without exposing raw storage services", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url === "/api/config") {
        return new Response(JSON.stringify({
          label: "Isolated development",
          git_sha: "c82fc32956020a985bfd953ca9f4bdc2801c5723",
        }), { status: 200 });
      }
      return new Response(JSON.stringify({
        endpoints: {
          phoenix: "http://localhost:16006",
          litellm: "http://localhost:14000",
        },
        capabilities: [{ name: "mcp", available: true, routes: [] }],
      }), { status: 200 });
    });

    render(<Shell><p>Content</p></Shell>);

    expect((await screen.findAllByRole("link", { name: /Phoenix/ }))[0]).toHaveAttribute(
      "href",
      "http://localhost:16006",
    );
    expect(screen.queryAllByRole("link", { name: /LiteLLM/ })).toHaveLength(0);
    expect(screen.getAllByRole("link", { name: /OpenAPI schema/ })[0]).toHaveAttribute(
      "href",
      "/api/services/openapi.json",
    );
    expect(screen.getAllByRole("link", { name: "Skills & Tools" })[0]).toHaveAttribute(
      "href",
      "/skills-tools",
    );
    expect(screen.queryByText("Milvus")).not.toBeInTheDocument();
    expect(screen.queryByText("Postgres")).not.toBeInTheDocument();
    expect(screen.getByLabelText(
      "Deployed service revision c82fc32956020a985bfd953ca9f4bdc2801c5723",
    )).toHaveTextContent("service c82fc3295602");
  });

  it("keeps the OpenAPI link when optional discovery is unavailable", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      if (String(input) === "/api/config") {
        return new Response(JSON.stringify({ label: "Production" }), { status: 200 });
      }
      return new Response(null, { status: 503 });
    });

    render(<Shell><p>Content</p></Shell>);

    const productionBadge = (await screen.findAllByText("Production"))[0];
    expect(productionBadge).toBeVisible();
    expect(productionBadge).toHaveClass(
      "border-[#76B900]",
      "bg-[#76B900]/20",
      "text-[#76B900]",
    );
    expect(screen.getAllByRole("link", { name: /OpenAPI schema/ })[0]).toBeInTheDocument();
    expect(screen.queryAllByRole("link", { name: /Phoenix/ })).toHaveLength(0);
    expect(screen.queryAllByRole("link", { name: /LiteLLM/ })).toHaveLength(0);
  });

  it.each(["Production-backed development", "Isolated development"])(
    "shows the %s environment in yellow",
    async (label) => {
      vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
        if (String(input) === "/api/config") {
          return new Response(JSON.stringify({ label }), { status: 200 });
        }
        return new Response(null, { status: 503 });
      });

      render(<Shell><p>Content</p></Shell>);

      const developmentBadge = (await screen.findAllByText(label))[0];
      expect(developmentBadge).toHaveClass(
        "border-yellow-400/60",
        "bg-yellow-400/15",
        "text-yellow-300",
      );
    },
  );

  it("rejects malformed or non-HTTP discovered links", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      if (String(input) === "/api/config") {
        return new Response(JSON.stringify({ label: "Production" }), { status: 200 });
      }
      return new Response(JSON.stringify({
        endpoints: { phoenix: "javascript:alert(1)", litellm: "not a URL" },
      }), { status: 200 });
    });

    render(<Shell><p>Content</p></Shell>);

    expect((await screen.findAllByText("Production"))[0]).toBeVisible();
    expect(screen.queryAllByRole("link", { name: /Phoenix/ })).toHaveLength(0);
    expect(screen.queryAllByRole("link", { name: /LiteLLM/ })).toHaveLength(0);
  });

  it("does not render an unvalidated revision value", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      if (String(input) === "/api/config") {
        return new Response(JSON.stringify({
          label: "Production",
          git_sha: "private/path/value",
        }), { status: 200 });
      }
      return new Response(null, { status: 503 });
    });

    render(<Shell><p>Content</p></Shell>);

    expect(await screen.findByLabelText("Deployed service revision unknown")).toHaveTextContent(
      "service unknown",
    );
    expect(screen.queryByText("private/path/value")).not.toBeInTheDocument();
  });

  it("navigates to every part's pages when the deployment has them all", async () => {
    services(discoveryWith(ALL_CAPABILITIES));

    render(<Shell><p>Content</p></Shell>);

    expect((await screen.findAllByRole("link", { name: "Definitions" }))[0]).toHaveAttribute("href", "/agents/definitions");
    const names = linkNames();
    for (const name of ["Overview", "Status", "Telemetry", "Skills & Tools", "Ingest", "Catalog", "Embeddings", "API benchmark", "GKB", "Definitions", "Monitoring", "Chat", "My connections", "External access"]) {
      expect(names).toContain(name);
    }
    expect(screen.getByText("Content")).toBeInTheDocument();
  });

  it("leaves out optional parts the deployment does not provide", async () => {
    services(discoveryWith(TOOLKIT_CAPABILITIES, ["telemetry"]));

    render(<Shell><p>Content</p></Shell>);

    expect((await screen.findAllByRole("link", { name: "GKB" }))[0]).toHaveAttribute("href", "/gkb");
    const names = linkNames();
    for (const name of ["Telemetry", "Definitions", "Monitoring", "Chat", "My connections"]) {
      expect(names).not.toContain(name);
    }
    expect(screen.queryByText("Agents")).not.toBeInTheDocument();
    expect(names).toContain("Status");
    expect(names).toContain("External access");
  });

  it("explains a page reached directly that the deployment does not provide", async () => {
    navigation.pathname = "/agents/monitoring/instance-1";
    services(discoveryWith(TOOLKIT_CAPABILITIES));

    render(<Shell><p>Agent content</p></Shell>);

    expect(await screen.findByRole("heading", { name: "Not available in this deployment" })).toBeVisible();
    expect(screen.getByText(/needs the agent service and monitoring, which this deployment does not provide/)).toBeVisible();
    expect(screen.queryByText("Agent content")).not.toBeInTheDocument();
  });

  it("renders a provided page once discovery confirms it", async () => {
    navigation.pathname = "/agents/definitions/agent-1";
    services(discoveryWith(ALL_CAPABILITIES));

    render(<Shell><p>Agent content</p></Shell>);

    expect(screen.getByText("Checking what this deployment provides…")).toBeVisible();
    expect(screen.queryByText("Agent content")).not.toBeInTheDocument();
    expect(await screen.findByText("Agent content")).toBeVisible();
  });

  it("gives pages the deployment's capabilities, so their links follow the navigation", async () => {
    const page = <Shell>
      <p>Status content</p>
      <PageLink href="/agents/monitoring/agent-1" fallback={<span>Agent agent-1</span>}>Monitor agent-1</PageLink>
      <PageLink href="/settings/connections#embedding-setups">Configure setups</PageLink>
    </Shell>;
    services(discoveryWith(TOOLKIT_CAPABILITIES));
    const { unmount } = render(page);
    expect(await screen.findByText("Status content")).toBeVisible();
    expect(screen.getByText("Agent agent-1")).toBeVisible();
    expect(screen.queryByRole("link", { name: "Monitor agent-1" })).not.toBeInTheDocument();
    expect(screen.queryByRole("link", { name: "Configure setups" })).not.toBeInTheDocument();
    unmount();

    services(discoveryWith(ALL_CAPABILITIES));
    render(page);
    expect(await screen.findByRole("link", { name: "Monitor agent-1" })).toHaveAttribute("href", "/agents/monitoring/agent-1");
    expect(screen.getByRole("link", { name: "Configure setups" })).toHaveAttribute("href", "/settings/connections#embedding-setups");
  });

  it("keeps only links to ungated pages while discovery is unavailable", async () => {
    navigation.pathname = "/settings/access";
    const fetch = services(null);
    render(<Shell>
      <p>Access content</p>
      <DeploymentStatus />
      <PageLink href="/settings/connections">Configure setups</PageLink>
      <PageLink href="/settings/access#tokens">Manage tokens</PageLink>
    </Shell>);
    expect(await screen.findByText("Access content")).toBeVisible();
    expect(await screen.findByText("Discovery unavailable")).toBeInTheDocument();
    expect(fetch).toHaveBeenCalledWith("/api/services/v1/console/discovery", expect.anything());
    expect(screen.queryByRole("link", { name: "Configure setups" })).not.toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Manage tokens" })).toHaveAttribute("href", "/settings/access#tokens");
  });

  it("asks to retry when discovery is unavailable for a gated page", async () => {
    navigation.pathname = "/agents/chat";
    services(null, discoveryWith(ALL_CAPABILITIES));

    render(<Shell><p>Chat content</p></Shell>);

    expect(await screen.findByRole("heading", { name: "Availability unknown" })).toBeVisible();
    expect(screen.queryByText("Chat content")).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Retry" }));
    expect(await screen.findByText("Chat content")).toBeVisible();
  });
});

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { Bot } from "lucide-react";
import { describe, expect, it } from "vitest";
import { availableCapabilities } from "@/lib/capabilities";
import { ALL_CAPABILITIES, TOOLKIT_CAPABILITIES, discoveryWith } from "@/lib/capability-fixtures";
import { hrefAvailable, navigationFor, pageAvailable, pageRequirements, serviceNavigation } from "@/lib/navigation";
import type { Discovery } from "@/lib/types";
import type { ConsolePlugin } from "@/plugins/registry";

function capabilities(names: readonly string[], unavailable: readonly string[] = []) {
  return availableCapabilities(discoveryWith(names, unavailable));
}

function links(groups: ReturnType<typeof navigationFor>) {
  return Object.fromEntries(groups.map((group) => [group.title, group.items.map((item) => item.href)]));
}

describe("console navigation from capability discovery", () => {
  it("shows every area when the deployment has every part", () => {
    expect(links(navigationFor(capabilities(ALL_CAPABILITIES)))).toEqual({
      "Service plane": ["/", "/status", "/telemetry", "/skills-tools"],
      Data: ["/ingest", "/catalog", "/embeddings", "/embeddings/benchmark"],
      Knowledge: ["/gkb"],
      Agents: ["/agents/definitions", "/agents/monitoring", "/agents/chat"],
    });
    const service = serviceNavigation(discoveryWith(ALL_CAPABILITIES) as unknown as Discovery);
    expect(service.map((item) => item.label)).toEqual(["My connections", "External access", "OpenAPI schema"]);
  });

  it("shows only the toolkit's areas without optional parts", () => {
    expect(links(navigationFor(capabilities(TOOLKIT_CAPABILITIES)))).toEqual({
      "Service plane": ["/", "/status", "/skills-tools"],
      Data: ["/ingest", "/catalog", "/embeddings", "/embeddings/benchmark"],
      Knowledge: ["/gkb"],
    });
    const service = serviceNavigation(discoveryWith(TOOLKIT_CAPABILITIES) as unknown as Discovery);
    expect(service.map((item) => item.label)).toEqual(["External access", "OpenAPI schema"]);
  });

  it("treats a listed but unavailable capability as absent", () => {
    const groups = links(navigationFor(capabilities(TOOLKIT_CAPABILITIES.filter((name) => name !== "catalog"), ["catalog", "agent_service", "telemetry"])));
    expect(groups.Data).toEqual(["/embeddings", "/embeddings/benchmark"]);
    expect(groups.Agents).toBeUndefined();
    expect(groups["Service plane"]).not.toContain("/telemetry");
  });

  it("shows only pages that need nothing while discovery is unknown", () => {
    expect(links(navigationFor(new Set()))).toEqual({ "Service plane": ["/"] });
    expect(serviceNavigation(null).map((item) => item.label)).toEqual(["External access", "OpenAPI schema"]);
  });

  it("needs the agent service, and monitoring for agent monitoring", () => {
    expect(pageRequirements("/agents/chat/conversation-1")).toEqual(["agent_service"]);
    expect(pageRequirements("/agents/monitoring/instance-1")).toEqual(["agent_service", "telemetry"]);
    expect(pageRequirements("/runs/run-1")).toEqual(["agent_service", "telemetry"]);
    expect(pageRequirements("/settings/connections")).toEqual(["inference_connections"]);
    expect(pageRequirements("/agentsx")).toEqual([]);
    expect(pageRequirements("/")).toEqual([]);
    expect(pageRequirements("/settings/access")).toEqual([]);
    const agentsOnly = capabilities([...TOOLKIT_CAPABILITIES, "agent_service"]);
    expect(pageAvailable("/agents/definitions/agent-1", agentsOnly)).toBe(true);
    expect(pageAvailable("/agents/monitoring", agentsOnly)).toBe(false);
  });

  it("gates plugin paths and adds plugin navigation only while the plugin is enabled", () => {
    expect(pageRequirements("/vessel-reports/coast/run-1/report.html")).toEqual(["vessel_detection"]);
    const plugin: ConsolePlugin = {
      id: "fixture-view", title: "Fixture view", requires: ["fixture_pack"], paths: ["/fixture-view"],
      navigation: [{ href: "/fixture-view", label: "Fixture view", icon: Bot }],
    };
    expect(links(navigationFor(capabilities([...ALL_CAPABILITIES, "fixture_pack"]), [plugin]))["Use cases"]).toEqual(["/fixture-view"]);
    expect(links(navigationFor(capabilities(ALL_CAPABILITIES), [plugin]))["Use cases"]).toBeUndefined();
    expect(pageAvailable("/fixture-view/item", capabilities(ALL_CAPABILITIES), [plugin])).toBe(false);
  });

  it("checks in-page links by their target page, ignoring query and fragment", () => {
    const toolkit = capabilities(TOOLKIT_CAPABILITIES);
    const everything = capabilities(ALL_CAPABILITIES);
    for (const href of [
      "/settings/connections#embedding-setups",
      "/agents/monitoring/agent%2Fone",
      "/telemetry?service_id=api&from=2026-01-01T00%3A00%3A00Z",
      "/vessel-reports/coast/run-1/report.html",
    ]) {
      expect(hrefAvailable(href, toolkit)).toBe(false);
      expect(hrefAvailable(href, everything)).toBe(true);
    }
    expect(hrefAvailable("/embeddings?authority=catalog", toolkit)).toBe(true);
    expect(hrefAvailable("/embeddings?authority=catalog", capabilities(["catalog"]))).toBe(false);
    // Pages that need nothing, and links that leave the console, always pass.
    expect(hrefAvailable("/settings/access", capabilities([]))).toBe(true);
    expect(hrefAvailable("https://phoenix.example.test/trace/1", capabilities([]))).toBe(true);
    expect(hrefAvailable("//phoenix.example.test/agents/monitoring", capabilities([]))).toBe(true);
  });

  it("reads only well-formed available capabilities", () => {
    expect([...availableCapabilities({ capabilities: [
      { name: "catalog" }, { name: "gkb", available: false }, { available: true }, null, "mcp",
    ] })]).toEqual(["catalog"]);
    expect(availableCapabilities({ endpoints: {} }).size).toBe(0);
    expect(availableCapabilities(null).size).toBe(0);
  });
});

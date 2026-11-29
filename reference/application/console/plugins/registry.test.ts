// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from "vitest";
import { availableCapabilities } from "@/lib/capabilities";
import { ALL_CAPABILITIES, TOOLKIT_CAPABILITIES, discoveryWith } from "@/lib/capability-fixtures";
import { CONSOLE_PLUGINS, enabledPlugins, pluginEnabled } from "@/plugins/registry";
import { SHIP_DETECTION_EXTENSION, shipFindings } from "@/plugins/ship-findings/plugin";
import { vesselReports } from "@/plugins/vessel-reports/plugin";

describe("console use-case plugins", () => {
  it("registers the maritime vessel reports as a plugin that needs the maritime pack", () => {
    expect(CONSOLE_PLUGINS).toContain(vesselReports);
    expect(vesselReports.requires).toEqual(["vessel_detection"]);
    expect(vesselReports.paths).toEqual(["/vessel-reports"]);
  });

  it("registers the GKB Ship view as a plugin that needs the maritime pack and serves no page", () => {
    expect(CONSOLE_PLUGINS).toContain(shipFindings);
    expect(shipFindings.requires).toEqual(["vessel_detection"]);
    expect(shipFindings.paths).toEqual([]);
    expect(shipFindings.navigation).toBeUndefined();
    expect(shipFindings.gkbArtifactViews?.map((view) => [view.id, view.extension])).toEqual([
      ["ship-findings", SHIP_DETECTION_EXTENSION],
    ]);
  });

  it("enables the maritime plugins only when vessel detection is available", () => {
    const everything = availableCapabilities(discoveryWith(ALL_CAPABILITIES));
    expect(pluginEnabled(vesselReports, everything)).toBe(true);
    expect(enabledPlugins(everything).map((plugin) => plugin.id)).toEqual(["vessel-reports", "ship-findings"]);

    const toolkit = availableCapabilities(discoveryWith(TOOLKIT_CAPABILITIES));
    expect(pluginEnabled(vesselReports, toolkit)).toBe(false);
    expect(pluginEnabled(shipFindings, toolkit)).toBe(false);
    expect(enabledPlugins(toolkit)).toEqual([]);

    const listedButDown = availableCapabilities(discoveryWith(TOOLKIT_CAPABILITIES, ["vessel_detection"]));
    expect(pluginEnabled(vesselReports, listedButDown)).toBe(false);
    expect(pluginEnabled(shipFindings, listedButDown)).toBe(false);
  });
});

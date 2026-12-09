// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { CAPABILITY } from "@/lib/capabilities";
import type { ConsolePlugin } from "@/plugins/registry";

/** The GKB metadata extension a saved Ship finding carries. */
export const SHIP_DETECTION_EXTENSION = "geonemo.ship-detection/v4";

/**
 * The maritime use case's view of a saved Ship finding in the GKB: its candidates, exports
 * and verified imagery tiles. The tiles come from the maritime pack's
 * `/v1/gkb/artifacts/{id}/ship-visualization`, so the view needs vessel detection.
 */
export const shipFindings: ConsolePlugin = {
  id: "ship-findings",
  title: "Ship findings",
  requires: [CAPABILITY.vesselDetection],
  paths: [],
  gkbArtifactViews: [{
    id: "ship-findings",
    title: "Ship findings",
    titleKey: "Ship findings",
    extension: SHIP_DETECTION_EXTENSION,
    load: () => import("./ShipFindingView").then((module) => module.ShipFindingView),
  }],
};

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { CAPABILITY } from "@/lib/capabilities";
import type { ConsolePlugin } from "@/plugins/registry";

/**
 * The maritime use case's hosted vessel reports (`/vessel-reports/{project}/{run}/{artifact}`),
 * which agents link to. They need the maritime pack's vessel detection.
 */
export const vesselReports: ConsolePlugin = {
  id: "vessel-reports",
  title: "Vessel reports",
  requires: [CAPABILITY.vesselDetection],
  paths: ["/vessel-reports"],
};

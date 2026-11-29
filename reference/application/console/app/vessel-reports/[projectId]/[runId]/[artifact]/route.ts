// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { pluginRoute } from "@/lib/plugin-route";
import { getReportArtifact } from "@/plugins/vessel-reports/artifact-route";
import { vesselReports } from "@/plugins/vessel-reports/plugin";

// The vessel-reports plugin's route: served only when the deployment has the maritime pack.
export const GET = pluginRoute(vesselReports, getReportArtifact);

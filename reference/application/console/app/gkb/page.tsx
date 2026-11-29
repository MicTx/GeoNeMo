// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { GkbCatalog } from "@/components/gkb/GkbCatalog";
import { GkbContributionPanel } from "@/components/gkb/GkbContributionPanel";

export default function GkbPage() {
  return <><GkbContributionPanel /><GkbCatalog /></>;
}

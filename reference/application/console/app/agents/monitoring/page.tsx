// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { Suspense } from "react";
import { MonitoringWorkspace } from "@/components/agents/MonitoringWorkspace";
export default function Page() { return <Suspense fallback={<p>Loading agent monitoring…</p>}><MonitoringWorkspace /></Suspense>; }

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { MonitoringDetailWorkspace } from "@/components/agents/MonitoringDetailWorkspace";
export default async function Page({ params }: { params: Promise<{ agent: string }> }) { const { agent } = await params; return <MonitoringDetailWorkspace agentId={agent} />; }

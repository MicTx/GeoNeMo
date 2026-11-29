// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { DefinitionDetailWorkspace } from "@/components/agents/DefinitionDetailWorkspace";
export default async function Page({ params }: { params: Promise<{ agent: string }> }) { const { agent } = await params; return <DefinitionDetailWorkspace agentId={agent} />; }

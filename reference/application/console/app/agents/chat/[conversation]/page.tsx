// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { ConversationWorkspace } from "@/components/agents/ConversationWorkspace";
export default async function Page({ params }: { params: Promise<{ conversation: string }> }) { const { conversation } = await params; return <ConversationWorkspace conversationId={conversation} />; }

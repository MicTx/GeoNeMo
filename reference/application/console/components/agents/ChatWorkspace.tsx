// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";
import { message, type LocalMessage } from "@/lib/i18n/messages";
import { useLocale } from "@/components/locale-provider";
import Link from "next/link";
import { useEffect, useState } from "react";
import { AgentSurfaceNav } from "./AgentSurfaceNav";
import { InstanceStatus } from "./InstanceStatus";
import { PageShell } from "@/components/PageShell";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { agentsApi, type AgentInstance } from "@/lib/agents-api";

export function ChatWorkspace() {
  const { t, text: localText } = useLocale();
  const [instances, setInstances] = useState<AgentInstance[]>([]);
  const [search, setSearch] = useState("");
  const [offset, setOffset] = useState(0);
  const [total, setTotal] = useState(0);
  const [error, setError] = useState<string | null | LocalMessage>(null);
  useEffect(() => { let active = true; const load = () => agentsApi.listInstances(new URLSearchParams({ search, limit: "50", offset: String(offset) }).toString()).then((page) => { if (active) { setInstances(page.items); setTotal(page.total); setError(null); } }).catch((cause) => { if (active) setError(cause instanceof Error ? cause.message : message("Chat unavailable.")); }); void load(); const timer = setInterval(() => void load(), 15000); return () => { active = false; clearInterval(timer); }; }, [search, offset]);
  const eligible = instances.filter((i) => i.conversation_id && Array.isArray(i.specialization.interaction_modes) && i.specialization.interaction_modes.includes("chat"));
  return <PageShell eyebrow={t("Interactive agents")} title={t("Chat")} description={t("Open an agent's existing session to continue its work. Launch new agents from Definitions.")}><div className="space-y-5"><AgentSurfaceNav active="chat" />{error && <p role="alert" className="text-destructive">{localText(error)}</p>}<label className="block space-y-1 text-xs">{t("Search agents")}<Input value={search} onChange={(e) => { setSearch(e.target.value); setOffset(0); }} /></label><div className="grid gap-3 lg:grid-cols-2">{eligible.map((instance) => <Link key={instance.id} href={`/agents/chat/${instance.conversation_id}`} className="rounded-xl border bg-card p-5 hover:border-primary/45"><div className="flex justify-between gap-3"><h2 className="font-semibold">{instance.name}</h2><InstanceStatus status={instance.status} /></div><p className="mt-3 text-sm text-muted-foreground">{instance.definition_name} · {instance.collections.join(", ")} · {instance.swarm_name ?? t("Ungrouped")}</p><p className="mt-3 text-xs text-primary">{t("Open persistent conversation →")}</p></Link>)}</div>{!eligible.length && <p className="rounded-xl border border-dashed p-8 text-sm text-muted-foreground">{t("No chat-enabled agents on this page.") + " "}<Link className="text-primary" href="/agents/definitions">{t("Open Definitions")}</Link></p>}<div className="flex gap-3"><Button variant="outline" disabled={!offset} onClick={() => setOffset(Math.max(0, offset-50))}>{t("Previous agents")}</Button><Button variant="outline" disabled={offset+50>=total} onClick={() => setOffset(offset+50)}>{t("Next agents")}</Button></div></div></PageShell>;
}

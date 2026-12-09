// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import { useLocale } from "@/components/locale-provider";
import Link from "next/link";
import { useQuery } from "@tanstack/react-query";
import { Archive, GitPullRequest, MessageSquare, Plus, RefreshCw } from "lucide-react";
import { useState } from "react";
import { InstanceManager } from "./InstanceManager";
import { AgentSurfaceNav } from "./AgentSurfaceNav";
import { PageShell } from "@/components/PageShell";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { agentsApi, type AgentSummary } from "@/lib/agents-api";

function stateTone(state: string) {
  if (state === "active") return "border-primary/40 bg-primary/10 text-primary";
  if (state === "deprecated") return "border-yellow-400/40 bg-yellow-400/10 text-yellow-300";
  return "border-border bg-muted text-muted-foreground";
}

export function DefinitionsWorkspace() {
  const { t } = useLocale();
  const [showArchived, setShowArchived] = useState(false);
  const query = useQuery({ queryKey: ["agent-definitions"], queryFn: () => agentsApi.listDefinitions() });
  const agents: AgentSummary[] = query.data?.items ?? [];
  const error = query.error instanceof Error ? query.error.message : null;
  const loading = query.isPending;
  const visible = agents.filter((agent) => showArchived || agent.lifecycle !== "archived");

  return (
    <PageShell eyebrow={t("Agent control plane")} title={t("Definitions & launch")} description={t("Choose a reusable definition, specialize instructions and a task prompt, and launch one independent agent.")} actions={<Button size="sm" variant="outline" onClick={() => void query.refetch()} disabled={query.isFetching}><RefreshCw className="h-3.5 w-3.5" />{t("Refresh")}</Button>}>
      <div className="space-y-5">
        <AgentSurfaceNav active="definitions" />
        {error && <div role="alert" className="rounded-lg border border-destructive/40 bg-destructive/10 p-3 text-sm text-destructive">{error}</div>}
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div><h2 className="font-semibold">{t("Starting definitions")}</h2><p className="text-sm text-muted-foreground">{t("Behavior is authored in geonemo-agents and synchronized by protected CI.")}</p></div>
          <label className="flex items-center gap-2 text-xs text-muted-foreground"><input type="checkbox" checked={showArchived} onChange={(event) => setShowArchived(event.target.checked)} className="accent-[#76b900]" />{t("Show archived")}</label>
        </div>
        {loading ? <div className="grid gap-3 lg:grid-cols-2">{[0, 1, 2, 3].map((item) => <div key={item} className="h-40 animate-pulse rounded-xl border bg-card" />)}</div> : (
          <div className="grid gap-3 xl:grid-cols-2">
            {visible.map((agent) => {
              const lifecycle = agent.lifecycle ?? "active";
              const modes = agent.interaction_modes ?? ["chat"];
              return <Link href={`/agents/definitions/${agent.id}`} key={agent.id} className="group rounded-xl border border-border bg-gradient-to-br from-card to-card/65 p-5 transition hover:border-primary/45 hover:shadow-[0_12px_36px_rgba(0,0,0,.2)]">
                <div className="flex items-start justify-between gap-3"><div><h3 className="font-semibold group-hover:text-primary">{agent.name}</h3><p className="mt-1 line-clamp-2 text-sm text-muted-foreground">{agent.description}</p></div><Badge className={stateTone(lifecycle)}>{lifecycle}</Badge></div>
                <div className="mt-5 grid grid-cols-3 gap-2 text-xs"><div className="rounded-lg bg-background/45 p-2"><span className="block text-muted-foreground">{t("Release")}</span><span className="font-mono">{agent.latest_release_id?.slice(0, 8) ?? t("none")}</span></div><div className="rounded-lg bg-background/45 p-2"><span className="block text-muted-foreground">{t("Skills")}</span>{agent.skill_paths?.length ?? 0}</div><div className="rounded-lg bg-background/45 p-2"><span className="block text-muted-foreground">{t("Tools")}</span>{agent.allowed_tools?.length ?? 0}</div></div>
                <div className="mt-4 flex items-center gap-3 text-xs text-muted-foreground">{modes.includes("chat") ? <span className="flex items-center gap-1"><MessageSquare className="h-3 w-3" />{t("Chat")}</span> : <span>{t("Task mode")}</span>}<span className="flex items-center gap-1"><GitPullRequest className="h-3 w-3" />{agent.source_revision?.slice(0, 8) ?? t("not synchronized")}</span>{lifecycle === "archived" && <Archive className="h-3 w-3" />}</div>
              </Link>;
            })}
            {!visible.length && <div className="col-span-full rounded-xl border border-dashed p-10 text-center text-sm text-muted-foreground"><Plus className="mx-auto mb-3 h-5 w-5" />{t("No definitions match this view.")}</div>}
          </div>
        )}
        <InstanceManager />
      </div>
    </PageShell>
  );
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import type { Translator } from "@/lib/i18n/messages";
import { stateLabel } from "@/lib/i18n/states";
import { useLocale } from "@/components/locale-provider";
import { useQuery } from "@tanstack/react-query";
import { RefreshCw } from "lucide-react";
import Link from "next/link";
import { Suspense, useEffect, useState } from "react";
import { TraceExplorer } from "./TraceExplorer";
import { useRouter, useSearchParams } from "next/navigation";
import { AgentSurfaceNav, MetricValue, TinyChart } from "./AgentSurfaceNav";
import { InstanceStatus } from "./InstanceStatus";
import { PageShell } from "@/components/PageShell";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Select } from "@/components/ui/select";

import { agentsApi, type AgentInstance } from "@/lib/agents-api";

function currentActivity(instance: AgentInstance, t: Translator): string {
  if (instance.failure && !instance.active_run) return instance.failure.summary;
  if (instance.status === "needs_attention") return t("Needs attention; inspect task details");
  if (instance.status === "sleeping") return t("Awaiting an eligible event");
  if (instance.status === "queued" && instance.pending_wake_deadline) return t("Wake pending");
  if (instance.status === "idle") return t("Available for follow-up");
  if (instance.active_run) {
    const activity = instance.last_activity;
    if (activity?.run_id === instance.active_run.id) {
      return activity.summary ?? activity.name;
    }
    return instance.current_prompt ?? t("Task {p1}", { p1: stateLabel(instance.active_run.status, t) });
  }
  return t(instance.status === "stopping" ? "Stopping agent" : "Preparing agent");
}

export function MonitoringWorkspace() {
  const { t, intlLocale } = useLocale();
  const router = useRouter();
  const filters = useSearchParams();
  const agentFilter = filters.get("agent_id") ?? "";
  const instanceFilter = filters.get("agent_instance_id") ?? "";
  const [search, setSearch] = useState("");
  const [grouped, setGrouped] = useState(false);
  const [offset, setOffset] = useState(0);
  useEffect(() => setOffset(0), [agentFilter, instanceFilter]);
  const query = useQuery({
    queryKey: ["agent-instances", "fleet", search, offset, agentFilter, instanceFilter],
    queryFn: async () => {
      if (instanceFilter) {
        const { instance } = await agentsApi.monitoringInstance(instanceFilter);
        const items = !agentFilter || instance.agent_id === agentFilter ? [instance] : [];
        return { items, total: items.length, limit: 50, offset: 0 };
      }
      return agentsApi.monitoringInstances(new URLSearchParams({ live_only: "true", search, limit: "50", offset: String(offset), ...(agentFilter ? { agent_id: agentFilter } : {}) }).toString());
    },
    refetchInterval: 15000,
  });
  const items = query.data?.items ?? [];
  const total = query.data?.total ?? 0;
  const groups = new Map<string, AgentInstance[]>();
  for (const instance of items) { const key = grouped ? instance.swarm_name ?? "Ungrouped" : "Live agents"; groups.set(key, [...(groups.get(key) ?? []), instance]); }
  return <PageShell eyebrow={t("Live operations")} title={t("Agent monitoring")} description={t("Every live agent, including idle agents available for follow-up work. Select an agent to inspect its state and history.")} actions={<Button size="sm" variant="outline" onClick={() => void query.refetch()} disabled={query.isFetching}><RefreshCw className="h-3.5 w-3.5" />{t("Refresh")}</Button>}>
    <div className="space-y-5"><AgentSurfaceNav active="monitoring" />
      {query.error && <p role="alert" className="rounded-lg border border-destructive/40 p-3 text-sm text-destructive">{query.error instanceof Error ? query.error.message : t("Agents unavailable.")}</p>}
      <div className="flex flex-wrap items-end gap-3"><label className="flex-1 space-y-1 text-xs">{t("Search agents")}<Input maxLength={256} value={search} placeholder={t("Name, definition, collection, or swarm")} onChange={(e) => { setSearch(e.target.value); setOffset(0); }} /></label><label className="space-y-1 text-xs">{t("Group by")}<Select value={grouped ? "swarm" : "none"} onChange={(e) => setGrouped(e.target.value === "swarm")}><option value="none">{t("None")}</option><option value="swarm">{t("Swarm")}</option></Select></label><p className="pb-2 text-sm text-muted-foreground">{total}{" " + t("live agents")}</p></div>
      {Array.from(groups, ([name, agents]) => <section key={name} className="space-y-3"><h2 className="font-semibold">{name} <span className="text-xs text-muted-foreground">{agents.length}</span></h2><div className="overflow-x-auto rounded-xl border"><table className="w-full min-w-[900px] text-left text-xs"><thead className="bg-muted/45 text-muted-foreground"><tr>{(["Agent / definition", "Collections", "Status", "Current activity", "CPU / RAM", "GPU", "Freshness"] as const).map((label) => <th key={label} className="px-3 py-3 font-medium">{label === "CPU / RAM" || label === "GPU" ? label : t(label)}</th>)}</tr></thead><tbody className="divide-y divide-border">{agents.map((instance) => { const sample = instance.resources.sample; const href = `/agents/monitoring/${instance.id}`; return <tr key={instance.id} data-testid={`agent-row-${instance.id}`} onClick={() => router.push(href)} className="cursor-pointer bg-card/60 hover:bg-accent/25"><td className="px-3 py-4"><Link aria-label={t("View history for {p1}", { p1: instance.name })} className="font-medium text-primary focus-visible:ring-2 focus-visible:ring-primary" href={href} onClick={(e) => e.stopPropagation()}>{instance.name}</Link><p className="mt-1 text-muted-foreground">{instance.definition_name} · {instance.id.slice(0, 8)}</p>{!grouped && <p className="mt-1 text-muted-foreground">{instance.swarm_name ?? t("Ungrouped")}</p>}</td><td className="max-w-48 px-3 py-4"><p>{instance.collections.join(", ")}</p><p className="mt-1 text-muted-foreground">{instance.project_id}</p></td><td className="px-3 py-4"><InstanceStatus status={instance.status} />{instance.failure && <p className="mt-2 font-medium text-destructive">{instance.failure.run_id ? t("Latest task failed") : t("Agent needs attention")}</p>}</td><td className="max-w-56 px-3 py-4"><p className="line-clamp-2">{currentActivity(instance, t)}</p>{instance.last_run && <p className="mt-1 text-muted-foreground">{t("Last task: {p1}", { p1: stateLabel(instance.last_run.status, t) })}</p>}</td><td className="px-3 py-4"><MetricValue value={sample?.cpu_cores} suffix=" cores" /><p className="mt-1 text-muted-foreground"><MetricValue value={sample?.rss_bytes == null ? null : sample.rss_bytes / 1073741824} suffix=" GiB" /></p></td><td className="px-3 py-4"><MetricValue value={sample?.gpu_utilization_percent} suffix="%" /><p className="mt-1 text-muted-foreground"><MetricValue value={sample?.gpu_memory_bytes == null ? null : sample.gpu_memory_bytes / 1073741824} suffix=" GiB" /></p></td><td className="px-3 py-4 text-muted-foreground">{instance.resources.available && instance.resources.sampled_at ? t("Sample {p1}", { p1: new Date(instance.resources.sampled_at).toLocaleTimeString(intlLocale) }) : t("Unavailable · {p1}", { p1: instance.resources.reason ?? "not sampled" })}</td></tr>; })}</tbody></table></div></section>)}
      {query.isPending && <p role="status" className="text-sm text-muted-foreground">{t("Loading live agents…")}</p>}
      {!items.length && !query.isPending && <p className="rounded-xl border border-dashed p-10 text-center text-sm text-muted-foreground">{t("No live agents match this view.")}</p>}
      <div className="flex items-center gap-3 text-xs"><Button variant="outline" disabled={!offset} onClick={() => setOffset(Math.max(0, offset - 50))}>{t("Previous")}</Button><span>{total ? t("{p1}–{p2} of {p3}", { p1: offset + 1, p2: Math.min(offset + 50, total), p3: total }) : t("0 agents")}</span><Button variant="outline" disabled={offset + 50 >= total} onClick={() => setOffset(offset + 50)}>{t("Next")}</Button></div>
      <Suspense fallback={<p>{t("Loading execution history…")}</p>}><TraceExplorer /></Suspense>
    </div></PageShell>;
}
export { TinyChart };

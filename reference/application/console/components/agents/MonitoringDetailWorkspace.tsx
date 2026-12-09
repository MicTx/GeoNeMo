// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";
import { message, type LocalMessage } from "@/lib/i18n/messages";
import { stateLabel } from "@/lib/i18n/states";
import { useLocale } from "@/components/locale-provider";
import Link from "next/link";
import { Suspense } from "react";
import { TraceExplorer } from "./TraceExplorer";
import { useCallback, useEffect, useMemo, useState } from "react";
import { RefreshCw } from "lucide-react";
import { AgentSurfaceNav, MetricValue, TinyChart } from "./AgentSurfaceNav";
import { ExecutionMonitor } from "./ExecutionMonitor";
import { WakeControls } from "./WakeControls";
import { AgentFailureNotice } from "./AgentFailureNotice";
import { InstanceStatus } from "./InstanceStatus";
import { PageShell } from "@/components/PageShell";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { agentsApi, type InstanceMonitoringDetail, type InstanceMonitoringHistory } from "@/lib/agents-api";

export function MonitoringDetailWorkspace({ agentId }: { agentId: string }) {
  const { t, text: localText, intlLocale } = useLocale();
  const [detail, setDetail] = useState<InstanceMonitoringDetail | null>(null);
  const [history, setHistory] = useState<InstanceMonitoringHistory | null>(null);
  const [offset, setOffset] = useState(0);
  const [error, setError] = useState<string | null | LocalMessage>(null);
  const load = useCallback(async () => { try { const [next, past] = await Promise.all([agentsApi.monitoringInstance(agentId), agentsApi.monitoringHistory(agentId, offset)]); setDetail(next); setHistory(past); setError(null); } catch (cause) { setError(cause instanceof Error ? cause.message : message("History unavailable.")); } }, [agentId, offset]);
  useEffect(() => { void load(); const timer = setInterval(() => void load(), 15000); return () => clearInterval(timer); }, [load]);
  const instance = detail?.instance;
  const series = useMemo(() => ({ cpu: detail?.resource_history.map((s) => s.cpu_cores) ?? [], ram: detail?.resource_history.map((s) => s.rss_bytes == null ? null : s.rss_bytes / 1073741824) ?? [], gpu: detail?.resource_history.map((s) => s.gpu_utilization_percent) ?? [], gpuMemory: detail?.resource_history.map((s) => s.gpu_memory_bytes == null ? null : s.gpu_memory_bytes / 1073741824) ?? [] }), [detail]);
  const config = instance?.specialization ?? {};
  return <PageShell eyebrow={t("Agent details")} title={instance?.name ?? t("Agent details")} description={t("Current state, captured configuration, and durable past work.")} actions={<><Link href="/agents/monitoring" className="text-xs text-muted-foreground">{t("Fleet")}</Link><Button size="sm" variant="outline" onClick={() => void load()}><RefreshCw className="h-3.5 w-3.5" />{t("Refresh")}</Button></>}><div className="space-y-5"><AgentSurfaceNav active="monitoring" />
    {error && <p role="alert" className="rounded-lg border border-destructive/40 p-3 text-sm text-destructive">{localText(error)}</p>}
    {instance?.failure && <AgentFailureNotice failure={instance.failure} instanceId={instance.id} deploymentId={instance.deployment_id} current />}
    {instance && <Card><CardHeader><CardTitle>{t("Current state")}</CardTitle></CardHeader><CardContent className="space-y-3 text-sm"><InstanceStatus status={instance.status} /><p>{instance.definition_name} · {instance.project_id} · {instance.collections.join(", ")}{instance.datasets?.length ? t("· Datasets: {p1}", { p1: instance.datasets.join(", ") }) : ""}</p><p className="text-muted-foreground">{t("Swarm:") + " "}{instance.swarm_name ?? t("Ungrouped")}{" " + t("· Lifetime:") + " "}{instance.ttl_seconds == null ? t("Unlimited") : t("{p1} hours", { p1: instance.ttl_seconds / 3600 })}</p><p className="break-all font-mono text-xs">{t("{p1} · Snapshot {p2}", { p1: instance.id, p2: instance.definition_digest })}</p>{instance.error && <p className="text-destructive">{instance.error}</p>}<p>{instance.active_run ? t("Current task {p1}: {p2}", { p1: instance.active_run.id, p2: stateLabel(instance.active_run.status, t) }) : t("No active task")}</p>{instance.current_prompt && <p className="whitespace-pre-wrap">{instance.current_prompt}</p>}<Link className="text-xs text-primary" href={`/agents/definitions/${instance.agent_id}#instances`}>{t("Manage this agent in Definitions →")}</Link></CardContent></Card>}
    {instance && <WakeControls instance={instance} reload={load} />}
    {instance?.execution_contract && <ExecutionMonitor instanceId={instance.id} canControl={instance.can_control && !["stopped", "expired", "failed"].includes(instance.status)} />}
    {instance && <Card>
      <CardHeader><CardTitle>{t("Captured instructions and settings")}</CardTitle></CardHeader>
      <CardContent className="space-y-4 text-sm">
        {([
          ["Description", config.description],
          ["System instructions", config.system_instructions],
          ["Task instructions", config.task_instructions],
          ["Initial task prompt", instance.initial_prompt],
        ] as const).map(([label, value]) => <div key={label}>
          <h3 className="text-xs font-medium text-muted-foreground">{t(label)}</h3>
          <p className="mt-1 whitespace-pre-wrap">{String(value ?? "") || t("None")}</p>
        </div>)}
        <dl className="grid gap-3 sm:grid-cols-2">{([
          ["model_id", "Model ID"], ["temperature", "Temperature"], ["skills", "Skills"],
          ["allowed_tools", "Allowed tools"], ["timeout_seconds", "Timeout seconds"],
          ["max_turns", "Maximum turns"], ["interaction_modes", "Interaction modes"],
        ] as const).map(([key, label]) => {
          const value = config[key];
          return <div key={key}>
            <dt className="text-xs text-muted-foreground">{t(label)}</dt>
            <dd className="mt-1 break-words">{Array.isArray(value) ? value.join(", ") || t("None") : value == null ? t("Unavailable") : String(value)}</dd>
          </div>;
        })}</dl>
      </CardContent>
    </Card>}
    <Suspense fallback={<p>{t("Loading execution history…")}</p>}><TraceExplorer instanceId={agentId} /></Suspense>
    <section className="space-y-3"><h2 className="font-semibold">{t("Past work")}</h2>{history?.items.map(({ run, prompt, output, failure }) => <article key={run.id} className="rounded-xl border bg-card p-4 text-sm"><div className="flex flex-wrap items-center gap-3"><span className="rounded-full border px-2 py-1 text-xs">{stateLabel(run.status, t)}</span><time className="text-xs text-muted-foreground">{new Date(run.completed_at ?? run.started_at ?? run.created_at).toLocaleString(intlLocale)}</time><span className="ml-auto font-mono text-xs text-muted-foreground">{run.id.slice(0, 8)}</span></div><details className="mt-3" open><summary className="cursor-pointer text-xs font-medium">{t("Task prompt")}</summary><p className="mt-2 whitespace-pre-wrap">{prompt ?? t("Unavailable")}</p></details>{output && <div className="mt-3"><h3 className="text-xs font-medium text-muted-foreground">{t("Output")}</h3><p className="mt-2 whitespace-pre-wrap">{output}</p></div>}{failure && instance ? <div className="mt-3"><AgentFailureNotice failure={failure} instanceId={instance.id} deploymentId={run.deployment_id} /></div> : run.error && <p className="mt-3 text-destructive">{run.error}</p>}{run.trace_url && <a className="mt-3 block text-xs text-primary" href={run.trace_url} target="_blank" rel="noreferrer">{t("Open trace")}</a>}</article>)}{!history?.items.length && <p className="rounded-xl border border-dashed p-8 text-sm text-muted-foreground">{t("No work recorded yet.")}</p>}<div className="flex items-center gap-3 text-xs"><Button variant="outline" disabled={!offset} onClick={() => setOffset(Math.max(0, offset - 25))}>{t("Previous work")}</Button><span>{history?.total ?? 0}{" " + t("tasks")}</span><Button variant="outline" disabled={offset + 25 >= (history?.total ?? 0)} onClick={() => setOffset(offset + 25)}>{t("Next work")}</Button></div></section>
    <section className="space-y-3"><h2 className="font-semibold">{t("Recent observable activity")}</h2>{detail?.activities.map((activity) => <article key={activity.id} className="rounded-xl border bg-card p-3 text-sm"><div className="flex justify-between"><span>{activity.kind} · {activity.name}</span><span className="text-xs text-muted-foreground">{stateLabel(activity.status, t)}</span></div><p className="mt-2 text-muted-foreground">{activity.summary ?? t("No summary reported")}</p><p className="mt-2 text-xs text-muted-foreground"><MetricValue value={activity.input_tokens} suffix={" " + t("input tokens")} /> · <MetricValue value={activity.output_tokens} suffix={" " + t("output tokens")} /></p></article>)}{!detail?.activities.length && <p className="text-sm text-muted-foreground">{t("Observable activity unavailable.")}</p>}</section>
    <section className="space-y-3">
      <h2 className="font-semibold">{t("Seven-day compute history")}</h2>
      <p className="text-xs text-muted-foreground">{instance?.resources.available ? t("Latest resource sample available") : t("Unavailable · {p1}", { p1: instance?.resources.reason ?? t("not sampled") })}</p>
      <div className="grid gap-3 lg:grid-cols-2">{([
        ["CPU allocation", series.cpu], ["Resident memory (GiB)", series.ram],
        ["GPU utilization (%)", series.gpu], ["GPU memory (GiB)", series.gpuMemory],
      ] as const).map(([label, values]) => <Card key={label}>
        <CardHeader><CardTitle>{t(label)}</CardTitle></CardHeader>
        <CardContent><TinyChart label={t(label)} values={values} /></CardContent>
      </Card>)}</div>
    </section>
  </div></PageShell>;
}

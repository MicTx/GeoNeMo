// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import { useLocale } from "@/components/locale-provider";
import { useQuery } from "@tanstack/react-query";
import Link from "next/link";
import { usePathname, useRouter, useSearchParams } from "next/navigation";
import { agentsApi } from "@/lib/agents-api";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Select } from "@/components/ui/select";

const scopeKeys = ["agent_id", "agent_instance_id", "conversation_id", "workflow_execution_id"] as const;

export function TraceExplorer({ instanceId }: { instanceId?: string }) {
  const { t, intlLocale } = useLocale();
  const params = useSearchParams();
  const pathname = usePathname();
  const router = useRouter();
  const scope = new URLSearchParams();
  for (const key of scopeKeys) { const value = params.get(key); if (value) scope.set(key, value); }
  if (instanceId) scope.set("agent_instance_id", instanceId);
  const offset = Math.max(0, Number(params.get("trace_offset")) || 0);
  scope.set("limit", "25"); scope.set("offset", String(offset));
  const filter = scope.toString();
  const runs = useQuery({ queryKey: ["agent-traces", filter], queryFn: () => agentsApi.listTraces(filter), refetchInterval: 15000 });
  const definitions = useQuery({ queryKey: ["agent-definitions", "trace-filters"], queryFn: agentsApi.listDefinitions });
  const selectedRun = params.get("trace_run") ?? "";
  const relatedOffset = Math.max(0, Number(params.get("related_offset")) || 0);
  const related = useQuery({ queryKey: ["agent-trace-relations", selectedRun, relatedOffset], queryFn: () => agentsApi.traceRelations(selectedRun, relatedOffset), enabled: Boolean(selectedRun) });
  function select(key: string, value: string) {
    const next = new URLSearchParams(params.toString());
    if (value) next.set(key, value); else next.delete(key);
    if (key !== "trace_offset" && key !== "related_offset") next.delete("trace_offset");
    if (key !== "related_offset") next.delete("related_offset");
    router.replace(`${pathname}?${next}`, { scroll: false });
  }
  const names = new Map(definitions.data?.items.map((agent) => [agent.id, agent.name]));
  return <section className="space-y-3" aria-label={t("Agent execution history")}>
    <h2 className="font-semibold">{t("Conversations and executions")}</h2>
    <p className="text-sm text-muted-foreground">{t("Durable history remains available when Phoenix is unavailable. Select shared work to follow executions across agents.")}</p>
    <div className="flex flex-wrap gap-3 text-xs">
      <label>{t("Agent definition")}<Select value={params.get("agent_id") ?? ""} onChange={(event) => select("agent_id", event.target.value)}><option value="">{t("All definitions")}</option>{definitions.data?.items.map((agent) => <option key={agent.id} value={agent.id}>{agent.name}</option>)}</Select></label>
      {!instanceId && <label>{t("Instance ID")}<Input maxLength={128} value={params.get("agent_instance_id") ?? ""} onChange={(event) => select("agent_instance_id", event.target.value)} /></label>}
      <label>{t("Conversation ID")}<Input maxLength={128} value={params.get("conversation_id") ?? ""} onChange={(event) => select("conversation_id", event.target.value)} /></label>
      <label>{t("Shared work ID")}<Input maxLength={128} value={params.get("workflow_execution_id") ?? ""} onChange={(event) => select("workflow_execution_id", event.target.value)} /></label>
    </div>
    {runs.error && <p role="alert" className="text-sm text-destructive">{t("Execution history unavailable:") + " "}{runs.error instanceof Error ? runs.error.message : t("request failed")}</p>}
    {runs.isPending && <p role="status">{t("Loading execution history…")}</p>}
    <div className="overflow-x-auto rounded-xl border"><table className="w-full text-left text-xs"><thead><tr>{(["Definition / instance", "Conversation", "Execution", "Shared work", "Trace"] as const).map((label) => <th key={label} className="p-3">{t(label)}</th>)}</tr></thead><tbody>{runs.data?.items.map((run) => <tr key={run.run_id} className="border-t"><td className="p-3">{run.context ? <><button className="text-primary" onClick={() => select("agent_id", run.context!.agent_id)}>{names.get(run.context.agent_id) ?? run.context.agent_id}</button>{run.context.agent_instance_id && <Link className="mt-1 block text-primary" href={`/agents/monitoring/${encodeURIComponent(run.context.agent_instance_id)}`}>{run.context.agent_instance_id}</Link>}<p className="text-muted-foreground">{t("Release {p1}", { p1: run.context.release_id })}</p></> : t("Historical identity unknown")}</td><td className="p-3">{run.context && <button className="text-primary" onClick={() => select("conversation_id", run.context!.conversation_id)}>{run.context.conversation_id}</button>}</td><td className="p-3"><button className="text-primary" onClick={() => select("trace_run", run.run_id)}>{run.run_id}</button><p>{run.status} · {new Date(run.created_at).toLocaleString(intlLocale)}</p></td><td className="p-3">{Array.from(new Set((run.relations ?? []).map((relation) => relation.workflow_execution_id).filter((id): id is string => Boolean(id)))).map((id) => <Link key={id} className="block text-primary" href={`/agents/monitoring?workflow_execution_id=${encodeURIComponent(id)}`}>{id}</Link>)}</td><td className="p-3">{run.phoenix_url ? <a className="text-primary" href={run.phoenix_url} target="_blank" rel="noreferrer">{t("Open in Phoenix")}</a> : t("Unavailable")}{run.phoenix_project_url && <a className="mt-1 block text-primary" href={run.phoenix_project_url} target="_blank" rel="noreferrer">{t("Phoenix project")}</a>}{run.phoenix_filter && <details className="mt-1"><summary>{t("Phoenix filter")}</summary><code className="block whitespace-pre-wrap">{run.phoenix_filter}</code><button className="text-primary" onClick={() => void navigator.clipboard.writeText(run.phoenix_filter!)}>{t("Copy filter")}</button></details>}</td></tr>)}</tbody></table></div>
    {!runs.isPending && runs.data?.total === 0 && <p className="text-sm text-muted-foreground">{t("No executions in this scope.")}</p>}
    <div className="flex items-center gap-3 text-xs"><Button variant="outline" disabled={!offset} onClick={() => select("trace_offset", String(Math.max(0, offset - 25)))}>{t("Previous executions")}</Button><span>{runs.data?.total ?? 0}{" " + t("executions in selected scope")}</span><Button variant="outline" disabled={offset + 25 >= (runs.data?.total ?? 0)} onClick={() => select("trace_offset", String(offset + 25))}>{t("Next executions")}</Button></div>
    {selectedRun && <div className="rounded-xl border p-4 text-sm"><div className="flex items-center justify-between"><h3>{t("Related executions for") + " "}{selectedRun}</h3><Button variant="outline" onClick={() => select("trace_run", "")}>{t("Close relations")}</Button></div>{related.error && <p role="alert">{t("Related execution history unavailable.")}</p>}{related.data && <><p>{t("{p1} related executions across participating agents", { p1: related.data.total })}</p>{related.data.run?.phoenix_session_url && <a className="block text-primary" href={related.data.run.phoenix_session_url} target="_blank" rel="noreferrer">{t("Open conversation in Phoenix")}</a>}{related.data.related_runs.map((run) => <p key={run.run_id}>{run.context?.agent_id && (names.get(run.context.agent_id) ?? run.context.agent_id)} · <button className="text-primary" onClick={() => select("trace_run", run.run_id)}>{run.run_id}</button> · {run.status}</p>)}<div className="mt-3 flex gap-3"><Button variant="outline" disabled={!relatedOffset} onClick={() => select("related_offset", String(Math.max(0, relatedOffset - 25)))}>{t("Previous related executions")}</Button><Button variant="outline" disabled={relatedOffset + 25 >= related.data.total} onClick={() => select("related_offset", String(relatedOffset + 25))}>{t("Next related executions")}</Button></div></>}</div>}
  </section>;
}

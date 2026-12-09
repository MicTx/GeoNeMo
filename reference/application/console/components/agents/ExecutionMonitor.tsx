// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import { message, type LocalMessage } from "@/lib/i18n/messages";
import { useLocale } from "@/components/locale-provider";
import { useCallback, useEffect, useState } from "react";
import { agentsApi } from "@/lib/agents-api";
import { usePageAvailable } from "@/components/capability-gate";
import type { components } from "@/lib/generated/schema";
import { Button } from "@/components/ui/button";

type TaskPage = components["schemas"]["TaskPage"];

export function ExecutionMonitor({ instanceId, canControl }: { instanceId: string; canControl: boolean }) {
  const { t, text: localText } = useLocale();
  // Task outputs are console paths, such as a plugin's report; link only those the deployment serves.
  const pageAvailable = usePageAvailable();
  const [page, setPage] = useState<TaskPage | null>(null);
  const [error, setError] = useState<string | null | LocalMessage>(null);
  const [offset, setOffset] = useState(0);
  const [busy, setBusy] = useState(false);
  const reload = useCallback(async () => {
    try { setPage(await agentsApi.executionTasks(instanceId, offset)); setError(null); }
    catch (cause) { setError(cause instanceof Error ? cause.message : message("Task state is unavailable.")); }
  }, [instanceId, offset]);
  useEffect(() => { void reload(); const timer = setInterval(() => void reload(), 15000); return () => clearInterval(timer); }, [reload]);
  async function control(action: "pause" | "resume" | "retry" | "stop") {
    setBusy(true);
    try { if (action === "stop") await agentsApi.stopInstance(instanceId); else await agentsApi.controlExecution(instanceId, action); await reload(); }
    catch (cause) { setError(cause instanceof Error ? cause.message : message("Execution control failed.")); }
    finally { setBusy(false); }
  }
  return <section aria-label={t("Agent execution")} className="space-y-3 rounded-lg border p-4 text-sm">
    <h2 className="font-semibold">{t("Agent execution")}{page?.paused ? t("· paused") : ""}</h2>
    {error && <p role="alert" className="text-destructive">{localText(error)}</p>}
    {canControl && <div className="flex gap-2"><Button disabled={busy} variant="outline" onClick={() => void control(page?.paused ? "resume" : "pause")}>{page?.paused ? t("Resume") : t("Pause")}</Button><Button disabled={busy} variant="outline" onClick={() => void control("retry")}>{t("Retry failed tasks")}</Button><Button disabled={busy} variant="outline" onClick={() => void control("stop")}>{t("Stop agent")}</Button></div>}
    {page?.items.map(task => <article key={task.id} className="space-y-1 border-t pt-2"><p>{task.key} · {task.status.replaceAll("_", " ")}</p>{task.reason && <p>{task.reason.replaceAll("_", " ")}</p>}{task.status === "waiting" && <p>{t("Waiting for") + " "}{(task.dependencies ?? []).map(dep => dep.kind).join(", ")}</p>}{(task.outputs ?? []).map(output => pageAvailable(output.path) ? <a key={output.path} href={output.path} className="mr-3 underline">{output.label}</a> : <span key={output.path} className="mr-3">{output.label}</span>)}<p className="text-xs text-muted-foreground">{t("{p1} attempts · {p2} operation receipts", { p1: task.attempts, p2: (task.receipts ?? []).length })}</p></article>)}
    {page && <div className="flex gap-2"><Button variant="outline" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - 50))}>{t("Previous")}</Button><span>{t("{p1} tasks", { p1: page.total })}</span><Button variant="outline" disabled={offset + 50 >= page.total} onClick={() => setOffset(offset + 50)}>{t("Next")}</Button></div>}
  </section>;
}

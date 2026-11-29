// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import { useCallback, useEffect, useState } from "react";
import { agentsApi } from "@/lib/agents-api";
import { usePageAvailable } from "@/components/capability-gate";
import type { components } from "@/lib/generated/schema";
import { Button } from "@/components/ui/button";

type TaskPage = components["schemas"]["TaskPage"];

export function ExecutionMonitor({ instanceId, canControl }: { instanceId: string; canControl: boolean }) {
  // Task outputs are console paths, such as a plugin's report; link only those the deployment serves.
  const pageAvailable = usePageAvailable();
  const [page, setPage] = useState<TaskPage | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [offset, setOffset] = useState(0);
  const [busy, setBusy] = useState(false);
  const reload = useCallback(async () => {
    try { setPage(await agentsApi.executionTasks(instanceId, offset)); setError(null); }
    catch (cause) { setError(cause instanceof Error ? cause.message : "Task state is unavailable."); }
  }, [instanceId, offset]);
  useEffect(() => { void reload(); const timer = setInterval(() => void reload(), 15000); return () => clearInterval(timer); }, [reload]);
  async function control(action: "pause" | "resume" | "retry" | "stop") {
    setBusy(true);
    try { if (action === "stop") await agentsApi.stopInstance(instanceId); else await agentsApi.controlExecution(instanceId, action); await reload(); }
    catch (cause) { setError(cause instanceof Error ? cause.message : "Execution control failed."); }
    finally { setBusy(false); }
  }
  return <section aria-label="Agent execution" className="space-y-3 rounded-lg border p-4 text-sm">
    <h2 className="font-semibold">Agent execution{page?.paused ? " · paused" : ""}</h2>
    {error && <p role="alert" className="text-destructive">{error}</p>}
    {canControl && <div className="flex gap-2"><Button disabled={busy} variant="outline" onClick={() => void control(page?.paused ? "resume" : "pause")}>{page?.paused ? "Resume" : "Pause"}</Button><Button disabled={busy} variant="outline" onClick={() => void control("retry")}>Retry failed tasks</Button><Button disabled={busy} variant="outline" onClick={() => void control("stop")}>Stop agent</Button></div>}
    {page?.items.map(task => <article key={task.id} className="space-y-1 border-t pt-2"><p>{task.key} · {task.status.replaceAll("_", " ")}</p>{task.reason && <p>{task.reason.replaceAll("_", " ")}</p>}{task.status === "waiting" && <p>Waiting for {(task.dependencies ?? []).map(dep => dep.kind).join(", ")}</p>}{(task.outputs ?? []).map(output => pageAvailable(output.path) ? <a key={output.path} href={output.path} className="mr-3 underline">{output.label}</a> : <span key={output.path} className="mr-3">{output.label}</span>)}<p className="text-xs text-muted-foreground">{task.attempts} attempts · {(task.receipts ?? []).length} operation receipts</p></article>)}
    {page && <div className="flex gap-2"><Button variant="outline" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - 50))}>Previous</Button><span>{page.total} tasks</span><Button variant="outline" disabled={offset + 50 >= page.total} onClick={() => setOffset(offset + 50)}>Next</Button></div>}
  </section>;
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";
import { useRef, useState } from "react";
import { agentsApi, type AgentInstance, type WakePolicy, type WakeHistory } from "@/lib/agents-api";
import { newRequestId } from "@/lib/request-id";
import { Button } from "@/components/ui/button";

export function WakeControls({ instance, reload }: { instance: AgentInstance; reload: () => Promise<void> }) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [history, setHistory] = useState<WakeHistory | null>(null);
  const [offset, setOffset] = useState(0);
  const retryKey = useRef<string | null>(null);
  const policy = instance.wake_policy;
  const live = !["failed", "stopping", "stopped", "expired", "starting"].includes(instance.status);
  const canRead = Array.isArray(instance.specialization.allowed_tools) && instance.specialization.allowed_tools.includes("gkb_read");
  if (!instance.event_wakes_available && !policy) return null;
  async function act(action: () => Promise<unknown>) {
    setBusy(true); setError(null);
    try { await action(); await reload(); }
    catch (cause) { setError(cause instanceof Error ? cause.message : "Wake request failed."); }
    finally { setBusy(false); }
  }
  function change(next: Partial<WakePolicy>) {
    return act(() => agentsApi.setWakePolicy(instance.id, { catalog_changes: false, gkb_project_changes: false, debounce_seconds: 60, ...policy, ...next }));
  }
  async function loadHistory(next: number) {
    try { setHistory(await agentsApi.wakeHistory(instance.id, next)); setOffset(next); }
    catch (cause) { setError(cause instanceof Error ? cause.message : "Wake history unavailable."); }
  }
  return <section className="mt-3 space-y-2 text-xs" aria-label="Agent wake controls">
    <p>Enabled triggers: {[policy?.catalog_changes && "catalog changes", policy?.gkb_project_changes && "GKB project changes", policy?.wake_at && "one-time timer", policy?.interval_seconds && `every ${policy.interval_seconds} seconds`].filter(Boolean).join(", ") || "None"}</p>
    {instance.sleeping_since && <p>Sleeping since {new Date(instance.sleeping_since).toLocaleString()} · awaiting eligible work</p>}
    {instance.pending_wake_deadline && <p>Wake pending · eligible after {new Date(instance.pending_wake_deadline).toLocaleString()}</p>}
    {instance.last_wake_outcome && <p>Last wake: {instance.last_wake_outcome}</p>}
    {instance.sleep_reason === "operator_action_required" && <p>Review failed work before waking this agent.</p>}
    {error && <p role="alert" className="text-destructive">{error}</p>}
    {instance.can_control && live && instance.event_wakes_available && <div className="flex flex-wrap items-center gap-3">
      <label><input type="checkbox" checked={policy?.catalog_changes ?? false} disabled={busy} onChange={(e) => void change({ catalog_changes: e.target.checked })} /> Catalog changes</label>
      <label title={canRead ? undefined : "Requires the agent's existing GKB read capability"}><input type="checkbox" checked={policy?.gkb_project_changes ?? false} disabled={busy || !canRead} onChange={(e) => void change({ gkb_project_changes: e.target.checked })} /> GKB project changes</label>
      <label>Debounce (seconds) <input aria-label="Debounce seconds" className="w-20 rounded border bg-background p-1" type="number" min={1} max={3600} defaultValue={policy?.debounce_seconds ?? 60} disabled={busy} onBlur={(e) => { const seconds = Number(e.target.value); if (Number.isInteger(seconds) && seconds >= 1 && seconds <= 3600 && seconds !== (policy?.debounce_seconds ?? 60)) void change({ debounce_seconds: seconds }); }} /></label>
      <label>Wake at <input aria-label="Wake at" type="datetime-local" disabled={busy} defaultValue={policy?.wake_at ? (() => { const date = new Date(policy.wake_at); return new Date(date.getTime() - date.getTimezoneOffset() * 60000).toISOString().slice(0, 16); })() : ""} onBlur={e => { const value = e.target.value ? new Date(e.target.value).toISOString() : null; if (value !== (policy?.wake_at ?? null)) void change({ wake_at: value }); }} /></label>
      <label>Repeat every (seconds) <input aria-label="Repeat every seconds" type="number" min={60} max={31536000} disabled={busy} defaultValue={policy?.interval_seconds ?? ""} onBlur={e => { const value = e.target.value ? Number(e.target.value) : null; if ((value === null || Number.isInteger(value) && value >= 60 && value <= 31536000) && value !== (policy?.interval_seconds ?? null)) void change({ interval_seconds: value }); }} /></label>
      <Button variant="outline" disabled={busy} onClick={() => { retryKey.current ??= newRequestId(); const key = retryKey.current; void act(async () => { await agentsApi.wakeInstance(instance.id, key); retryKey.current = null; }); }}>Wake now</Button>
    </div>}
    <details onToggle={(e) => { if (e.currentTarget.open) void loadHistory(offset); }}><summary className="cursor-pointer">Wake history</summary>
      {history?.items.map((wake) => <p key={wake.id} className="mt-2">{new Date(wake.created_at ?? wake.deadline).toLocaleString()} · {wake.cause} · {wake.outcome} · {(wake.event_ids ?? []).length} source events {wake.execution_id && <span className="font-mono">· execution {wake.execution_id.slice(0, 8)}</span>}</p>)}
      {history && <div className="mt-2 flex gap-2"><Button variant="outline" disabled={!offset} onClick={() => void loadHistory(Math.max(0, offset - 25))}>Previous wakes</Button><span>{history.total} wakes</span><Button variant="outline" disabled={offset + 25 >= history.total} onClick={() => void loadHistory(offset + 25)}>Next wakes</Button></div>}
    </details>
  </section>;
}

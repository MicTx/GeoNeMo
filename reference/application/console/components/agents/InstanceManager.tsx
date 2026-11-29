// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";
import Link from "next/link";
import { newRequestId } from "@/lib/request-id";
import { useCallback, useEffect, useRef, useState } from "react";
import { WakeControls } from "./WakeControls";
import { InstanceStatus } from "./InstanceStatus";
import { PageLink } from "@/components/capability-gate";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Textarea } from "@/components/ui/textarea";
import { agentsApi, type AgentInstance } from "@/lib/agents-api";

function InstanceControls({ instance, reload }: { instance: AgentInstance; reload: () => Promise<void> }) {
  const [prompt, setPrompt] = useState("");
  const [name, setName] = useState(instance.name);
  const [swarm, setSwarm] = useState(instance.swarm_name ?? "");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const retry = useRef<{ prompt: string; key: string } | null>(null);
  const owned = instance.can_control === true;
  const live = !["failed", "stopped", "expired"].includes(instance.status);
  async function act(action: () => Promise<unknown>, message: string) {
    setBusy(true); setError(null); setNotice(null);
    try { await action(); setNotice(message); await reload(); }
    catch (cause) { setError(cause instanceof Error ? cause.message : "Request failed."); }
    finally { setBusy(false); }
  }
  return <article className="rounded-xl border bg-card p-4" aria-label={`Manage ${instance.name}`}>
    <div className="flex flex-wrap items-center gap-3"><PageLink className="font-medium text-primary" href={`/agents/monitoring/${instance.id}`} fallback={<span className="font-medium">{instance.name}</span>}>{instance.name}</PageLink><InstanceStatus status={instance.status} /><span className="ml-auto font-mono text-xs text-muted-foreground">{instance.id.slice(0, 8)}</span></div>
    <p className="mt-2 text-xs text-muted-foreground">{instance.definition_name} · {instance.project_id} · {instance.collections.join(", ")}{instance.datasets?.length ? ` · Datasets: ${instance.datasets.join(", ")}` : ""} · {instance.ttl_seconds == null ? "Lifetime: Unlimited" : `Lifetime: ${instance.ttl_seconds / 3600} hours`}</p>
    <WakeControls instance={instance} reload={reload} />
    {(instance.error || error) && <p role="alert" className="mt-2 text-sm text-destructive">{error ?? instance.error}</p>}
    {!owned && <p className="mt-3 text-xs text-muted-foreground">Execution is controlled by its owner. History remains shared.</p>}
    {notice && <p role="status" className="mt-2 text-sm">{notice}</p>}
    {owned && <details className="mt-3"><summary className="cursor-pointer text-xs">Name and swarm</summary><form className="mt-3 flex flex-wrap gap-2" onSubmit={(e) => { e.preventDefault(); void act(() => agentsApi.updateInstance(instance.id, { name, swarm_name: swarm || null }), "Organization updated."); }}><label className="text-xs">Display name<Input required maxLength={128} value={name} onChange={(e) => setName(e.target.value)} /></label><label className="text-xs">Swarm (optional)<Input maxLength={128} value={swarm} onChange={(e) => setSwarm(e.target.value)} /></label><Button variant="outline" disabled={busy || !name.trim()}>Save organization</Button></form></details>}
    {owned && live && <div className="mt-3 flex flex-wrap items-start gap-3">
      {["idle", "queued", "working", "sleeping", "paused", "needs_attention"].includes(instance.status) && <form className="flex-1 space-y-2" onSubmit={(e) => { e.preventDefault(); if (retry.current?.prompt !== prompt) retry.current = { prompt, key: newRequestId() }; const key = retry.current.key; void act(async () => { await agentsApi.submitInstanceTask(instance.id, prompt, key); setPrompt(""); retry.current = null; }, "Follow-up queued."); }}><label className="block text-xs">Follow-up task for {instance.name}<Textarea required maxLength={100000} value={prompt} onChange={(e) => setPrompt(e.target.value)} /></label><Button disabled={busy || !prompt.trim()}>Submit follow-up</Button></form>}
      {instance.conversation_id && Array.isArray(instance.specialization.interaction_modes) && instance.specialization.interaction_modes.includes("chat") && <Link className="text-xs text-primary" href={`/agents/chat/${instance.conversation_id}`}>Open chat</Link>}
      <Button variant="outline" disabled={busy || instance.status === "stopping"} onClick={() => void act(() => agentsApi.stopInstance(instance.id), "Stop requested.")}>Stop</Button>
    </div>}
  </article>;
}

export function InstanceManager({ agentId, revision = 0 }: { agentId?: string; revision?: number }) {
  const [instances, setInstances] = useState<AgentInstance[]>([]);
  const [offset, setOffset] = useState(0);
  const [total, setTotal] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const load = useCallback(async () => {
    try { const page = await agentsApi.listInstances(new URLSearchParams({ ...(agentId ? { agent_id: agentId } : {}), offset: String(offset), limit: "25" }).toString()); setInstances(page.items); setTotal(page.total); setError(null); }
    catch (cause) { setError(cause instanceof Error ? cause.message : "Agents unavailable."); }
  }, [agentId, offset]);
  useEffect(() => { void load(); const timer = setInterval(() => void load(), 15000); return () => clearInterval(timer); }, [load, revision]);
  return <section id="instances" className="space-y-3"><h2 className="font-semibold">Launched agents</h2><p className="text-xs text-muted-foreground">Each agent retains its own configuration, session, and past work.</p>{error && <p role="alert" className="text-sm text-destructive">{error}<Button variant="ghost" onClick={() => void load()}>Retry agents</Button></p>}{instances.map((instance) => <InstanceControls key={instance.id} instance={instance} reload={load} />)}{!instances.length && !error && <p className="text-sm text-muted-foreground">No agents launched.</p>}<div className="flex items-center gap-3 text-xs"><Button variant="outline" disabled={!offset} onClick={() => setOffset(Math.max(0, offset - 25))}>Previous agents</Button><span>{total} agents</span><Button variant="outline" disabled={offset + 25 >= total} onClick={() => setOffset(offset + 25)}>Next agents</Button></div></section>;
}

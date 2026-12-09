// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import { message, type LocalMessage } from "@/lib/i18n/messages";
import { useLocale } from "@/components/locale-provider";
import { useCallback, useEffect, useRef, useState } from "react";
import { PageLink } from "@/components/capability-gate";
import { gpuApi, type GpuDevice, type GpuRequest, type GpuStatus } from "@/lib/gpu-api";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";

function gib(value: number | null | undefined) {
  return value == null ? "—" : `${(value / 1073741824).toFixed(1)} GiB`;
}

function RequestActivity({ request }: { request: GpuRequest }) {
  const { t, intlLocale } = useLocale();
  const [show, setShow] = useState(false);
  const [detail, setDetail] = useState<string | null>(null);
  const meta = request.metadata ?? {};
  const text = (key: string) => typeof meta[key] === "string" ? meta[key] as string : null;
  const agent = text("agent_id");
  const run = text("run_id");
  const job = text("job_id");
  const corpus = text("corpus_id");
  const isEmbedding = text("kind") === "embedding" && Boolean(corpus);
  async function inspect() {
    setShow(!show);
    if (show || detail) return;
    try {
      if (isEmbedding && job && corpus) {
        const value = await gpuApi.embeddingJob(corpus, job);
        setDetail(`${value.state} · ${value.stage} · ${value.artifact_ids?.length ?? 0} retained fingerprints`);
      } else if (run) {
        const value = await gpuApi.toolRun(run, text("project_id") ?? "default");
        setDetail(`${value.status} · ${value.phase} · ${value.source.collection} / ${value.source.record_id}`);
      }
    } catch {
      setDetail("Run details are unavailable for this identity or project.");
    }
  }
  return <div className="flex flex-wrap items-center gap-2 text-xs">
    <span className="font-medium">{text("tool") ?? text("model") ?? text("kind") ?? t("GPU work")}</span>
    {text("model") && text("tool") && <span>{text("model")}</span>}
    {agent && <PageLink className="text-primary underline" href={`/agents/monitoring/${encodeURIComponent(agent)}`} fallback={<span>{t("Agent {p1}", { p1: agent.slice(0, 8) })}</span>}>{t("Agent {p1}", { p1: agent.slice(0, 8) })}</PageLink>}
    {run && <button className="text-primary underline" onClick={() => void inspect()} aria-expanded={show}>{t("Tool run {p1}", { p1: run.slice(0, 8) })}</button>}
    {job && isEmbedding && <button className="text-primary underline" onClick={() => void inspect()} aria-expanded={show}>{t("Embedding job {p1}", { p1: job.slice(0, 8) })}</button>}
    <span className="text-muted-foreground">{new Date(request.started_at * 1000).toLocaleString(intlLocale)} · {request.finished_at == null ? t("Admitted") : `${request.outcome ?? "Finished"} ${new Date(request.finished_at * 1000).toLocaleString(intlLocale)}`}</span>
    {show && <p className="w-full rounded border p-2">{detail ?? t("Loading run details…")}</p>}
  </div>;
}

function DeviceDetails({ gpu, history }: { gpu: GpuDevice; history: GpuRequest[] }) {
  const { t } = useLocale();
  return <details className="mt-2 text-xs">
    <summary className="cursor-pointer text-primary">{t("Activity and device details")}</summary>
    <p className="mt-2 break-all text-muted-foreground">{gpu.uuid}</p>
    <p className="mt-1">{gpu.reserved ? t("Reserved for Clay") : t("General GPU pool")} · {gpu.present ? t("Detected") : t("Device unavailable")}</p>
    <p className="my-2 font-medium">{t("Current requests")}</p>
    <div className="space-y-2">{gpu.requests?.length ? gpu.requests.map((request) => <RequestActivity key={request.id} request={request} />) : <p className="text-muted-foreground">{t("No admitted requests observed.")}</p>}</div>
    <p className="mb-2 mt-4 font-medium">{t("Recent activity")}</p>
    <div className="max-h-64 space-y-2 overflow-y-auto">{history.length ? history.map((request) => <RequestActivity key={request.id} request={request} />) : <p className="text-muted-foreground">{t("No recorded activity yet.")}</p>}</div>
  </details>;
}

export function GpuPanel() {
  const { t, text: localText, intlLocale } = useLocale();
  const [status, setStatus] = useState<GpuStatus | null>(null);
  const [error, setError] = useState<string | null | LocalMessage>(null);
  const [pending, setPending] = useState<string | null>(null);
  const [live, setLive] = useState(false);
  const [now, setNow] = useState(Date.now());
  const generation = useRef(0);
  const mounted = useRef(true);
  const refresh = useCallback(async () => {
    const request = ++generation.current;
    try {
      const next = await gpuApi.status();
      if (!mounted.current || request !== generation.current) return;
      setStatus(next);
      setLive(true);
      setNow(Date.now());
      setError(null);
    } catch (cause) {
      if (!mounted.current || request !== generation.current) return;
      setLive(false);
      setError(cause instanceof Error ? cause.message : message("GPU status unavailable"));
    }
  }, []);

  useEffect(() => {
    mounted.current = true;
    void refresh();
    const poll = () => {
      setNow(Date.now());
      if (document.visibilityState !== "hidden") void refresh();
    };
    const timer = window.setInterval(poll, 5000);
    document.addEventListener("visibilitychange", poll);
    return () => {
      mounted.current = false;
      generation.current += 1;
      window.clearInterval(timer);
      document.removeEventListener("visibilitychange", poll);
    };
  }, [refresh]);

  async function toggle(gpu: GpuDevice) {
    if (!status || pending) return;
    setPending(gpu.uuid);
    generation.current += 1;
    try {
      const receipt = await gpuApi.setEnabled(gpu.uuid, !gpu.enabled, status.revision);
      if (receipt.applied_revision !== receipt.revision) throw new Error("GPU policy is awaiting enforcement");
      await refresh();
    } catch (cause) {
      setLive(false);
      setError(cause instanceof Error ? cause.message : message("GPU policy update failed; refresh status"));
    } finally {
      setPending(null);
    }
  }

  const fresh = live && status != null && now - status.observed_at * 1000 < 15000;
  return <Card>
    <CardHeader className="flex flex-row items-center justify-between gap-3">
      <div><CardTitle>{t("GPUs")}</CardTitle><p className="mt-1 text-xs text-muted-foreground">{t("Production switches stop new work. Running work finishes; loaded models may retain memory.")}</p></div>
      <Button variant="outline" size="sm" onClick={() => void refresh()} disabled={pending != null}>{t("Refresh GPUs")}</Button>
    </CardHeader>
    <CardContent>
      {error && <p role="status" className="mb-3 text-sm text-amber-600">{localText(error)}{t(". Controls are unavailable until live status returns.")}</p>}
      {!status ? <p className="text-sm text-muted-foreground">{error ? t("GPU status unavailable.") : t("Loading GPU status…")}</p> : <>
        <p className="mb-3 text-xs text-muted-foreground">{t("{p1} in launch pool · {p2} enabled · {p3} draining ·", { p1: status.gpus.filter((gpu) => gpu.selected).length, p2: status.gpus.filter((gpu) => gpu.enabled).length, p3: status.gpus.filter((gpu) => gpu.state === "draining").length }) + " "}{fresh ? t("Live") : t("Stale")} · {new Date(status.observed_at * 1000).toLocaleTimeString(intlLocale)}</p>
        {status.gpus.length === 0 && <p className="text-sm">{t("No GPUs detected or selected.")}</p>}
        <div className="overflow-x-auto"><table className="w-full min-w-[760px] text-left text-xs"><thead className="border-b text-muted-foreground"><tr>{(["Device / pool", "New work", "Utilization / VRAM", "Current allocation", "Control"] as const).map((label) => <th key={label} className="p-2 font-medium">{t(label)}</th>)}</tr></thead><tbody className="divide-y">{status.gpus.map((gpu) => {
          const sampled = fresh && gpu.sampled_at != null && now - gpu.sampled_at * 1000 < 15000;
          return <tr key={gpu.uuid} className="align-top">
            <td className="p-2"><p className="font-medium">{gpu.index == null ? t("Unavailable GPU") : t("GPU {p1}", { p1: gpu.index })} · {gpu.model}</p><p className="mt-1 text-muted-foreground">{gpu.selected ? t("Launch pool") : t("Outside launch pool")}{gpu.reserved ? " · Clay" : ""}</p><DeviceDetails gpu={gpu} history={(status.history ?? []).filter((request) => request.uuid === gpu.uuid).slice(0, 30)} /></td>
            <td className="p-2"><p>{gpu.state === "draining" ? t("Draining — no new work") : gpu.enabled ? t("Enabled") : t("Disabled")}</p><p className="mt-1 text-muted-foreground">{gpu.requests?.length ?? 0}{" " + t("admitted") + " "}{(gpu.requests?.length ?? 0) === 1 ? t("request") : t("requests")}</p></td>
            <td className="p-2"><p>{sampled && gpu.utilization_percent != null ? `${Math.round(gpu.utilization_percent)}%` : "—"}</p><p className="mt-1">{gib(sampled ? gpu.memory_used_bytes : null)} / {gib(gpu.memory_total_bytes)}</p><p className="mt-1 text-muted-foreground">{sampled && gpu.temperature_celsius != null ? `${Math.round(gpu.temperature_celsius)}°C` : t("Measurements unavailable")}</p></td>
            <td className="max-w-64 p-2">{gpu.owners?.length ? gpu.owners.map((owner) => <p className="mb-1 break-words" key={owner.id}>{owner.kind === "external" ? t("External ·") + " " : ""}{owner.model ?? owner.name}</p>) : <p className="text-muted-foreground">{sampled && (gpu.memory_used_bytes ?? 0) > 0 ? t("Unattributed usage") : t("No allocation observed")}</p>}</td>
            <td className="p-2"><button type="button" role="switch" aria-label={t("Allow new work on GPU {p1}", { p1: gpu.index ?? gpu.uuid })} aria-checked={gpu.enabled} disabled={!fresh || !status.can_manage || !gpu.selected || !gpu.present || pending != null} onClick={() => void toggle(gpu)} className="rounded-md border px-3 py-1.5 font-medium disabled:cursor-not-allowed disabled:opacity-50">{pending === gpu.uuid ? t("Applying…") : gpu.enabled ? t("On") : t("Off")}</button></td>
          </tr>;
        })}</tbody></table></div>
        {!status.can_manage && <p className="mt-3 text-xs text-muted-foreground">{t("GPU policy changes require an authorized operator.")}</p>}
        <p className="mt-3 text-xs text-muted-foreground">{t("External activity is observed separately. GPU measurements describe the entire device; request activity does not imply exclusive use.")}</p>
      </>}
    </CardContent>
  </Card>;
}

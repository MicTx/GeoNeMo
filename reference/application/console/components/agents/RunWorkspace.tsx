// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import { useLocale } from "@/components/locale-provider";
import Link from "next/link";
import { useEffect, useMemo, useRef, useState } from "react";
import { ExternalLink, RefreshCw, Square } from "lucide-react";
import { PageShell } from "@/components/PageShell";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import {
  agentsApi,
  type AgentMessage,
  type AgentRun,
  type AgentRunEvent,
  type ConversationDetail,
} from "@/lib/agents-api";

const ACTIVE = new Set(["queued", "running"]);

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : "The run service request failed.";
}

function formatTime(value: string | null | undefined, intlLocale: string): string {
  if (!value) return "—";
  const date = new Date(value);
  return Number.isNaN(date.valueOf()) ? value : date.toLocaleString(intlLocale);
}

function safeTraceUrl(value: string | null | undefined): string | null {
  if (!value) return null;
  try {
    const url = new URL(value);
    return ["http:", "https:"].includes(url.protocol) && !url.username && !url.password
      ? url.toString()
      : null;
  } catch {
    return null;
  }
}

function statusClass(status: string): string {
  if (status === "succeeded") return "border-primary/50 bg-primary/10 text-primary";
  if (status === "failed") return "border-destructive/50 bg-destructive/10 text-destructive";
  if (ACTIVE.has(status)) return "border-yellow-400/50 bg-yellow-400/10 text-yellow-300";
  return "";
}

function messageById(messages: AgentMessage[], id: string | null): AgentMessage | null {
  return id ? messages.find((message) => message.id === id) ?? null : null;
}

export function RunWorkspace({ runId }: { runId: string }) {
  const { t, intlLocale } = useLocale();
  const [run, setRun] = useState<AgentRun | null>(null);
  const [detail, setDetail] = useState<ConversationDetail | null>(null);
  const [events, setEvents] = useState<AgentRunEvent[]>([]);
  const [loading, setLoading] = useState(true);
  const [cancelling, setCancelling] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [refreshGeneration, setRefreshGeneration] = useState(0);
  const cursor = useRef(0);

  useEffect(() => {
    cursor.current = 0;
    setRun(null);
    setDetail(null);
    setEvents([]);
    setLoading(true);
    setError(null);
  }, [runId]);

  useEffect(() => {
    let active = true;
    let timer: ReturnType<typeof setTimeout> | undefined;

    async function poll() {
      try {
        const [nextRun, nextEvents] = await Promise.all([
          agentsApi.getRun(runId),
          agentsApi.runEvents(runId, cursor.current),
        ]);
        if (!active) return;
        setRun(nextRun);
        if (nextEvents.length) {
          cursor.current = Math.max(cursor.current, ...nextEvents.map((event) => event.sequence));
          setEvents((current) => {
            const seen = new Set(current.map((event) => event.sequence));
            return [...current, ...nextEvents.filter((event) => !seen.has(event.sequence))]
              .sort((left, right) => left.sequence - right.sequence);
          });
        }
        const nextDetail = await agentsApi.getConversation(nextRun.conversation_id);
        if (!active) return;
        setDetail(nextDetail);
        setError(null);
        setLoading(false);
        if (ACTIVE.has(nextRun.status)) timer = setTimeout(poll, 1_000);
      } catch (pollError) {
        if (!active) return;
        setError(errorMessage(pollError));
        setLoading(false);
        timer = setTimeout(poll, 3_000);
      }
    }

    void poll();
    return () => {
      active = false;
      if (timer) clearTimeout(timer);
    };
  }, [refreshGeneration, runId]);

  const input = useMemo(() => messageById(detail?.messages ?? [], run?.input_message_id ?? null), [detail, run]);
  const output = useMemo(() => messageById(detail?.messages ?? [], run?.output_message_id ?? null), [detail, run]);
  const traceUrl = safeTraceUrl(run?.trace_url);

  async function cancel() {
    if (!run || !ACTIVE.has(run.status)) return;
    setCancelling(true);
    setError(null);
    try {
      setRun(await agentsApi.cancelRun(run.id));
      setRefreshGeneration((value) => value + 1);
    } catch (cancelError) {
      setError(errorMessage(cancelError));
    } finally {
      setCancelling(false);
    }
  }

  return (
    <PageShell
      eyebrow={t("Durable agent run")}
      title={t("Run {p1}", { p1: runId })}
      description={t("Run status, conversation messages, ordered lifecycle events, and trace identity persist independently from the browser session.")}
      actions={<>{detail && <Link className="text-sm text-muted-foreground hover:text-foreground" href={`/agents/${detail.conversation.agent_id}`}>{t("Back to agent")}</Link>}<Button variant="outline" size="sm" onClick={() => setRefreshGeneration((value) => value + 1)}><RefreshCw className="h-3.5 w-3.5" />{t("Refresh")}</Button>{run && ACTIVE.has(run.status) && <Button variant="destructive" size="sm" disabled={cancelling} onClick={() => void cancel()}><Square className="h-3.5 w-3.5" />{cancelling ? t("Cancelling…") : t("Cancel run")}</Button>}</>}
    >
      <div className="space-y-4">
        {error && <div role="alert" className="rounded-md border border-destructive/50 bg-destructive/10 p-3 text-sm text-destructive">{error}</div>}
        {loading && !run ? <p className="text-sm text-muted-foreground">{t("Loading run…")}</p> : run && <>
          <Card>
            <CardHeader className="flex-row items-start justify-between gap-3"><div><CardTitle>{t("Execution")}</CardTitle><p className="mt-1 font-mono text-xs text-muted-foreground">{t("Deployment {p1}", { p1: run.deployment_id })}</p></div><Badge className={statusClass(run.status)}>{run.status}</Badge></CardHeader>
            <CardContent>
              <dl className="grid gap-3 text-xs sm:grid-cols-2 lg:grid-cols-4">
                <div><dt className="text-muted-foreground">{t("Queued")}</dt><dd className="mt-1">{formatTime(run.created_at, intlLocale)}</dd></div>
                <div><dt className="text-muted-foreground">{t("Started")}</dt><dd className="mt-1">{formatTime(run.started_at, intlLocale)}</dd></div>
                <div><dt className="text-muted-foreground">{t("Completed")}</dt><dd className="mt-1">{formatTime(run.completed_at, intlLocale)}</dd></div>
                <div><dt className="text-muted-foreground">{t("Platform session")}</dt><dd className="mt-1 font-mono">{run.platform_session_id ?? t("pending")}</dd></div>
                <div className="sm:col-span-2"><dt className="text-muted-foreground">{t("Trace ID")}</dt><dd className="mt-1 break-all font-mono">{run.trace_id ?? t("pending")}</dd></div>
                <div className="sm:col-span-2"><dt className="text-muted-foreground">{t("Conversation")}</dt><dd className="mt-1 break-all font-mono">{run.conversation_id}</dd></div>
              </dl>
              {traceUrl && <a href={traceUrl} target="_blank" rel="noreferrer" className="mt-4 inline-flex items-center gap-1 text-sm font-medium text-primary hover:underline">{t("Open trace in Phoenix") + " "}<ExternalLink className="h-3.5 w-3.5" /></a>}
              {run.error && <p className="mt-4 rounded-md border border-destructive/50 bg-destructive/10 p-3 text-sm text-destructive">{run.error}</p>}
            </CardContent>
          </Card>

          <div className="grid gap-4 xl:grid-cols-2">
            <Card><CardHeader><CardTitle>{t("Input")}</CardTitle></CardHeader><CardContent><div className="min-h-28 whitespace-pre-wrap rounded-md border border-border bg-background/30 p-3 text-sm">{input?.content ?? t("Input message {p1} is not available yet.", { p1: run.input_message_id })}</div></CardContent></Card>
            <Card><CardHeader><CardTitle>{t("Output")}</CardTitle></CardHeader><CardContent><div className="min-h-28 whitespace-pre-wrap rounded-md border border-border bg-background/30 p-3 text-sm">{output?.content ?? (ACTIVE.has(run.status) ? t("Waiting for the agent…") : t("No output message was recorded."))}</div></CardContent></Card>
          </div>

          <Card>
            <CardHeader><CardTitle>{t("Ordered run events")}</CardTitle><p className="text-sm text-muted-foreground">{t("The Console resumes from the last persisted sequence; refreshing does not lose execution history.")}</p></CardHeader>
            <CardContent>
              <ol className="space-y-2">{events.map((event) => <li key={event.sequence} className="grid gap-2 rounded-md border border-border p-3 text-xs sm:grid-cols-[3rem_12rem_1fr_auto]"><span className="font-mono text-muted-foreground">#{event.sequence}</span><strong>{event.event}</strong><pre className="overflow-x-auto whitespace-pre-wrap break-all font-mono text-muted-foreground">{JSON.stringify(event.data, null, 2)}</pre><time className="text-muted-foreground">{formatTime(event.created_at, intlLocale)}</time></li>)}</ol>
              {events.length === 0 && <p className="text-sm text-muted-foreground">{t("No lifecycle events have been recorded yet.")}</p>}
            </CardContent>
          </Card>
        </>}
      </div>
    </PageShell>
  );
}

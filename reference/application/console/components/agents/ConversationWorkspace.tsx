// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import { message, type LocalMessage } from "@/lib/i18n/messages";
import { useLocale } from "@/components/locale-provider";
import {
  ActionBarPrimitive,
  AssistantRuntimeProvider,
  AuiIf,
  ComposerPrimitive,
  ErrorPrimitive,
  ExportedMessageRepository,
  MessagePrimitive,
  ThreadPrimitive,
  useMessagePartText,
  type ToolCallMessagePartProps,
} from "@assistant-ui/react";
import { fromAgUiMessages, useAgUiRuntime } from "@assistant-ui/react-ag-ui";
import { Activity, Copy, Paperclip, Send, Square, X } from "lucide-react";
import Link from "next/link";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { AgentSurfaceNav } from "./AgentSurfaceNav";
import { PageShell } from "@/components/PageShell";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Select } from "@/components/ui/select";
import {
  agentsApi,
  type ConversationDetail,
  type ConversationSession,
  type MessageReference,
} from "@/lib/agents-api";
import { conversationMessagesToAgUi, GeoNemoHttpAgent } from "@/lib/geonemo-ag-ui";

function MarkdownText() {
  const part = useMessagePartText();
  return <div className="prose prose-sm prose-invert max-w-none break-words"><ReactMarkdown remarkPlugins={[remarkGfm]}>{part.text}</ReactMarkdown></div>;
}

function CopyAction() {
  const { t } = useLocale();
  return <ActionBarPrimitive.Root className="mt-2 flex opacity-60 transition-opacity hover:opacity-100 focus-within:opacity-100"><ActionBarPrimitive.Copy aria-label={t("Copy message")} className="rounded p-1 hover:bg-white/10"><Copy className="h-3.5 w-3.5" /></ActionBarPrimitive.Copy></ActionBarPrimitive.Root>;
}

function MessageError() {
  const { t } = useLocale();
  return <MessagePrimitive.Error><ErrorPrimitive.Root className="mt-3 rounded-lg border border-destructive/40 bg-destructive/10 p-3 text-sm text-destructive"><ErrorPrimitive.Message>{t("The agent could not complete this response. Check the execution activity or try again.")}</ErrorPrimitive.Message></ErrorPrimitive.Root></MessagePrimitive.Error>;
}

const parts = { Text: MarkdownText };

function UserMessage() {
  return <MessagePrimitive.Root className="ml-auto w-fit max-w-[85%] rounded-2xl rounded-br-sm bg-primary px-4 py-3 text-primary-foreground"><MessagePrimitive.Parts components={parts} /><MessageError /><CopyAction /></MessagePrimitive.Root>;
}

function ToolActivity({ toolName, status }: ToolCallMessagePartProps) {
  return <div className="my-2 rounded-lg border bg-background/60 p-3 text-xs"><div className="flex items-center justify-between gap-3"><span className="flex items-center gap-2 font-medium"><Activity className="h-3.5 w-3.5 text-primary" />{toolName}</span><Badge>{status.type}</Badge></div></div>;
}

function AssistantMessage() {
  return <MessagePrimitive.Root className="mr-auto w-full max-w-[92%] border-l-2 border-primary/70 pl-4"><MessagePrimitive.Parts components={{ ...parts, tools: { Fallback: ToolActivity } }} /><MessageError /><CopyAction /></MessagePrimitive.Root>;
}

const messageComponents = { UserMessage, AssistantMessage };

function AssistantThread({ closed, references, removeReference, cancelRun }: { closed: boolean; references: readonly MessageReference[]; removeReference: (index: number) => void; cancelRun: () => void }) {
  const { t } = useLocale();
  return <ThreadPrimitive.Root className="flex min-h-0 flex-1 flex-col overflow-hidden rounded-xl border bg-card">
    <ThreadPrimitive.Viewport className="flex min-h-0 flex-1 flex-col overflow-y-auto p-4 sm:p-6">
      <ThreadPrimitive.Empty><div className="flex min-h-[26rem] flex-1 items-center justify-center text-center text-sm text-muted-foreground">{t("Send a message to begin.")}<br />{t("References are validated against this conversation's scope.")}</div></ThreadPrimitive.Empty>
      <ThreadPrimitive.Messages components={messageComponents} />
      <ThreadPrimitive.ViewportFooter className="sticky bottom-0 mt-auto pt-6">
        <ComposerPrimitive.Root className="rounded-xl border bg-background/95 p-3 shadow-lg backdrop-blur">
          {references.length > 0 && <div className="mb-2 flex flex-wrap gap-1">{references.map((reference, index) => <button type="button" key={`${reference.type}-${reference.id}-${index}`} onClick={() => removeReference(index)}><Badge className="gap-1"><Paperclip className="h-3 w-3" />{reference.id}<X className="h-3 w-3" /></Badge></button>)}</div>}
          <div className="flex items-end gap-2">
            <ComposerPrimitive.Input aria-label={t("Message")} className="max-h-40 min-h-12 flex-1 resize-none bg-transparent px-1 py-2 text-sm outline-none placeholder:text-muted-foreground" placeholder={closed ? t("Conversation closed") : t("Message the agent…")} disabled={closed} submitMode="enter" />
            <AuiIf condition={(state) => !state.thread.isRunning}><ComposerPrimitive.Send asChild><Button aria-label={t("Send message")} size="icon" disabled={closed}><Send className="h-4 w-4" /></Button></ComposerPrimitive.Send></AuiIf>
            <AuiIf condition={(state) => state.thread.isRunning}><ComposerPrimitive.Cancel asChild><Button aria-label={t("Cancel run")} size="icon" variant="destructive" onClick={cancelRun}><Square className="h-4 w-4" /></Button></ComposerPrimitive.Cancel></AuiIf>
          </div>
        </ComposerPrimitive.Root>
      </ThreadPrimitive.ViewportFooter>
    </ThreadPrimitive.Viewport>
  </ThreadPrimitive.Root>;
}

export function ConversationWorkspace({ conversationId }: { conversationId: string }) {
  const { t, text: localText } = useLocale();
  const [detail, setDetail] = useState<ConversationDetail | null>(null);
  const [session, setSession] = useState<ConversationSession | null>(null);
  const [references, setReferences] = useState<MessageReference[]>([]);
  const [referenceType, setReferenceType] = useState<MessageReference["type"]>("catalog_record");
  const [referenceId, setReferenceId] = useState("");
  const [collection, setCollection] = useState("");
  const [error, setError] = useState<string | null | LocalMessage>(null);
  const referencesRef = useRef(references);
  referencesRef.current = references;

  const loadShell = useCallback(async () => {
    try {
      const [nextDetail, nextSession] = await Promise.all([agentsApi.getConversation(conversationId), agentsApi.getConversationSession(conversationId)]);
      setDetail(nextDetail);
      setSession(nextSession);
      setError(null);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : message("Conversation is unavailable."));
    }
  }, [conversationId]);

  useEffect(() => { void loadShell(); }, [loadShell]);

  const agent = useMemo(() => new GeoNemoHttpAgent({
    conversationId,
    references: () => referencesRef.current,
    onRunStart: () => setError(null),
    onRunFinished: () => {
      setReferences([]);
      void loadShell();
    },
  }), [conversationId, loadShell]);

  const history = useMemo(() => ({
    async load() {
      const conversation = await agentsApi.getConversation(conversationId);
      return ExportedMessageRepository.fromArray(fromAgUiMessages(conversationMessagesToAgUi(conversation.messages), { showThinking: false }));
    },
    async append() {
      // The GeoNeMo AG-UI endpoint persists both sides of the turn durably.
    },
  }), [conversationId]);

  const runtime = useAgUiRuntime({
    agent,
    showThinking: false,
    adapters: { history },
    onError: () => setError(message("The agent could not complete the run. Inspect execution activity or try again.")),
  });

  function addReference() {
    const id = referenceId.trim();
    if (!id) return;
    if (id.includes("://") || id.startsWith("/") || id.includes("\\") || id.split("/").includes("..")) {
      setError(message("References must be existing catalog record or GKB artifact identifiers, not URLs or host paths."));
      return;
    }
    setError(null);
    setReferences((current) => [...current, { type: referenceType, id, collection: referenceType === "catalog_record" ? collection.trim() || null : null }]);
    setReferenceId("");
  }

  async function close() {
    try {
      await agentsApi.closeConversation(conversationId);
      await loadShell();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : message("Conversation could not be closed."));
    }
  }

  const closed = session?.status === "closed" || session?.status === "closing";
  return <PageShell eyebrow={t("Interactive agent")} title={detail?.conversation.title ?? t("Conversation")} description={detail ? `${detail.conversation.project_id} · ${detail.conversation.agent_id}` : t("Loading durable transcript…")} actions={<><Link href="/agents/chat" className="text-xs text-muted-foreground">{t("All conversations")}</Link>{!closed && <Button size="sm" variant="outline" onClick={() => void close()}><X className="h-3.5 w-3.5" />{t("Close")}</Button>}</>}>
    <div className="flex min-h-full flex-col gap-4"><AgentSurfaceNav active="chat" />{error && <div role="alert" className="rounded-lg border border-destructive/40 bg-destructive/10 p-3 text-sm text-destructive">{localText(error)}</div>}
      <AssistantRuntimeProvider runtime={runtime}><div className="grid min-h-[34rem] flex-1 gap-4 xl:grid-cols-[minmax(0,1fr)_20rem]"><AssistantThread closed={closed} references={references} removeReference={(index) => setReferences((current) => current.filter((_, itemIndex) => itemIndex !== index))} cancelRun={() => { void agent.cancelDurableRun(); }} />
        <aside className="space-y-3"><details className="rounded-xl border bg-card p-4" open><summary className="flex cursor-pointer list-none items-center gap-2 text-sm font-semibold"><Paperclip className="h-4 w-4" />{t("Add scoped reference")}</summary><div className="mt-3 space-y-2"><Select aria-label={t("Reference type")} value={referenceType} onChange={(event) => setReferenceType(event.target.value as MessageReference["type"])}><option value="catalog_record">{t("Catalog record")}</option><option value="gkb_artifact">{t("GKB artifact")}</option></Select>{referenceType === "catalog_record" && <Input aria-label={t("Collection")} placeholder={t("Collection")} value={collection} onChange={(event) => setCollection(event.target.value)} />}<Input aria-label={t("Reference ID")} placeholder={t("Existing record or artifact ID")} value={referenceId} onChange={(event) => setReferenceId(event.target.value)} /><Button type="button" size="sm" variant="outline" onClick={addReference} disabled={!referenceId.trim()}>{t("Attach")}</Button><p className="text-[10px] text-muted-foreground">{t("Arbitrary URLs, host paths, and uploads are not accepted.")}</p></div></details>
          <details className="rounded-xl border bg-card p-4" open><summary className="flex cursor-pointer list-none items-center gap-2 text-sm font-semibold"><Activity className="h-4 w-4" />{t("Execution activity")}</summary><p className="mt-3 text-xs text-muted-foreground">{t("Observable tool activity appears inline when an agent provides it over AG-UI. Hidden reasoning and provider payloads are never shown.")}</p></details>
        </aside></div></AssistantRuntimeProvider>
    </div></PageShell>;
}

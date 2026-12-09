// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import { useLocale } from "@/components/locale-provider";
import { useState } from "react";
import { AlertTriangle, Copy } from "lucide-react";
import { Button } from "@/components/ui/button";
import type { AgentFailure } from "@/lib/agents-api";

export function AgentFailureNotice({ failure, instanceId, deploymentId, current = false }: {
  failure: AgentFailure;
  instanceId: string;
  deploymentId: string;
  current?: boolean;
}) {
  const { t, intlLocale } = useLocale();
  const [copyStatus, setCopyStatus] = useState("");
  const diagnostics = [
    `Reason: ${failure.summary}`,
    `Stage: ${failure.stage}`,
    `Code: ${failure.code}`,
    `Agent: ${instanceId}`,
    `Deployment: ${deploymentId}`,
    ...(failure.run_id ? [`Run: ${failure.run_id}`] : []),
    ...(failure.trace_id ? [`Trace: ${failure.trace_id}`] : []),
    ...(failure.occurred_at ? [`Time: ${failure.occurred_at}`] : []),
  ].join("\n");

  async function copyDiagnostics() {
    try {
      await navigator.clipboard.writeText(diagnostics);
      setCopyStatus("Diagnostics copied.");
    } catch {
      setCopyStatus("Copy unavailable. Select and copy the diagnostic details below.");
    }
  }

  return <section role={current ? "alert" : undefined} aria-label={t("Failure explanation")} className="space-y-3 rounded-xl border border-destructive/40 bg-destructive/5 p-4 text-sm">
    <div className="flex items-center gap-2 font-semibold text-destructive"><AlertTriangle aria-hidden="true" className="h-4 w-4" />{current ? t("Agent needs attention") : t("Task failure")}</div>
    <p className="font-medium">{failure.summary}</p>
    <p><span className="font-medium">{t("Next step:") + " "}</span>{failure.recovery}</p>
    <p className="text-xs text-muted-foreground">{t("Failed stage: {p1}", { p1: failure.stage })}{failure.occurred_at && <> · <time dateTime={failure.occurred_at}>{new Date(failure.occurred_at).toLocaleString(intlLocale)}</time></>}</p>
    <Button type="button" variant="outline" size="sm" onClick={() => void copyDiagnostics()}><Copy aria-hidden="true" className="h-3.5 w-3.5" />{t("Copy diagnostics")}</Button>
    {copyStatus && <p role="status" className="text-xs">{copyStatus}</p>}
    <details><summary className="cursor-pointer text-xs font-medium">{t("Diagnostic details")}</summary><pre className="mt-2 whitespace-pre-wrap break-all text-xs text-muted-foreground">{diagnostics}</pre></details>
  </section>;
}

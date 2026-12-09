// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import { message, type LocalMessage } from "@/lib/i18n/messages";
import { useLocale } from "@/components/locale-provider";
import { useQueryClient } from "@tanstack/react-query";
import { FormEvent, useState } from "react";
import { CheckCircle2, Loader2, PlusCircle } from "lucide-react";
import { gkbApi, idempotencyKey, newArtifactId, type GkbContributionReceipt } from "@/lib/api";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Textarea } from "@/components/ui/textarea";

type Fields = {
  projectId: string;
  title: string;
  summary: string;
  finding: string;
  evidence: string;
  limitations: string;
};

const emptyFields: Fields = {
  projectId: "default",
  title: "",
  summary: "",
  finding: "",
  evidence: "",
  limitations: "",
};

export function GkbContributionPanel() {
  const { t, text: localText } = useLocale();
  const client = useQueryClient();
  const [fields, setFields] = useState<Fields>(emptyFields);
  const [identity, setIdentity] = useState<{ artifactId: string; createdAt: string } | null>(null);
  const [receipt, setReceipt] = useState<GkbContributionReceipt | null>(null);
  const [error, setError] = useState<string | null | LocalMessage>(null);
  const [submitting, setSubmitting] = useState(false);

  const locked = identity !== null;
  function update<K extends keyof Fields>(key: K, value: Fields[K]) {
    setFields((current) => ({ ...current, [key]: value }));
  }

  function reset() {
    setFields(emptyFields);
    setIdentity(null);
    setReceipt(null);
    setError(null);
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const stableIdentity = identity ?? {
      artifactId: newArtifactId(),
      createdAt: new Date().toISOString(),
    };
    setIdentity(stableIdentity);
    setSubmitting(true);
    setError(null);
    const draft = {
      artifact_id: stableIdentity.artifactId,
      project_id: fields.projectId.trim(),
      document_type: "finding",
      kind: "observation",
      visibility: "shared",
      title: fields.title.trim(),
      summary: fields.summary.trim(),
      source: { name: "geonemo-services-console" },
      created_at: stableIdentity.createdAt,
      confidence: 0.7,
      finding: fields.finding.trim(),
      evidence: fields.evidence.split("\n").map((uri) => uri.trim()).filter(Boolean),
      limitations: fields.limitations.split("\n").map((item) => item.trim()).filter(Boolean),
    };
    try {
      const payload = JSON.stringify(draft);
      const key = await idempotencyKey("gkb-contribution", payload);
      setReceipt(await gkbApi.contribute(draft, key));
      window.dispatchEvent(new Event("geonemo-gkb-published"));
      await client.invalidateQueries({queryKey: ["gkb"]});
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : message("GKB contribution failed."));
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div className="border-b border-border bg-card/50 px-4 py-3 sm:px-6">
      <details>
        <summary className="flex cursor-pointer list-none items-center gap-2 text-sm font-semibold">
          <PlusCircle className="h-4 w-4 text-primary" />{" " + t("Contribute knowledge")}
          <span className="font-normal text-muted-foreground">{t("Bounded canonical finding · idempotent retry")}</span>
        </summary>
        <form onSubmit={submit} className="mt-4 grid gap-3 lg:grid-cols-2" aria-label={t("Contribute GKB artifact")}>
          <label className="space-y-1 text-xs">
            <span>{t("Project ID")}</span>
            <Input required disabled={locked} value={fields.projectId} onChange={(event) => update("projectId", event.target.value)} />
          </label>
          <label className="space-y-1 text-xs">
            <span>{t("Title")}</span>
            <Input required disabled={locked} value={fields.title} onChange={(event) => update("title", event.target.value)} />
          </label>
          <label className="space-y-1 text-xs lg:col-span-2">
            <span>{t("Summary")}</span>
            <Input required disabled={locked} value={fields.summary} onChange={(event) => update("summary", event.target.value)} />
          </label>
          <label className="space-y-1 text-xs lg:col-span-2">
            <span>{t("Finding")}</span>
            <Textarea required disabled={locked} rows={5} value={fields.finding} onChange={(event) => update("finding", event.target.value)} />
          </label>
          <label className="space-y-1 text-xs">
            <span>{t("Evidence URIs, one per line")}</span>
            <Textarea disabled={locked} rows={3} value={fields.evidence} onChange={(event) => update("evidence", event.target.value)} />
          </label>
          <label className="space-y-1 text-xs">
            <span>{t("Limitations, one per line")}</span>
            <Textarea disabled={locked} rows={3} value={fields.limitations} onChange={(event) => update("limitations", event.target.value)} />
          </label>
          <div className="flex flex-wrap items-center gap-2 lg:col-span-2">
            <Button type="submit" disabled={submitting || Boolean(receipt)}>
              {submitting && <Loader2 className="h-4 w-4 animate-spin" />}
              {error ? t("Retry identical contribution") : t("Contribute artifact")}
            </Button>
            {locked && <Button type="button" variant="outline" disabled={submitting} onClick={reset}>{t("Start a new draft")}</Button>}
            {identity && <code className="text-xs text-muted-foreground">{identity.artifactId}</code>}
          </div>
          {error && <p role="alert" className="text-sm text-destructive lg:col-span-2">{localText(error)}</p>}
          {receipt && (
            <p role="status" className="flex items-center gap-2 text-sm text-emerald-600 lg:col-span-2">
              <CheckCircle2 className="h-4 w-4" />
              {receipt.duplicate ? t("Existing idempotent receipt recovered") : t("Canonical artifact committed")} · {receipt.artifact_id}
            </p>
          )}
        </form>
      </details>
    </div>
  );
}

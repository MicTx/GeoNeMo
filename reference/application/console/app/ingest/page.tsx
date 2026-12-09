// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import { useLocale } from "@/components/locale-provider";
import { useState } from "react";
import Link from "next/link";
import { Loader2, Upload } from "lucide-react";
import { streamJson } from "@/lib/stream";
import { usePageAvailable } from "@/components/capability-gate";
import { PageShell } from "@/components/PageShell";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";

interface IngestStats {
  discovered: number;
  upserted: number;
  skipped: number;
  skipped_existing: number;
  errors: number;
  collection: string;
}

type IngestEvent =
  | { type: "progress"; current: number; total: number; pct: number }
  | { type: "done"; stats: IngestStats }
  | { type: "error"; error: string };

export default function IngestPage() {
  const { t } = useLocale();
  const pageAvailable = usePageAvailable();
  const [path, setPath] = useState("");
  const [batchSize, setBatchSize] = useState(16);
  const [replaceExisting, setReplaceExisting] = useState(false);
  const [running, setRunning] = useState(false);
  const [progress, setProgress] = useState<{ current: number; total: number; pct: number } | null>(null);
  const [stats, setStats] = useState<IngestStats | null>(null);
  const [error, setError] = useState<string | null>(null);

  async function run() {
    if (!path.trim() || running) return;
    setRunning(true);
    setProgress(null);
    setStats(null);
    setError(null);
    try {
      await streamJson<IngestEvent>(
        "/api/services/v1/catalog/ingest-directory",
        { path: path.trim(), batch_size: batchSize, replace_existing: replaceExisting },
        (event) => {
          if (event.type === "progress") {
            setProgress({ current: event.current, total: event.total, pct: event.pct });
          } else if (event.type === "done") {
            setStats(event.stats);
          } else if (event.type === "error") {
            setError(event.error);
          }
        },
      );
    } catch (cause) {
      setError(String(cause));
    } finally {
      setRunning(false);
    }
  }

  return (
    <PageShell
      title={t("Ingest")}
      description={t("Register image records from a server directory in the catalog.")}
    >
      <div className="mx-auto max-w-2xl space-y-4">
        <div className="space-y-2">
          <label htmlFor="ingest-directory" className="block text-sm text-muted-foreground">{t("Directory path (on the server)")}</label>
          <Input id="ingest-directory"
            value={path}
            onChange={(event) => setPath(event.target.value)}
            placeholder="data/images"
          />
        </div>
        <div className="flex items-end gap-4">
          <div>
            <label htmlFor="ingest-batch-size" className="mb-1 block text-sm text-muted-foreground">{t("Batch size")}</label>
            <Input id="ingest-batch-size"
              type="number"
              min={1}
              max={64}
              value={batchSize}
              onChange={(event) => setBatchSize(Number(event.target.value))}
              className="w-28"
            />
          </div>
          <label className="flex items-center gap-2 pb-2 text-sm">
            <input type="checkbox" checked={replaceExisting} onChange={(event) => setReplaceExisting(event.target.checked)} />
            {t("Replace existing catalog records")}
          </label>
          <Button onClick={run} disabled={running || !path.trim()} className="ml-auto">
            {running ? <Loader2 className="h-4 w-4 animate-spin" /> : <Upload className="h-4 w-4" />}
            {t("Ingest")}
          </Button>
        </div>

        <p className="text-sm text-muted-foreground">
          {t("Ingest records catalog facts.")}
          {pageAvailable("/embeddings") && (
            <>
              {" " + t("Generate and search embeddings in") + " "}
              <Link href="/embeddings" className="underline">{t("Embeddings")}</Link>.
            </>
          )}
        </p>

        {progress && (
          <div className="space-y-1">
            <div className="h-2 w-full overflow-hidden rounded-full bg-muted">
              <div className="h-full bg-primary transition-all" style={{ width: `${progress.pct.toFixed(1)}%` }} />
            </div>
            <p className="text-xs text-muted-foreground">
              {progress.current} / {progress.total} ({progress.pct.toFixed(1)}%)
            </p>
          </div>
        )}

        {error && <div role="alert" className="space-y-1 text-sm text-destructive"><p className="font-medium">{t("Ingest failed")}</p><p>{error}</p></div>}

        {stats && (
          <Card>
            <CardHeader><CardTitle>{t("Ingest complete")}</CardTitle></CardHeader>
            <CardContent>
              <dl className="grid grid-cols-2 gap-2 text-sm">
                <dt className="text-muted-foreground">{t("Discovered")}</dt><dd>{stats.discovered}</dd>
                <dt className="text-muted-foreground">{t("Upserted")}</dt><dd>{stats.upserted}</dd>
                <dt className="text-muted-foreground">{t("Skipped")}</dt><dd>{stats.skipped}</dd>
                <dt className="text-muted-foreground">{t("Skipped (existing)")}</dt><dd>{stats.skipped_existing}</dd>
                <dt className="text-muted-foreground">{t("Collection")}</dt><dd>{stats.collection}</dd>
                <dt className="text-muted-foreground">{t("Errors")}</dt><dd>{stats.errors}</dd>
              </dl>
            </CardContent>
          </Card>
        )}
      </div>
    </PageShell>
  );
}

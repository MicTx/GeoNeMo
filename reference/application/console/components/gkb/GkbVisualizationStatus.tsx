// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import { useLocale } from "@/components/locale-provider";
import { AlertTriangle, Loader2 } from "lucide-react";
import type { GkbVisualizationResponse } from "@/lib/types";
import { Button } from "@/components/ui/button";

export function GkbVisualizationStatus({
  result,
  loading,
  error,
  onRetry,
  showRelationStatus = true,
}: {
  result: GkbVisualizationResponse | null;
  loading: boolean;
  error: Error | null;
  onRetry?: () => void;
  showRelationStatus?: boolean;
}) {
  const { t } = useLocale();
  const projectionRequired =
    (error as Error & { code?: string } | null)?.code ===
    "gkb_catalog_projection_required";
  const warnings =
    result?.warnings.filter(
      (warning) =>
        showRelationStatus ||
        warning !==
          "Additional persisted relations were omitted at the 500-edge response bound.",
    ) ?? [];
  const reachedVisibleBound =
    Boolean(result?.truncated.artifacts) ||
    Boolean(showRelationStatus && result?.truncated.relations) ||
    Boolean(result?.truncated.payload);
  return (
    <div className="space-y-2" aria-live="polite">
      {loading && (
        <div role="status" className="flex items-center gap-2 rounded-md border border-border p-3 text-sm">
          <Loader2 className="h-4 w-4 motion-safe:animate-spin" aria-hidden="true" />
          {t("Loading bounded visualization…")}
        </div>
      )}
      {result && !loading && !error && onRetry && (
        <div className="flex justify-end">
          <Button type="button" size="sm" variant="outline" onClick={onRetry}>
            {t("Refresh this scope")}
          </Button>
        </div>
      )}
      {error && (
        <div role="alert" className="rounded-md border border-destructive/40 bg-destructive/10 p-3 text-sm text-destructive">
          {projectionRequired ? (
            <>
              <strong>{t("PostgreSQL catalog projection required.")}</strong>{" " + t("This visualization needs indexed catalog data that is not currently available.")}
            </>
          ) : (
            error.message
          )}{" "}
          {result ? t("The last usable visualization for this scope remains visible.") : t("No visualization has loaded yet.")}
          {onRetry && (
            <Button
              type="button"
              size="sm"
              variant="outline"
              className="ml-2"
              onClick={onRetry}
            >
              {t("Retry this scope")}
            </Button>
          )}
        </div>
      )}
      {result && !result.complete && (
        <div role="status" className="flex gap-2 rounded-md border border-amber-400/50 bg-amber-500/10 p-3 text-sm text-amber-800 dark:text-amber-200">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
          <span>
            <strong>{t("Partial visualization.")}</strong>{" "}
            {result.access_path === "filesystem_fallback"
              ? t("This bounded filesystem sample cannot make complete incoming-degree or hub-ranking claims.")
              : t("The projection is incomplete or stale; unavailable derived claims are suppressed.")}
          </span>
        </div>
      )}
      {warnings.map((warning) => (
        <div role="status" key={warning} className="rounded-md border border-amber-400/50 bg-amber-500/10 p-3 text-sm text-amber-800 dark:text-amber-200">
          {warning}
        </div>
      ))}
      {result && reachedVisibleBound && (
        <div role="status" className="rounded-md border border-border bg-muted/40 p-3 text-sm">
          {result.truncated.artifacts
            ? t("The loaded artifact set reached its response bound")
            : t("This view reached a response bound")}
          {showRelationStatus && result.truncated.relations
            ? t("(some explicit relations were omitted)")
            : ""}
          {result.truncated.payload ? t("(payload-size cap applied)") : ""}.
        </div>
      )}
    </div>
  );
}

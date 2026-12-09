// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import { useLocale } from "@/components/locale-provider";
import { useEffect, useState } from "react";
import { retrievalApi } from "@/lib/retrieval-api";
import { Button } from "@/components/ui/button";

export function useDatasetScope(enabled: boolean) {
  const [selected, setSelected] = useState<string[]>([]);
  const [available, setAvailable] = useState<string[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [revision, setRevision] = useState(0);
  useEffect(() => {
    if (!enabled) {
      setSelected([]);
      setAvailable([]);
      return;
    }
    let active = true;
    setLoading(true);
    setError(null);
    void retrievalApi
      .contracts()
      .then((value) => {
        if (active) setAvailable(value.datasets ?? []);
      })
      .catch(() => {
        if (active) setError("Registered datasets are unavailable.");
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [enabled, revision]);
  return {
    selected,
    setSelected,
    available,
    error,
    loading,
    refresh: () => setRevision((value) => value + 1),
    valid:
      !selected.length ||
      (!loading && !error && selected.every((id) => available.includes(id))),
  };
}

export function DatasetScopePicker({
  scope,
}: {
  scope: ReturnType<typeof useDatasetScope>;
}) {
  const { t } = useLocale();
  return (
    <fieldset className="space-y-2">
      <legend className="text-sm">{t("Vector datasets")}</legend>
      <p className="text-xs text-muted-foreground">
        {t("Select up to 32 registered datasets this agent may read. This permission is fixed at launch.")}
      </p>
      {scope.loading && (
        <p role="status" className="text-xs">
          {t("Loading datasets…")}
        </p>
      )}
      {scope.error && <p className="text-xs text-destructive">{scope.error}</p>}
      {!scope.loading && !scope.error && !scope.available.length && (
        <p className="text-xs">{t("No vector datasets are registered.")}</p>
      )}
      {[...new Set([...scope.available, ...scope.selected])].map((id) => (
        <label key={id} className="flex gap-2 text-sm">
          <input
            type="checkbox"
            checked={scope.selected.includes(id)}
            disabled={
              scope.loading ||
              ((Boolean(scope.error) || scope.selected.length >= 32) &&
                !scope.selected.includes(id))
            }
            onChange={(event) =>
              scope.setSelected(
                event.target.checked
                  ? [...scope.selected, id]
                  : scope.selected.filter((value) => value !== id),
              )
            }
          />
          {id}
          {!scope.loading && !scope.available.includes(id)
            ? " " + t("(unavailable)")
            : ""}
        </label>
      ))}
      <Button
        type="button"
        variant="outline"
        size="sm"
        disabled={scope.loading}
        onClick={scope.refresh}
      >
        {t("Refresh datasets")}
      </Button>
    </fieldset>
  );
}

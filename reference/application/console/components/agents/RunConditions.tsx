// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import { useLocale } from "@/components/locale-provider";
import type { WakePolicy } from "@/lib/agents-api";

export const defaultWakePolicy: WakePolicy = {
  catalog_changes: false, gkb_project_changes: false, debounce_seconds: 60,
  wake_at: null, interval_seconds: null,
};

export function RunConditions({ value, onChange, canReadKnowledge, disabled = false }: {
  value: WakePolicy; onChange: (policy: WakePolicy) => void;
  canReadKnowledge: boolean; disabled?: boolean;
}) {
  const { t } = useLocale();
  const change = (patch: Partial<WakePolicy>) => onChange({ ...value, ...patch });
  const localTime = value.wake_at ? (() => {
    const date = new Date(value.wake_at);
    return new Date(date.getTime() - date.getTimezoneOffset() * 60000).toISOString().slice(0, 16);
  })() : "";
  return <fieldset disabled={disabled} className="space-y-2 text-xs">
    <legend className="mb-2 font-semibold">{t("Wake conditions")}</legend>
    <label className="flex gap-2"><input type="checkbox" checked={value.catalog_changes} onChange={e => change({ catalog_changes: e.target.checked })} />{t("Changes in selected collections")}</label>
    <label className="flex gap-2"><input type="checkbox" disabled={!canReadKnowledge} checked={value.gkb_project_changes} onChange={e => change({ gkb_project_changes: e.target.checked })} />{t("Changes in selected knowledge project")}</label>
    <label className="block">{t("Wake at (local time)")}<input aria-label={t("Wake at")} className="mt-1 block w-full rounded border bg-background p-2" type="datetime-local" value={localTime} onChange={e => change({ wake_at: e.target.value ? new Date(e.target.value).toISOString() : null })} /></label>
    <label className="block">{t("Repeat every (seconds)")}<input aria-label={t("Repeat every seconds")} className="mt-1 block w-full rounded border bg-background p-2" type="number" min={60} max={31536000} value={value.interval_seconds ?? ""} onChange={e => change({ interval_seconds: e.target.value ? Number(e.target.value) : null })} /></label>
    <label className="block">{t("Debounce changes (seconds)")}<input aria-label={t("Debounce seconds")} className="mt-1 block w-full rounded border bg-background p-2" type="number" min={1} max={3600} value={value.debounce_seconds} onChange={e => change({ debounce_seconds: Number(e.target.value) })} /></label>
    <p className="text-muted-foreground">{t("You can wake the agent manually. Agents can also wait for their service operations to finish.")}</p>
  </fieldset>;
}

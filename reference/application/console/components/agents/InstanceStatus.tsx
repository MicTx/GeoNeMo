// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import { useLocale } from "@/components/locale-provider";
import { cn } from "@/lib/utils";
import { stateLabel } from "@/lib/i18n/states";

const tones: Record<string, string> = {
  starting: "border-sky-400/40 bg-sky-400/10 text-sky-300",
  queued: "border-amber-400/40 bg-amber-400/10 text-amber-300",
  working: "border-green-400/40 bg-green-400/10 text-green-300",
  sleeping: "border-indigo-400/40 bg-indigo-400/10 text-indigo-300",
  idle: "border-teal-400/40 bg-teal-400/10 text-teal-300",
  stopping: "border-orange-400/40 bg-orange-400/10 text-orange-300",
  failed: "border-red-400/40 bg-red-400/10 text-red-300",
  needs_attention: "border-red-400/40 bg-red-400/10 text-red-300",
};
export function InstanceStatus({ status }: { status: string }) {
  const { t } = useLocale();
  return <span className={cn("inline-flex items-center gap-2 rounded-full border px-2.5 py-1 text-xs font-medium", tones[status] ?? "border-border bg-muted text-muted-foreground")}><span aria-hidden="true" className="h-1.5 w-1.5 rounded-full bg-current" />{stateLabel(status, t)}</span>;
}

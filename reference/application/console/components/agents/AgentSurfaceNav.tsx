// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import { useLocale } from "@/components/locale-provider";
import Link from "next/link";
import { Activity, Bot, MessagesSquare } from "lucide-react";
import { useEffect, useRef } from "react";
import { usePageAvailable } from "@/components/capability-gate";
import uPlot from "uplot";
import { cn } from "@/lib/utils";

const items = [
  { href: "/agents/definitions", label: "Definitions", hint: "Author & deploy", icon: Bot },
  { href: "/agents/monitoring", label: "Monitoring", hint: "Fleet & history", icon: Activity },
  { href: "/agents/chat", label: "Chat", hint: "Interactive agents", icon: MessagesSquare },
] as const;

export function AgentSurfaceNav({ active }: { active: "definitions" | "monitoring" | "chat" }) {
  const { t } = useLocale();
  // Monitoring also needs the monitoring part; show only the surfaces the deployment has.
  const pageAvailable = usePageAvailable();
  return (
    <nav aria-label={t("Agent surfaces")} className="grid gap-2 rounded-xl border border-border bg-card/70 p-2 sm:auto-cols-fr sm:grid-flow-col">
      {items.filter((item) => pageAvailable(item.href)).map((item) => {
        const key = item.href.split("/").at(-1);
        const selected = key === active;
        const Icon = item.icon;
        return (
          <Link key={item.href} href={item.href} aria-current={selected ? "page" : undefined} className={cn("flex items-center gap-3 rounded-lg border border-transparent px-3 py-2 transition hover:bg-accent/60", selected && "border-primary/35 bg-primary/10 text-primary shadow-[inset_3px_0_0_hsl(var(--primary))]")}>
            <Icon className="h-4 w-4 shrink-0" aria-hidden="true" />
            <span><span className="block text-sm font-medium">{t(item.label)}</span><span className="block text-[11px] text-muted-foreground">{t(item.hint)}</span></span>
          </Link>
        );
      })}
    </nav>
  );
}

export function MetricValue({ value, suffix = "", unavailable }: { value: number | null | undefined; suffix?: string; unavailable?: string }) {
  const { t, number } = useLocale();
  return value == null || !Number.isFinite(value)
    ? <span className="text-muted-foreground">{unavailable ?? t("Unavailable")}</span>
    : <span>{number(value, { maximumFractionDigits: 1 })}{suffix}</span>;
}

export function TinyChart({ values, label, color = "#76b900" }: { values: Array<number | null | undefined>; label: string; color?: string }) {
  const { t } = useLocale();
  const host = useRef<HTMLDivElement>(null);
  const usable = values.filter((value): value is number => value != null && Number.isFinite(value));
  useEffect(() => {
    if (!host.current || usable.length < 2 || navigator.userAgent.includes("jsdom")) return;
    const element = host.current;
    const create = () => new uPlot({
      width: Math.max(element.clientWidth, 240), height: 96,
      legend: { show: false }, cursor: { show: false },
      axes: [{ show: false }, { show: false }],
      scales: { x: { time: false } },
      series: [{}, { stroke: color, width: 2, spanGaps: false }],
    }, [values.map((_, index) => index), values.map((value) => value ?? null)], element);
    let plot = create();
    const observer = new ResizeObserver(() => plot.setSize({ width: Math.max(element.clientWidth, 240), height: 96 }));
    observer.observe(element);
    return () => { observer.disconnect(); plot.destroy(); };
  }, [color, usable.length, values]);
  if (usable.length < 2) return <div role="img" aria-label={t("{p1}: unavailable", { p1: label })} className="flex h-24 items-center justify-center rounded-md border border-dashed text-xs text-muted-foreground">{t("No samples")}</div>;
  return <div ref={host} role="img" aria-label={t("{p1}, {p2} samples", { p1: label, p2: usable.length })} className="h-24 w-full overflow-hidden rounded-md bg-background/45" />;
}

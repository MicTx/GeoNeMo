// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import { useLocale } from "@/components/locale-provider";
import { useEffect, useId, useRef, useState } from "react";
import { ChevronDown, X } from "lucide-react";
import { Button } from "./button";
import { Input } from "./input";

export type MultiSelectOption = { value: string; label?: string; description?: string };

export function SearchableMultiSelect({ label, options, value, onChange, disabled = false }: {
  label: string;
  options: MultiSelectOption[];
  value: string[];
  onChange: (value: string[]) => void;
  disabled?: boolean;
}) {
  const { t } = useLocale();
  const id = useId();
  const container = useRef<HTMLDivElement>(null);
  const trigger = useRef<HTMLButtonElement>(null);
  const [open, setOpen] = useState(false);
  const [search, setSearch] = useState("");
  const expanded = open && !disabled;
  const filtered = options.filter((option) => `${option.label ?? option.value} ${option.value}`.toLowerCase().includes(search.toLowerCase().trim()));

  useEffect(() => {
    if (!expanded) return;
    function closeOutside(event: MouseEvent) {
      if (!container.current?.contains(event.target as Node)) setOpen(false);
    }
    document.addEventListener("mousedown", closeOutside);
    return () => document.removeEventListener("mousedown", closeOutside);
  }, [expanded]);

  function displayName(selected: string) {
    return options.find((option) => option.value === selected)?.label ?? selected;
  }

  return <div ref={container} className="relative space-y-2" onKeyDown={(event) => {
    if (event.key === "Escape" && expanded) {
      event.preventDefault();
      setOpen(false);
      trigger.current?.focus();
    }
  }}>
    <label id={`${id}-label`} htmlFor={id} className="block text-sm">{label}</label>
    <Button ref={trigger} id={id} type="button" variant="outline" disabled={disabled} aria-labelledby={`${id}-label`} aria-describedby={`${id}-count`} aria-expanded={expanded} aria-controls={`${id}-options`} className="w-full justify-between" onClick={() => {
      setSearch("");
      setOpen(!expanded);
    }}>
      <span id={`${id}-count`}>{value.length ? t("{p1} selected", { p1: value.length }) : t("Choose…")}</span><ChevronDown className="h-4 w-4" />
    </Button>
    {expanded && <div id={`${id}-options`} role="group" aria-label={t("{p1} choices", { p1: label })} className="absolute z-20 w-full rounded-lg border bg-card p-3 shadow-xl">
      <Input autoFocus aria-label={t("Search {p1}", { p1: label.toLowerCase() })} value={search} placeholder={t("Search {p1}…", { p1: label.toLowerCase() })} onChange={(event) => setSearch(event.target.value)} onKeyDown={(event) => {
        if (event.key === "Enter") event.preventDefault();
      }} />
      <div className="mt-2 max-h-56 overflow-y-auto">
        {filtered.map((option) => <label key={option.value} className="flex cursor-pointer items-start gap-2 rounded-md px-2 py-2 text-sm hover:bg-accent">
          <input type="checkbox" checked={value.includes(option.value)} onChange={(event) => onChange(event.target.checked ? [...value, option.value] : value.filter((selected) => selected !== option.value))} className="mt-1" aria-label={option.label ?? option.value} />
          <span className="min-w-0 break-words">{option.label ?? option.value}{option.description && <span className="mt-1 block text-xs text-muted-foreground">{option.description}</span>}</span>
        </label>)}
        {!filtered.length && <p role="status" className="p-2 text-xs text-muted-foreground">{options.length ? t("No matching options.") : t("No options available.")}</p>}
      </div>
    </div>}
    {!!value.length && <div className="flex flex-wrap gap-2" aria-label={t("Selected {p1}", { p1: label.toLowerCase() })}>
      {value.map((selected) => <span key={selected} className="inline-flex max-w-full items-center gap-1 rounded-md border px-2 py-1 text-xs">
        <span className="break-all">{displayName(selected)}{!disabled && !options.some((option) => option.value === selected) && " " + t("(unavailable)")}</span>
        <Button type="button" variant="ghost" size="icon" disabled={disabled} className="h-5 w-5 shrink-0" aria-label={t("Remove {p1}", { p1: displayName(selected) })} onClick={() => onChange(value.filter((item) => item !== selected))}><X className="h-3 w-3" /></Button>
      </span>)}
    </div>}
  </div>;
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import * as React from "react";
import { useLocale } from "@/components/locale-provider";
import { cn } from "@/lib/utils";

export interface Column<T> { key: string; label: string; render?: (row: T) => React.ReactNode; className?: string }
interface DataTableProps<T> { columns: Column<T>[]; rows: T[]; rowKey: (row: T) => string; onRowClick?: (row: T) => void; selectedKey?: string | null; empty?: React.ReactNode; className?: string }

export function DataTable<T>({ columns, rows, rowKey, onRowClick, selectedKey, empty, className }: DataTableProps<T>) {
  const { t } = useLocale();
  return <div className={cn("overflow-auto rounded-lg border border-border", className)}><table className="w-full border-collapse text-sm"><thead className="sticky top-0 bg-card"><tr className="border-b border-border text-left text-muted-foreground">{columns.map((column) => <th key={column.key} className={cn("whitespace-nowrap px-3 py-2 font-medium", column.className)}>{column.label}</th>)}</tr></thead><tbody>{rows.length === 0 ? <tr><td colSpan={columns.length} className="px-3 py-6 text-center text-sm text-muted-foreground">{empty ?? t("No rows.")}</td></tr> : rows.map((row) => { const key = rowKey(row); return <tr key={key} onClick={onRowClick ? () => onRowClick(row) : undefined} className={cn("border-b border-border/60", onRowClick && "cursor-pointer hover:bg-accent/50", selectedKey === key && "bg-accent")}>{columns.map((column) => <td key={column.key} className={cn("px-3 py-2 align-top", column.className)}>{column.render ? column.render(row) : String((row as Record<string, unknown>)[column.key] ?? "")}</td>)}</tr>; })}</tbody></table></div>;
}

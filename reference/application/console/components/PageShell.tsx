// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import * as React from "react";
import { cn } from "@/lib/utils";

interface PageShellProps {
  eyebrow?: string;
  title: string;
  description?: React.ReactNode;
  actions?: React.ReactNode;
  children: React.ReactNode;
  className?: string;
}

/** Consistent scrollable page frame shared with the GeoNeMo Playground. */
export function PageShell({ eyebrow, title, description, actions, children, className }: PageShellProps) {
  return (
    <div className="flex h-full flex-col">
      <header className="flex shrink-0 flex-col items-start justify-between gap-3 border-b border-border px-4 py-4 sm:flex-row sm:gap-4 sm:px-6">
        <div>
          {eyebrow && <p className="text-[10px] font-semibold uppercase tracking-wider text-primary">{eyebrow}</p>}
          <h1 className="text-lg font-semibold">{title}</h1>
          {description && <p className="mt-0.5 max-w-3xl text-sm text-muted-foreground">{description}</p>}
        </div>
        {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
      </header>
      <div className={cn("min-h-0 flex-1 overflow-y-auto p-4 sm:p-6", className)}>{children}</div>
    </div>
  );
}

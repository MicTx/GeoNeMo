// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import { useLocale } from "@/components/locale-provider";
import { Copy } from "lucide-react";
import { Button } from "@/components/ui/button";

type DisplayMeasure = {
  formattedValue: string;
  method: string | null;
  percentage: number | null;
};

function humanizeMeasureName(name: string) {
  const words = name.replace(/[_-]+/g, " ").trim();
  return words ? words[0].toUpperCase() + words.slice(1) : "Unnamed measure";
}

function formatNumber(
  value: number,
  maximumFractionDigits: number,
  minimumFractionDigits = 0,
) {
  return new Intl.NumberFormat(undefined, {
    maximumFractionDigits,
    minimumFractionDigits,
  }).format(value);
}

function displayMeasure(value: unknown): DisplayMeasure {
  const structured =
    value && typeof value === "object" && !Array.isArray(value)
      ? (value as Record<string, unknown>)
      : null;
  const rawValue = structured && "value" in structured ? structured.value : value;
  const unit = typeof structured?.unit === "string" ? structured.unit : null;
  const method =
    typeof structured?.method === "string" ? structured.method : null;

  if (typeof rawValue === "number" && Number.isFinite(rawValue)) {
    if (unit === "fraction" && rawValue >= 0 && rawValue <= 1) {
      const percentage = rawValue * 100;
      return {
        formattedValue: `${formatNumber(percentage, 1)}%`,
        method,
        percentage,
      };
    }
    if (unit === "count") {
      return {
        formattedValue: formatNumber(rawValue, Number.isInteger(rawValue) ? 0 : 3),
        method,
        percentage: null,
      };
    }
    if (unit === "km2") {
      return {
        formattedValue: `${formatNumber(rawValue, 3)} km²`,
        method,
        percentage: null,
      };
    }
    if (unit === "day" || unit === "days") {
      return {
        formattedValue: `${formatNumber(rawValue, 1)} ${
          Math.abs(rawValue) === 1 ? "day" : "days"
        }`,
        method,
        percentage: null,
      };
    }
    return {
      formattedValue: `${formatNumber(rawValue, 3)}${unit ? ` ${unit}` : ""}`,
      method,
      percentage: null,
    };
  }

  const formattedValue =
    rawValue && typeof rawValue === "object"
      ? JSON.stringify(rawValue)
      : String(rawValue);
  return {
    formattedValue: `${formattedValue}${unit ? ` ${unit}` : ""}`,
    method,
    percentage: null,
  };
}

function exactMeasure(value: unknown) {
  if (typeof value === "string") return value;
  const serialized = JSON.stringify(value);
  return serialized === undefined ? String(value) : serialized;
}

export function MeasureGrid({ measures }: { measures: Record<string, unknown> }) {
  const { t } = useLocale();
  const entries = Object.entries(measures);
  if (entries.length === 0) {
    return (
      <p className="text-sm text-muted-foreground">{t("No measures are recorded.")}</p>
    );
  }

  return (
    <div className="space-y-3">
      <p className="text-xs text-muted-foreground">
        {t("Canonical producer-recorded measurements and their methods.")}
      </p>
      <ul className="grid gap-3 sm:grid-cols-2 xl:grid-cols-3">
        {entries.map(([name, value]) => {
          const display = displayMeasure(value);
          const label = humanizeMeasureName(name);
          return (
            <li
              key={name}
              className="min-w-0 rounded-md border border-border bg-muted/20 p-3"
            >
              <div className="flex items-start gap-2">
                <div className="min-w-0 flex-1">
                  <div className="break-words text-xs font-medium text-muted-foreground">
                    {label}
                  </div>
                  <div className="mt-1 break-words text-xl font-semibold tabular-nums">
                    {display.formattedValue}
                  </div>
                </div>
                <Button
                  variant="ghost"
                  size="icon"
                  title={t("Copy {p1}", { p1: label })}
                  aria-label={t("Copy {p1}", { p1: label })}
                  onClick={() =>
                    navigator.clipboard.writeText(exactMeasure(value))
                  }
                >
                  <Copy className="h-3.5 w-3.5" />
                </Button>
              </div>
              {display.percentage !== null ? (
                <div
                  role="progressbar"
                  aria-label={label}
                  aria-valuemin={0}
                  aria-valuemax={100}
                  aria-valuenow={display.percentage}
                  className="mt-2 h-1.5 overflow-hidden rounded-full bg-muted"
                >
                  <div
                    className="h-full rounded-full bg-primary"
                    style={{ width: `${display.percentage}%` }}
                  />
                </div>
              ) : null}
              {display.method ? (
                <div className="mt-2 break-words text-[11px] leading-relaxed text-muted-foreground">
                  <span className="font-medium">{t("Method")}</span> · {display.method}
                </div>
              ) : null}
            </li>
          );
        })}
      </ul>
    </div>
  );
}

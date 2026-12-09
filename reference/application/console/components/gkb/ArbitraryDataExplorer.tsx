// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import { useLocale } from "@/components/locale-provider";
import { useMemo, useState } from "react";
import { Copy, ExternalLink } from "lucide-react";
import type { GkbReferenceDescriptor } from "@/lib/types";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";

const MAX_DEPTH = 32;
const MAX_NODES = 10_000;
const ARRAY_PAGE = 100;

function valueText(value: unknown) {
  if (typeof value === "string") return value;
  if (value === undefined) return "undefined";
  return JSON.stringify(value) ?? String(value);
}

function searchValueText(value: unknown) {
  if (Array.isArray(value)) return `Array(${value.length})`;
  if (value && typeof value === "object") {
    return `Object(${Object.keys(value as Record<string, unknown>).length})`;
  }
  return valueText(value);
}

function childPath(path: string, key: string | number) {
  return typeof key === "number" ? `${path}[${key}]` : `${path}[${JSON.stringify(key)}]`;
}

function inspectTree(value: unknown) {
  let nodes = 0;
  let exceeded = false;
  let nodeLimitReached = false;
  const matches: Array<{ path: string; value: unknown }> = [];
  const visit = (current: unknown, path: string, depth: number) => {
    if (nodeLimitReached) return;
    if (depth > MAX_DEPTH) {
      exceeded = true;
      return;
    }
    if (nodes >= MAX_NODES) {
      exceeded = true;
      nodeLimitReached = true;
      return;
    }
    nodes += 1;
    matches.push({ path, value: current });
    if (Array.isArray(current)) {
      for (let index = 0; index < current.length; index += 1) {
        visit(current[index], childPath(path, index), depth + 1);
        if (nodeLimitReached) break;
      }
    } else if (current && typeof current === "object") {
      for (const [key, child] of Object.entries(current as Record<string, unknown>)) {
        visit(child, childPath(path, key), depth + 1);
        if (nodeLimitReached) break;
      }
    }
  };
  visit(value, "$", 0);
  return { nodes, exceeded, matches };
}

function CopyButton({
  label,
  value,
}: {
  label: string;
  value: string | (() => string);
}) {
  return (
    <button
      type="button"
      title={label}
      aria-label={label}
      onClick={(event) => {
        event.stopPropagation();
        void navigator.clipboard.writeText(
          typeof value === "function" ? value() : value,
        );
      }}
    >
      <Copy className="h-3 w-3" />
    </button>
  );
}

function TreeNode({
  value,
  path,
  depth,
  references,
  pages,
  setPages,
}: {
  value: unknown;
  path: string;
  depth: number;
  references: Map<string, GkbReferenceDescriptor>;
  pages: Record<string, number>;
  setPages: React.Dispatch<React.SetStateAction<Record<string, number>>>;
}) {
  const { t } = useLocale();
  if (depth > MAX_DEPTH) {
    return <div className="text-xs text-amber-700">{t("Depth limit reached at") + " "}{path}.</div>;
  }
  const reference = references.get(path);
  if (Array.isArray(value)) {
    const count = pages[path] ?? ARRAY_PAGE;
    return (
      <details open={depth < 2} className="border-l border-border pl-3">
        <summary className="cursor-pointer py-1 text-xs font-medium">
          <span className="inline-flex items-center gap-2">
            {t("Array({p1})", { p1: value.length }) + " "}
            <code className="text-[10px] text-muted-foreground">{path}</code>
            <CopyButton
              label={t("Copy subtree at {p1}", { p1: path })}
              value={() => JSON.stringify(value, null, 2)}
            />
            <CopyButton label={t("Copy JSON path {p1}", { p1: path })} value={path} />
          </span>
        </summary>
        <div className="space-y-1">
          {value.slice(0, count).map((child, index) => (
            <div key={index} className="grid grid-cols-[3rem_1fr] gap-2">
              <span className="text-[10px] text-muted-foreground">[{index}]</span>
              <TreeNode
                value={child}
                path={childPath(path, index)}
                depth={depth + 1}
                references={references}
                pages={pages}
                setPages={setPages}
              />
            </div>
          ))}
          {count < value.length && (
            <Button
              size="sm"
              variant="ghost"
              onClick={() =>
                setPages((current) => ({ ...current, [path]: count + ARRAY_PAGE }))
              }
            >
              {t("Show next") + " "}{Math.min(ARRAY_PAGE, value.length - count)}
            </Button>
          )}
        </div>
      </details>
    );
  }
  if (value && typeof value === "object") {
    return (
      <details open={depth < 2} className="border-l border-border pl-3">
        <summary className="cursor-pointer py-1 text-xs font-medium">
          <span className="inline-flex items-center gap-2">
            {t("Object({p1})", { p1: Object.keys(value as Record<string, unknown>).length }) + " "}
            <code className="text-[10px] text-muted-foreground">{path}</code>
            <CopyButton
              label={t("Copy subtree at {p1}", { p1: path })}
              value={() => JSON.stringify(value, null, 2)}
            />
            <CopyButton label={t("Copy JSON path {p1}", { p1: path })} value={path} />
          </span>
        </summary>
        <dl className="space-y-1">
          {Object.entries(value as Record<string, unknown>).map(([key, child]) => (
            <div key={key} className="grid grid-cols-[minmax(6rem,30%)_1fr] gap-2">
              <dt className="break-all text-xs font-medium">{key}</dt>
              <dd className="min-w-0">
                <TreeNode
                  value={child}
                  path={childPath(path, key)}
                  depth={depth + 1}
                  references={references}
                  pages={pages}
                  setPages={setPages}
                />
              </dd>
            </div>
          ))}
        </dl>
      </details>
    );
  }
  const text = valueText(value);
  return (
    <div className="flex min-w-0 items-start gap-2 py-0.5 text-xs">
      <span className="min-w-0 break-all text-muted-foreground">{text}</span>
      {reference?.available ? (
        <a
          href={reference.href}
          target={reference.external ? "_blank" : undefined}
          rel={reference.external ? "noopener noreferrer" : undefined}
          className="inline-flex shrink-0 items-center gap-1 text-primary hover:underline"
        >
          {t("Open")}
          {reference.external && (
            <span className="text-[10px] font-medium uppercase">{t("External")}</span>
          )}
          <ExternalLink aria-hidden="true" className="h-3 w-3" />
        </a>
      ) : null}
      <CopyButton label={t("Copy value at {p1}", { p1: path })} value={text} />
      <CopyButton label={t("Copy JSON path {p1}", { p1: path })} value={path} />
    </div>
  );
}

function RawJsonFallback({ data }: { data: unknown }) {
  const { t } = useLocale();
  const [open, setOpen] = useState(false);
  return (
    <details onToggle={(event) => setOpen(event.currentTarget.open)}>
      <summary className="cursor-pointer text-xs text-muted-foreground">
        {t("Raw JSON fallback")}
      </summary>
      {open && (
        <pre className="mt-2 max-h-96 overflow-auto whitespace-pre-wrap rounded bg-muted p-3 text-xs">
          {JSON.stringify(data, null, 2)}
        </pre>
      )}
    </details>
  );
}

export function ArbitraryDataExplorer({
  data,
  references,
}: {
  data: unknown;
  references: GkbReferenceDescriptor[];
}) {
  const { t, intlLocale } = useLocale();
  const [search, setSearch] = useState("");
  const [pages, setPages] = useState<Record<string, number>>({});
  const inspection = useMemo(() => inspectTree(data), [data]);
  const referenceMap = useMemo(
    () => new Map(references.map((reference) => [reference.path, reference])),
    [references],
  );
  const filtered = useMemo(() => {
    const needle = search.trim().toLowerCase();
    if (!needle) return [];
    return inspection.matches
      .filter(
        ({ path, value }) =>
          path.toLowerCase().includes(needle) ||
          searchValueText(value).toLowerCase().includes(needle),
      )
      .slice(0, 500);
  }, [inspection.matches, search]);

  return (
    <div className="space-y-3">
      <div className="flex gap-2">
        <Input
          value={search}
          onChange={(event) => setSearch(event.target.value)}
          placeholder={t("Search keys, values, or JSON paths")}
          aria-label={t("Search arbitrary artifact data")}
        />
        <Button
          variant="outline"
          size="icon"
          title={t("Copy complete metadata JSON")}
          onClick={() => navigator.clipboard.writeText(JSON.stringify(data, null, 2))}
        >
          <Copy className="h-4 w-4" />
        </Button>
      </div>
      <p className="text-[11px] text-muted-foreground">
        {t("{p1} interactive nodes · arrays page by", { p1: inspection.nodes.toLocaleString(intlLocale) }) + " "}{ARRAY_PAGE}
      </p>
      {inspection.exceeded && (
        <div className="rounded border border-amber-400/50 bg-amber-500/10 p-2 text-xs">
          {t("Interactive traversal stopped at depth") + " "}{MAX_DEPTH}{" " + t("or {p1} nodes. The raw JSON and download remain complete.", { p1: MAX_NODES.toLocaleString(intlLocale) })}
        </div>
      )}
      {search ? (
        <div className="max-h-96 space-y-1 overflow-auto">
          {filtered.map(({ path, value }) => (
            <div key={path} className="rounded border border-border p-2 text-xs">
              <code className="break-all text-[10px] text-muted-foreground">{path}</code>
              <div className="break-all">{searchValueText(value)}</div>
            </div>
          ))}
          {filtered.length === 0 && <p className="text-xs text-muted-foreground">{t("No matches.")}</p>}
        </div>
      ) : inspection.exceeded ? (
        <p className="text-xs text-muted-foreground">
          {t("Interactive tree unavailable within the bounded explorer limits. Use search, raw JSON, copy, or the metadata download.")}
        </p>
      ) : (
        <div className="max-h-[42rem] overflow-auto">
          <TreeNode
            value={data}
            path="$"
            depth={0}
            references={referenceMap}
            pages={pages}
            setPages={setPages}
          />
        </div>
      )}
      <RawJsonFallback data={data} />
    </div>
  );
}

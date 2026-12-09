// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import { message, type LocalMessage, type MessageKey, type Translator } from "@/lib/i18n/messages";
import { useLocale } from "@/components/locale-provider";
import { useCallback, useEffect, useMemo, useState } from "react";
import {
  Grid2X2,
  Globe2,
  Images,
  List,
  Loader2,
  Plus,
  RefreshCw,
  Search,
  Settings2,
  X,
} from "lucide-react";
import type {
  CollectionFilter,
  CollectionFilterOperator,
  CollectionInfo,
  CollectionRecord,
  MetadataField,
} from "@/lib/collection-adapter";
import { collectionApi as api } from "@/lib/collection-adapter";
import { CollectionLayers } from "@/components/catalog/CollectionLayers";
import { PageShell } from "@/components/PageShell";
import { CollectionInspector } from "@/components/catalog/CollectionInspector";
import { CatalogGlobeWorkspace } from "@/components/catalog/CatalogGlobeWorkspace";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { ImageGrid } from "@/components/ui/ImageGrid";
import { Input } from "@/components/ui/input";
import { Select } from "@/components/ui/select";

const PAGE = 24;

export type CatalogQueryCriteria = {
  query: string;
  filters: CollectionFilter[];
  sort: { field: string; direction: "asc" | "desc" };
};

function operators(type: MetadataField["type"]): Array<[CollectionFilterOperator, MessageKey]> {
  if (type === "number" || type === "date") {
    return [
      ["eq", "equals"],
      ["gte", "at least"],
      ["lte", "at most"],
      ["gt", "greater than"],
      ["lt", "less than"],
      ["between", "between"],
      ["exists", "exists"],
      ["missing", "missing"],
    ];
  }
  if (type === "boolean") {
    return [
      ["eq", "equals"],
      ["exists", "exists"],
      ["missing", "missing"],
    ];
  }
  return [
    ["eq", "equals"],
    ["contains", "contains"],
    ["one_of", "one of (comma separated)"],
    ["exists", "exists"],
    ["missing", "missing"],
  ];
}

function filterLabel(filter: CollectionFilter, t: Translator) {
  const value = Array.isArray(filter.value) ? filter.value.join(", ") : String(filter.value ?? "");
  const label = [...operators("number"), ...operators("string")].find(([op]) => op === filter.op)?.[1];
  return `${filter.field} ${label ? t(label) : filter.op}${value ? ` ${value}` : ""}`;
}

export default function CollectionPage() {
  const { t, intlLocale, text: localText } = useLocale();
  const [info, setInfo] = useState<CollectionInfo | null>(null);
  const [records, setRecords] = useState<CollectionRecord[]>([]);
  const [fields, setFields] = useState<MetadataField[]>([]);
  const [nextCursor, setNextCursor] = useState<string | null>(null);
  const [total, setTotal] = useState<number | null>(null);
  const [totalState, setTotalState] = useState<"exact" | "calculating" | "error">("exact");
  const [queryId, setQueryId] = useState<string | null>(null);
  const [query, setQuery] = useState("");
  const [filters, setFilters] = useState<CollectionFilter[]>([]);
  const [sortField, setSortField] = useState("_collection_order");
  const [sortDirection, setSortDirection] = useState<"asc" | "desc">("asc");
  const [loading, setLoading] = useState(false);
  const [inspected, setInspected] = useState<CollectionRecord | null>(null);
  const [density, setDensity] = useState<"grid" | "compact" | "list">("grid");
  const [draftField, setDraftField] = useState("");
  const [draftOp, setDraftOp] = useState<CollectionFilterOperator>("eq");
  const [draftValue, setDraftValue] = useState("");
  const [filtersOpen, setFiltersOpen] = useState(false);
  const [fieldsLoading, setFieldsLoading] = useState(false);
  const [bootstrapping, setBootstrapping] = useState(true);
  const [slowPath, setSlowPath] = useState(false);
  const [sourceError, setSourceError] = useState<string | null | LocalMessage>(null);
  const [view, setView] = useState<"gallery" | "globe">("gallery");
  const [appliedCriteria, setAppliedCriteria] = useState<CatalogQueryCriteria>({
    query: "",
    filters: [],
    sort: { field: "source_id", direction: "asc" },
  });

  const loadFields = useCallback(async () => {
    if (fields.length || fieldsLoading) return;
    setFieldsLoading(true);
    try {
      const result = await api.getCollectionMetadataFields();
      setFields(result.fields);
      setDraftField((current) => current || result.fields[0]?.name || "");
    } finally {
      setFieldsLoading(false);
    }
  }, [fields.length, fieldsLoading]);

  const load = useCallback(
    async (reset: boolean) => {
      setLoading(true);
      try {
        const criteria: CatalogQueryCriteria = {
          query,
          filters,
          sort: { field: sortField, direction: sortDirection },
        };
        if (reset) setAppliedCriteria(criteria);
        const response = await api.queryCollection({
          ...criteria,
          limit: PAGE,
          cursor: reset ? null : nextCursor,
          total_mode: "async",
        });
        setRecords((previous) =>
          reset ? response.records : [...previous, ...response.records],
        );
        setNextCursor(response.next_cursor);
        setTotal(response.total);
        setTotalState(response.total_state);
        setQueryId(response.query_id);
        setSlowPath(Boolean(response.slow_path));
        if (reset) {
          setInspected((current) =>
            current && response.records.some((record) => record.id === current.id)
              ? current
              : null,
          );
        }
      } finally {
        setLoading(false);
      }
    },
    [filters, nextCursor, query, sortDirection, sortField],
  );

  useEffect(() => {
    let cancelled = false;
    const bootstrap = async () => {
      try {
        const result = await api.getCollectionBootstrap(PAGE);
        if (cancelled) return;
        setInfo(result);
        setRecords(result.records);
        setNextCursor(result.next_cursor);
        setTotal(result.total);
        setSortField(result.default_sort.field);
        setSortDirection(result.default_sort.direction);
        setAppliedCriteria({ query: "", filters: [], sort: result.default_sort });
        const search = new URLSearchParams(window.location.search);
        setView(search.get("view") === "globe" ? "globe" : "gallery");
        const sourceId = search.get("source_id");
        if (sourceId) {
          setSourceError(null);
          try {
            const inspection = await api.inspectCollectionRecord(sourceId);
            if (cancelled) return;
            setInspected(inspection.record);
            setRecords((current) =>
              current.some((record) => record.id === inspection.record.id)
                ? current
                : [inspection.record, ...current],
            );
          } catch {
            setSourceError(
              message("Collection source {p1} was not found. The collection browser remains available.", { p1: sourceId }),
            );
          }
        }
      } catch {
        if (!cancelled) setInfo(null);
      } finally {
        if (!cancelled) setBootstrapping(false);
      }
    };
    void bootstrap();
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    if (!queryId || totalState !== "calculating") return;
    let cancelled = false;
    const timer = window.setInterval(async () => {
      try {
        const status = await api.getCollectionQueryStatus(queryId);
        if (cancelled) return;
        setTotalState(status.total_state);
        if (status.total !== null) setTotal(status.total);
        if (status.total_state !== "calculating") window.clearInterval(timer);
      } catch {
        if (!cancelled) setTotalState("error");
        window.clearInterval(timer);
      }
    }, 500);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [queryId, totalState]);

  async function switchCollection(name: string) {
    setBootstrapping(true);
    try {
      await api.setActiveCollection(name);
      const response = await api.getCollectionBootstrap(PAGE);
      setInfo(response);
      setQuery("");
      setFilters([]);
      setInspected(null);
      setRecords(response.records);
      setNextCursor(response.next_cursor);
      setTotal(response.total);
      setTotalState("exact");
      setQueryId(null);
      setSortField(response.default_sort.field);
      setSortDirection(response.default_sort.direction);
      setAppliedCriteria({ query: "", filters: [], sort: response.default_sort });
      setFields([]);
      setDraftField("");
      setSlowPath(false);
    } finally {
      setBootstrapping(false);
    }
  }

  async function refreshCollection() {
    setBootstrapping(true);
    try {
      await api.refreshCollection();
      const response = await api.getCollectionBootstrap(PAGE);
      setInfo(response);
      setQuery("");
      setFilters([]);
      setRecords(response.records);
      setNextCursor(response.next_cursor);
      setTotal(response.total);
      setTotalState("exact");
      setQueryId(null);
      setSortField(response.default_sort.field);
      setSortDirection(response.default_sort.direction);
      setFields([]);
      setDraftField("");
      setAppliedCriteria({ query: "", filters: [], sort: response.default_sort });
    } finally {
      setBootstrapping(false);
    }
  }

  function addFilter() {
    const field = fields.find((item) => item.name === draftField);
    if (!field) return;
    const needsValue = !["exists", "missing"].includes(draftOp);
    if (needsValue && !draftValue.trim()) return;
    let value: unknown = draftValue;
    if (field.type === "number" && draftOp !== "between") value = Number(draftValue);
    if (field.type === "boolean") value = draftValue.trim().toLowerCase() === "true";
    if (draftOp === "between") {
      value = draftValue.split(",").map((part) =>
        field.type === "number" ? Number(part.trim()) : part.trim(),
      );
    }
    setFilters((previous) => [...previous, { field: draftField, op: draftOp, value }]);
    setDraftValue("");
  }

  const inspectedIndex = inspected
    ? records.findIndex((record) => record.id === inspected.id)
    : -1;
  const selectedField = fields.find((field) => field.name === draftField);
  const columns = {
    grid: "grid-cols-2 sm:grid-cols-3 xl:grid-cols-4",
    compact: "grid-cols-3 sm:grid-cols-4 xl:grid-cols-6",
    list: "grid-cols-1",
  }[density];

  async function inspectId(id: string) {
    const loaded = records.find((record) => record.id === id);
    if (loaded) {
      setInspected(loaded);
      return;
    }
    const detail = await api.inspectCollectionRecord(id);
    setInspected(detail.record);
  }

  function changeView(next: "gallery" | "globe") {
    setView(next);
    const url = new URL(window.location.href);
    if (next === "globe") url.searchParams.set("view", "globe");
    else url.searchParams.delete("view");
    window.history.replaceState({}, "", `${url.pathname}${url.search}${url.hash}`);
  }

  return (
    <PageShell
      title={t("Collection")}
      description={t("Browse collection layers, inspect records, and explore source imagery and metadata.")}
      actions={
        <Badge>
          {totalState === "calculating"
            ? t("Calculating total…")
            : total === null
              ? t("Total unavailable")
              : t("{p1} matching", { p1: total.toLocaleString(intlLocale) })}
        </Badge>
      }
      className="p-0"
    >
      <div
        className={
          inspected
            ? "grid h-full min-h-0 lg:grid-cols-[minmax(0,1fr)_minmax(420px,44%)]"
            : "h-full"
        }
      >
        <div className="min-h-0 overflow-y-auto p-4">
          <div className="space-y-3">
            <CollectionLayers key={info?.active ?? ""} collectionId={info?.active ?? ""} />
            <div className="flex flex-wrap items-end gap-2">
              <div>
                <label className="mb-1 block text-xs text-muted-foreground">{t("Collection")}</label>
                <Select
                  value={info?.active ?? ""}
                  onChange={(event) => switchCollection(event.target.value)}
                  className="w-44"
                >
                  {info?.active && !(info.collections ?? []).includes(info.active) && (
                    <option value={info.active}>{info.active}</option>
                  )}
                  {(info?.collections ?? []).map((collection) => (
                    <option key={collection} value={collection}>
                      {collection}
                    </option>
                  ))}
                </Select>
              </div>
              <div className="min-w-56 flex-1">
                <label className="mb-1 block text-xs text-muted-foreground">
                  {t("Search all metadata")}
                </label>
                <div className="flex">
                  <Input
                    value={query}
                    onChange={(event) => setQuery(event.target.value)}
                    onKeyDown={(event) => event.key === "Enter" && load(true)}
                    placeholder={t("Filename, sensor, location, nested metadata…")}
                    className="rounded-r-none"
                  />
                  <Button className="rounded-l-none" onClick={() => load(true)} disabled={loading}>
                    {loading ? (
                      <Loader2 className="h-4 w-4 animate-spin" />
                    ) : (
                      <Search className="h-4 w-4" />
                    )}
                  </Button>
                </div>
              </div>
              <Button
                variant={filtersOpen ? "secondary" : "outline"}
                onClick={() => {
                  setFiltersOpen((open) => !open);
                  void loadFields();
                }}
              >
                <Settings2 className="h-4 w-4" />
                {t("Filters") + " "}{filters.length ? `(${filters.length})` : ""}
              </Button>
              <Button variant="outline" size="icon" onClick={refreshCollection} title={t("Refresh")}>
                <RefreshCw className="h-4 w-4" />
              </Button>
            </div>

            {filtersOpen && (
              <div className="flex flex-wrap items-end gap-2 rounded-md border border-border p-3">
                {fieldsLoading && (
                  <div className="flex items-center gap-2 text-xs text-muted-foreground">
                    <Loader2 className="h-4 w-4 animate-spin" />
                    {t("Discovering metadata fields…")}
                  </div>
                )}
                <div className="min-w-48 flex-1">
                  <label className="mb-1 block text-xs text-muted-foreground">{t("Metadata field")}</label>
                  <Select
                    value={draftField}
                    onChange={(event) => {
                      const next = fields.find((field) => field.name === event.target.value);
                      setDraftField(event.target.value);
                      setDraftOp(next ? operators(next.type)[0][0] : "eq");
                    }}
                  >
                    {fields.map((field) => (
                      <option key={field.name} value={field.name}>
                        {field.name} ({field.type})
                      </option>
                    ))}
                  </Select>
                </div>
                <Select
                  value={draftOp}
                  onChange={(event) => setDraftOp(event.target.value as CollectionFilterOperator)}
                >
                  {operators(selectedField?.type ?? "string").map(([value, label]) => (
                    <option key={value} value={value}>
                      {label}
                    </option>
                  ))}
                </Select>
                {!["exists", "missing"].includes(draftOp) && (
                  <Input
                    value={draftValue}
                    onChange={(event) => setDraftValue(event.target.value)}
                    placeholder={draftOp === "between" ? t("comma-separated") : t("value")}
                    list="metadata-values"
                    className="w-48"
                  />
                )}
                <datalist id="metadata-values">
                  {(selectedField?.values ?? []).map((value) => (
                    <option key={value} value={value} />
                  ))}
                </datalist>
                <Button variant="outline" onClick={addFilter}>
                  <Plus className="h-4 w-4" />
                  {t("Add")}
                </Button>
              </div>
            )}

            {filters.length > 0 && (
              <div className="flex flex-wrap gap-2">
                {filters.map((filter, index) => (
                  <button
                    key={`${filter.field}-${index}`}
                    onClick={() =>
                      setFilters((previous) => previous.filter((_, item) => item !== index))
                    }
                    className="inline-flex items-center gap-1 rounded-full bg-secondary px-2 py-1 text-xs"
                  >
                    {filterLabel(filter, t)}
                    <X className="h-3 w-3" />
                  </button>
                ))}
                <Button variant="ghost" size="sm" onClick={() => setFilters([])}>
                  {t("Clear all")}
                </Button>
                <Button size="sm" onClick={() => load(true)}>
                  {t("Apply filters")}
                </Button>
              </div>
            )}

            <div className="flex flex-wrap items-center gap-2">
              <span className="text-xs text-muted-foreground">{t("Sort")}</span>
              <Select
                value={sortField}
                onFocus={() => void loadFields()}
                onChange={(event) => setSortField(event.target.value)}
                className="w-44"
              >
                <option value="source_id">{t("Source ID")}</option>
                <option value="acquired_start">{t("Acquired")}</option>
                <option value="updated_at">{t("Updated")}</option>
                {fields.map((field) => (
                  <option key={field.name} value={field.name}>
                    {field.name}
                  </option>
                ))}
              </Select>
              <Select
                value={sortDirection}
                onChange={(event) => setSortDirection(event.target.value as "asc" | "desc")}
                className="w-28"
              >
                <option value="asc">{t("Ascending")}</option>
                <option value="desc">{t("Descending")}</option>
              </Select>
              <Button variant="outline" size="sm" onClick={() => load(true)}>
                {t("Apply sort")}
              </Button>
              {(sortField !== "source_id" || sortDirection === "desc") && (
                <span className="text-xs text-amber-500">{t("This sort may take longer.")}</span>
              )}
              <div className="ml-auto flex rounded-md border border-border p-0.5" aria-label={t("Catalog view")}>
                <Button
                  variant={view === "gallery" ? "secondary" : "ghost"}
                  size="sm"
                  onClick={() => changeView("gallery")}
                >
                  <Images className="h-4 w-4" />
                  {t("Gallery")}
                </Button>
                <Button
                  variant={view === "globe" ? "secondary" : "ghost"}
                  size="sm"
                  onClick={() => changeView("globe")}
                >
                  <Globe2 className="h-4 w-4" />
                  {t("Globe")}
                </Button>
              </div>
              {view === "gallery" && <div className="flex">
                <Button
                  variant={density === "grid" ? "secondary" : "ghost"}
                  size="icon"
                  onClick={() => setDensity("grid")}
                  title={t("Grid")}
                >
                  <Grid2X2 className="h-4 w-4" />
                </Button>
                <Button
                  variant={density === "compact" ? "secondary" : "ghost"}
                  size="icon"
                  onClick={() => setDensity("compact")}
                  title={t("Compact grid")}
                >
                  <Grid2X2 className="h-3 w-3" />
                </Button>
                <Button
                  variant={density === "list" ? "secondary" : "ghost"}
                  size="icon"
                  onClick={() => setDensity("list")}
                  title={t("List")}
                >
                  <List className="h-4 w-4" />
                </Button>
              </div>}
            </div>

            {sourceError && (
              <div
                role="alert"
                className="rounded border border-amber-400/50 bg-amber-500/10 p-3 text-sm"
              >
                {localText(sourceError)}
              </div>
            )}

            {view === "gallery" && (bootstrapping ? (
              <div className={`grid gap-2 ${columns}`} aria-label={t("Loading collection")}>
                {Array.from({ length: PAGE }).map((_, index) => (
                  <div key={index} className="overflow-hidden rounded-md border border-border">
                    <div className="h-32 animate-pulse bg-muted" />
                    <div className="m-2 h-3 w-2/3 animate-pulse rounded bg-muted" />
                  </div>
                ))}
              </div>
            ) : (
              <ImageGrid
                columns={columns}
                maxConcurrent={6}
                items={records.map((record) => ({
                  id: record.id,
                  src: record.src,
                  caption: record.caption,
                }))}
                onClick={(item) =>
                  setInspected(records.find((record) => record.id === item.id) ?? null)
                }
                empty={t("No records match the current search and filters.")}
              />
            ))}

            {view === "gallery" && slowPath && (
              <p className="text-center text-xs text-muted-foreground">
                {t("This query used the compatibility scan to preserve exact results.")}
              </p>
            )}

            {view === "gallery" && nextCursor && (
              <div className="flex justify-center">
                <Button variant="outline" onClick={() => load(false)} disabled={loading}>
                  {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : t("Load more")}
                </Button>
              </div>
            )}

            <CatalogGlobeWorkspace
              active={view === "globe" && !bootstrapping}
              collection={info?.active ?? ""}
              criteria={appliedCriteria}
              onOpenDetails={setInspected}
            />
          </div>
        </div>

        {inspected && (
          <CollectionInspector
            record={inspected}
            hasPrevious={inspectedIndex > 0}
            hasNext={inspectedIndex >= 0 && inspectedIndex < records.length - 1}
            onPrevious={() => inspectedIndex > 0 && setInspected(records[inspectedIndex - 1])}
            onNext={() =>
              inspectedIndex >= 0 &&
              inspectedIndex < records.length - 1 &&
              setInspected(records[inspectedIndex + 1])
            }
            onClose={() => setInspected(null)}
            onInspectId={inspectId}
          />
        )}
      </div>
    </PageShell>
  );
}

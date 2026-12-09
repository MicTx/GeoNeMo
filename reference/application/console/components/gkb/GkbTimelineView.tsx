// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";
import { useLocale } from "@/components/locale-provider";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useQuery, keepPreviousData } from "@tanstack/react-query";
import uPlot from "uplot";
import { ExternalLink } from "lucide-react";
import { api, catalogVisualization } from "@/lib/api";
import type { components } from "@/lib/generated/schema";
import type {
  GkbCatalogQuery,
  GkbCatalogResponse,
  GkbVisualizationArtifact,
  GkbVisualizationResponse,
} from "@/lib/types";
import { useGkbSession } from "@/components/query-provider";
import { Button } from "@/components/ui/button";
import { Select } from "@/components/ui/select";
import { GkbPageControls } from "./GkbPageControls";
import { loadViewerPage, pageSize, type PageSize } from "./paging";
import { setViewUrl } from "./navigation";
import { artifactHref, artifactLabel, utcLabel as formatUtcLabel } from "./visualization-utils";

type Overview = components["schemas"]["GkbTimelineOverview"];
type Range = { from: string; before: string };
type Grouping = "none" | "project" | "producer" | "agent";
function urlRange(): Range | null {
  const p = new URLSearchParams(window.location.search);
  const from = p.get("timeline_from"),
    before = p.get("timeline_before");
  return from && before && Date.parse(before) > Date.parse(from)
    ? { from, before }
    : null;
}
function extent(data?: Overview): Range | null {
  if (!data?.full_from || !data.full_before) return null;
  return {
    from: data.full_from,
    before: new Date(
      Math.max(Date.parse(data.full_before), Date.parse(data.full_from) + 1),
    ).toISOString(),
  };
}
export function GkbTimelineView({
  data,
  request,
  onPageSize,
  active = true,
}: {
  active?: boolean;
  data?: GkbVisualizationResponse;
  request?: GkbCatalogQuery;
  onPageSize?: (size: PageSize) => void;
}) {
  return request ? (
    <TimelineExplorer
      request={request}
      active={active}
      onPageSize={onPageSize!}
    />
  ) : data ? (
    <TimelineDetails data={data} />
  ) : null;
}
function TimelineExplorer({
  request,
  onPageSize,
  active,
}: {
  active: boolean;
  request: GkbCatalogQuery;
  onPageSize: (size: PageSize) => void;
}) {
  const format = useLocale();
  const { t } = format;
  const utcLabel = (value: string | null) => formatUtcLabel(value, format);
  const session = useGkbSession();
  const [range, setRange] = useState<Range | null>(urlRange);
  const [cursor, setCursor] = useState(() =>
    new URLSearchParams(window.location.search).get("timeline_cursor"),
  );
  const base = JSON.stringify({ ...request, cursor: null });
  const [scope, setScope] = useState(base);
  useEffect(() => {
    if (base !== scope) {
      setScope(base);
      setCursor(null);
      setViewUrl({ timeline_cursor: null });
    }
  }, [base, scope]);
  const changeRange = useCallback((next: Range | null) => {
    setRange(next);
    setCursor(null);
    setViewUrl({
      timeline_from: next?.from ?? null,
      timeline_before: next?.before ?? null,
      timeline_cursor: null,
    });
  }, []);
  const overview = useQuery({
    queryKey: ["gkb", session, "timeline-overview-v1", base, range],
    queryFn: ({ signal }) =>
      api.getGkbTimelineOverview(
        {
          ...request,
          cursor: null,
          range_from: range?.from,
          range_before: range?.before,
          bucket_count: 100,
        },
        signal,
      ),
    enabled: active && session !== "pending" && scope === base,
    staleTime: 30000,
    gcTime: 300000,
    placeholderData: keepPreviousData,
  });
  // Shared creation filters and the selected interval intersect; the backend also
  // applies the inclusive shared upper bound alongside the exclusive view bound.
  const lower =
    range?.from && request.created_from
      ? Date.parse(range.from) > Date.parse(request.created_from)
        ? range.from
        : request.created_from
      : (range?.from ?? request.created_from);
  const noOverlap = Boolean(
    lower && range?.before && Date.parse(lower) >= Date.parse(range.before),
  );
  const detailRequest = {
    ...request,
    created_from: lower,
    created_before: range?.before ?? request.created_before,
    sort: "created_asc" as const,
    cursor: scope === base ? cursor : null,
  };
  const details = useQuery({
    queryKey: ["gkb", session, "timeline-details-v1", detailRequest],
    queryFn: ({ signal }) =>
      loadViewerPage(detailRequest, signal, api.searchGkbArtifacts),
    enabled: active && session !== "pending" && scope === base && !noOverlap,
    staleTime: 30000,
    gcTime: 300000,
    placeholderData: keepPreviousData,
  });
  const lastPage = useRef<{
    session: typeof session;
    data: GkbCatalogResponse;
  } | null>(null);
  const lastOverview = useRef<{
    session: typeof session;
    data: Overview;
  } | null>(null);
  useEffect(() => {
    if (details.data && !details.isPlaceholderData)
      lastPage.current = { session, data: details.data };
  }, [details.data, details.isPlaceholderData, session]);
  useEffect(() => {
    if (overview.data && !overview.isPlaceholderData)
      lastOverview.current = { session, data: overview.data };
  }, [overview.data, overview.isPlaceholderData, session]);
  const overviewData =
    overview.data ??
    (overview.isError && lastOverview.current?.session === session
      ? lastOverview.current.data
      : undefined);
  const page = noOverlap
    ? null
    : (details.data ??
      (details.isError && lastPage.current?.session === session
        ? lastPage.current.data
        : null));
  const visible = range ?? extent(overviewData);
  function navigate(scale: number, shift = 0) {
    if (!visible) return;
    const start = Date.parse(visible.from),
      end = Date.parse(visible.before),
      width = Math.max(1, end - start);
    const middle = (start + end) / 2 + shift * width,
      nextWidth = Math.max(1, width * scale);
    changeRange({
      from: new Date(middle - nextWidth / 2).toISOString(),
      before: new Date(middle + nextWidth / 2).toISOString(),
    });
  }
  const refresh = () => {
    setCursor(null);
    setViewUrl({ timeline_cursor: null });
    void overview.refetch();
    if (!cursor) void details.refetch();
  };
  const controls = (
    <GkbPageControls
      result={page}
      loading={details.isFetching}
      size={pageSize(request.limit)}
      onSize={onPageSize}
      onCursor={(value) => {
        setCursor(value);
        setViewUrl({ timeline_cursor: value });
      }}
      onRefresh={refresh}
    />
  );
  return (
    <section className="space-y-4" aria-label={t("Interactive generation timeline")}>
      <div>
        <h2 className="text-lg font-semibold">{t("Knowledge timeline")}</h2>
        <p className="text-sm text-muted-foreground">
          {t("Created/generated in UTC. Activity counts cover all matching records; event markers show the loaded detail page.")}
        </p>
      </div>
      <div className="flex flex-wrap items-center gap-2">
        <Button
          variant="outline"
          disabled={!visible}
          onClick={() => navigate(1, -1)}
        >
          {t("Previous time window")}
        </Button>
        <Button
          variant="outline"
          disabled={!visible}
          onClick={() => navigate(0.5)}
        >
          {t("Zoom in")}
        </Button>
        <Button
          variant="outline"
          disabled={!visible}
          onClick={() => navigate(2)}
        >
          {t("Zoom out")}
        </Button>
        <Button
          variant="outline"
          disabled={!visible}
          onClick={() => navigate(1, 1)}
        >
          {t("Next time window")}
        </Button>
        <Button variant="outline" onClick={() => changeRange(null)}>
          {t("Reset to full range")}
        </Button>
      </div>
      {overview.isFetching && <p role="status">{t("Loading activity counts…")}</p>}
      {overview.error && (
        <p role="alert">
          {t("{p1} Use Refresh results to retry.", { p1: overview.error.message }) + " "}
          {overviewData && t("The previous overview remains visible.")}
        </p>
      )}
      {overview.isPlaceholderData && (
        <p role="status">{t("Updating interval; previous counts remain visible.")}</p>
      )}
      {overviewData && (
        <>
          <p className="text-sm">
            {t("{p1} records in this interval ·", { p1: overviewData.matching_count }) + " "}
            {visible &&
              `${utcLabel(visible.from)} → ${utcLabel(visible.before)}`}
          </p>
          {overviewData.warnings?.map((w) => (
            <p role="status" key={w}>
              {w}
            </p>
          ))}
          <TimelineHistogram
            buckets={overviewData.buckets ?? []}
            onRange={changeRange}
          />
        </>
      )}
      {controls}
      {details.error && (
        <p role="alert">
          {t("{p1} Use Refresh results to restart paging.", { p1: details.error.message }) + " "}
          {page && t("The last loaded events remain visible.")}
        </p>
      )}
      {details.isPlaceholderData && (
        <p role="status">{t("Updating events; previous results remain visible.")}</p>
      )}
      {page?.warnings.map((w) => (
        <p role="status" key={w}>
          {w}
        </p>
      ))}
      {page ? (
        <TimelineDetails
          data={catalogVisualization(page)}
          onRange={changeRange}
          range={visible}
        />
      ) : (
        !details.isFetching && <p>{t("No records in this interval.")}</p>
      )}
      {controls}
    </section>
  );
}
export function TimelineHistogram({
  buckets,
  onRange,
}: {
  buckets: Overview["buckets"];
  onRange: (range: Range) => void;
}) {
  const format = useLocale();
  const { t } = format;
  const utcLabel = (value: string | null) => formatUtcLabel(value, format);
  const host = useRef<HTMLDivElement>(null);
  const callback = useRef(onRange);
  const legend = useRef<{ time: HTMLSpanElement; records: HTMLSpanElement } | null>(null);
  const timeLabel = t("Time");
  const recordsLabel = t("Records");
  callback.current = onRange;
  useEffect(() => {
    if (
      !host.current ||
      !buckets?.length ||
      navigator.userAgent.includes("jsdom")
    )
      return;
    const element = host.current;
    let brushedAt = 0;
    const labels = { time: document.createElement("span"), records: document.createElement("span") };
    const start = Date.parse(buckets[0].start) / 1000,
      end = Date.parse(buckets[buckets.length - 1].end) / 1000;
    const plot = new uPlot(
      {
        width: Math.max(320, element.clientWidth),
        height: 210,
        scales: {
          x: { time: true, range: () => [start, Math.max(start + 0.001, end)] },
        },
        axes: [
          {
            values: (_u, ticks) =>
              ticks.map((t) =>
                end - start < 3600
                  ? new Date(t * 1000).toISOString().slice(11, 19)
                  : end - start < 86400 * 7
                    ? new Date(t * 1000)
                        .toISOString()
                        .slice(5, 16)
                        .replace("T", " ")
                    : new Date(t * 1000).toISOString().slice(0, 10),
              ),
          },
          {},
        ],
        series: [
          { label: labels.time },
          {
            label: labels.records,
            stroke: "#76b900",
            fill: "#76b90088",
            paths: uPlot.paths.bars!({ size: [0.9, 100] }),
          },
        ],
        cursor: { drag: { x: true, y: false, setScale: false } },
        hooks: {
          setSelect: [
            (p) => {
              if (p.select.width < 4) return;
              const from = new Date(
                p.posToVal(p.select.left, "x") * 1000,
              ).toISOString();
              const before = new Date(
                p.posToVal(p.select.left + p.select.width, "x") * 1000,
              ).toISOString();
              if (Date.parse(before) > Date.parse(from)) {
                brushedAt = Date.now();
                callback.current({ from, before });
              }
            },
          ],
        },
      },
      [
        buckets.map((b) => Date.parse(b.start) / 1000),
        buckets.map((b) => b.count),
      ],
      element,
    );
    const click = () => {
      if (Date.now() - brushedAt < 500) return;
      const i = plot.cursor.idx;
      if (i != null && buckets[i])
        callback.current({ from: buckets[i].start, before: buckets[i].end });
    };
    plot.over.addEventListener("click", click);
    legend.current = labels;

    const observer = new ResizeObserver(() =>
      plot.setSize({ width: Math.max(320, element.clientWidth), height: 210 }),
    );
    observer.observe(element);
    return () => {
      observer.disconnect();
      plot.over.removeEventListener("click", click);
      legend.current = null;
      plot.destroy();
    };
  }, [buckets]);
  useEffect(() => {
    // Refill the labels when either the plot data or language changes, without recreating the plot on language changes.
    if (legend.current) {
      legend.current.time.textContent = timeLabel;
      legend.current.records.textContent = recordsLabel;
    }
  }, [buckets, timeLabel, recordsLabel]);
  return (
    <div className="rounded-lg border border-border p-3">
      <div
        ref={host}
        aria-label={t("Record activity histogram in UTC")}
        role="img"
      />
      <p className="text-xs text-muted-foreground">
        {t("Click a bar or drag across the overview to inspect an interval. Time labels are UTC.")}
      </p>
      <details>
        <summary className="cursor-pointer text-sm">
          {t("Accessible activity intervals")}
        </summary>
        <ul className="max-h-48 overflow-auto">
          {(buckets ?? []).map((b) => (
            <li key={b.start}>
              <button
                type="button"
                className="text-left text-xs underline focus-visible:ring-2"
                onClick={() => onRange({ from: b.start, before: b.end })}
              >
                {t("{p1} → {p2}: {p3} records", { p1: utcLabel(b.start), p2: utcLabel(b.end), p3: b.count })}
              </button>
            </li>
          ))}
        </ul>
      </details>
    </div>
  );
}
function TimelineDetails({
  data,
  onRange,
  range,
}: {
  data: GkbVisualizationResponse;
  onRange?: (range: Range) => void;
  range?: Range | null;
}) {
  const format = useLocale();
  const { t } = format;
  const utcLabel = (value: string | null) => formatUtcLabel(value, format);
  const [grouping, setGrouping] = useState<Grouping>(
    () =>
      (new URLSearchParams(window.location.search).get(
        "timeline_group",
      ) as Grouping) || "none",
  );
  const [selected, setSelected] = useState<string | null>(null);
  const items = useMemo(
    () =>
      data.artifacts
        .filter(
          (a) => a.created_at && Number.isFinite(Date.parse(a.created_at)),
        )
        .sort(
          (a, b) =>
            Date.parse(a.created_at!) - Date.parse(b.created_at!) ||
            a.artifact_id.localeCompare(b.artifact_id),
        ),
    [data.artifacts],
  );
  useEffect(() => {
    if (selected && !items.some((a) => a.artifact_id === selected))
      setSelected(null);
  }, [items, selected]);
  const label = (a: GkbVisualizationArtifact) =>
    grouping === "project"
      ? a.project_id
      : grouping === "producer"
        ? a.producer || "Producer not recorded"
        : grouping === "agent"
          ? a.agent || "Agent not recorded"
          : "All loaded artifacts";
  const groups = [...new Set(items.map(label))].sort();
  const minimum = range
    ? Date.parse(range.from)
    : items.length
      ? Date.parse(items[0].created_at!)
      : 0;
  const maximum = range
    ? Date.parse(range.before)
    : items.length
      ? Date.parse(items[items.length - 1].created_at!)
      : 1;
  const span = Math.max(1, maximum - minimum);
  const clusters = new Map<string, GkbVisualizationArtifact[]>();
  for (const a of items) {
    const key = `${label(a)}:${Math.min(59, Math.max(0, Math.floor(((Date.parse(a.created_at!) - minimum) / span) * 60)))}`;
    clusters.set(key, [...(clusters.get(key) ?? []), a]);
  }
  const selectedArtifact = items.find((a) => a.artifact_id === selected);
  function selectCluster(values: GkbVisualizationArtifact[]) {
    if (
      values.length === 1 ||
      !onRange ||
      values.every((a) => a.created_at === values[0].created_at)
    ) {
      setSelected(values[0].artifact_id);
      return;
    }
    const first = Date.parse(values[0].created_at!),
      last = Date.parse(values[values.length - 1].created_at!);
    onRange({
      from: new Date(first).toISOString(),
      before: new Date(Math.max(first + 1, last + 1)).toISOString(),
    });
  }
  return (
    <div className="space-y-4">
      <label className="flex items-center gap-2 text-sm">
        {t("Group by") + " "}
        <Select
          value={grouping}
          onChange={(e) => {
            setGrouping(e.target.value as Grouping);
            setViewUrl({ timeline_group: e.target.value });
          }}
        >
          <option value="none">{t("No grouping")}</option>
          <option value="project">{t("Project")}</option>
          <option value="producer">{t("Producer")}</option>
          <option value="agent">{t("Agent")}</option>
        </Select>
      </label>
      <p className="text-xs text-muted-foreground">
        {t("{p1} timed / {p2} loaded · Created/generated UTC", { p1: items.length, p2: data.artifacts.length })}
      </p>
      {items.length > 0 && (
        <div className="overflow-auto rounded-lg border border-border">
          <svg
            role="group"
            aria-label={t("Selectable report events")}
            viewBox={`0 0 900 ${Math.max(180, groups.length * 65 + 55)}`}
            className="min-w-[44rem] w-full"
          >
            {groups.map((group, i) => (
              <g key={group}>
                <text
                  x={8}
                  y={40 + i * 65}
                  className="fill-foreground text-[11px]"
                >
                  {group.slice(0, 20)}
                </text>
                <line
                  x1={150}
                  x2={875}
                  y1={40 + i * 65}
                  y2={40 + i * 65}
                  className="stroke-border"
                />
              </g>
            ))}
            {[...clusters.entries()].map(([key, values]) => {
              const a = values[0],
                x = 150 + ((Date.parse(a.created_at!) - minimum) / span) * 725,
                y = 40 + groups.indexOf(label(a)) * 65;
              return (
                <g
                  key={key}
                  role="button"
                  tabIndex={0}
                  aria-label={
                    values.length > 1
                      ? t("{p1} reports near {p2}", { p1: values.length, p2: utcLabel(a.created_at) })
                      : artifactLabel(a)
                  }
                  onClick={() => selectCluster(values)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      selectCluster(values);
                    }
                  }}
                  className="cursor-pointer focus-visible:outline focus-visible:outline-2 focus-visible:outline-primary"
                >
                  <circle
                    cx={x}
                    cy={y}
                    r={
                      values.length > 1
                        ? 12
                        : selected === a.artifact_id
                          ? 8
                          : 5
                    }
                    className="fill-primary stroke-background"
                  />
                  {values.length > 1 && (
                    <text
                      x={x}
                      y={y + 4}
                      textAnchor="middle"
                      className="fill-primary-foreground text-[10px]"
                    >
                      {values.length}
                    </text>
                  )}
                  <title>{values.map(artifactLabel).join(", ")}</title>
                </g>
              );
            })}
            <text
              x={150}
              y={groups.length * 65 + 30}
              className="fill-muted-foreground text-[10px]"
            >
              {utcLabel(new Date(minimum).toISOString())}
            </text>
            <text
              x={875}
              y={groups.length * 65 + 30}
              textAnchor="end"
              className="fill-muted-foreground text-[10px]"
            >
              {utcLabel(new Date(maximum).toISOString())}
            </text>
          </svg>
        </div>
      )}
      {selectedArtifact && (
        <aside
          aria-label={t("Selected report")}
          className="rounded-lg border border-primary p-3"
        >
          <h3 className="font-semibold">{artifactLabel(selectedArtifact)}</h3>
          <p>{selectedArtifact.summary}</p>
          <p className="text-xs">
            {t("Created/generated: {p1} · Committed: {p2} · Valid: {p3} → {p4}", { p1: utcLabel(selectedArtifact.created_at), p2: utcLabel(selectedArtifact.committed_at), p3: utcLabel(selectedArtifact.valid_time.from), p4: utcLabel(selectedArtifact.valid_time.to) })}
          </p>
          <a
            className="text-primary underline"
            href={artifactHref(selectedArtifact.artifact_id)}
          >
            {t("Open selected report")}
          </a>
        </aside>
      )}
      <h3 className="font-medium">{t("Chronological artifact list")}</h3>
      {!items.length && (
        <p>{t("No loaded artifacts have a usable creation timestamp.")}</p>
      )}
      <ol
        className="grid gap-2 md:grid-cols-2"
        aria-label={t("Selectable chronological artifacts")}
      >
        {items.map((a) => (
          <li
            key={a.artifact_id}
            className={`rounded-lg border p-3 text-sm ${selected === a.artifact_id ? "border-primary" : "border-border"}`}
          >
            <button
              type="button"
              aria-pressed={selected === a.artifact_id}
              className="w-full text-left focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
              onClick={() => setSelected(a.artifact_id)}
            >
              <span className="font-medium">{artifactLabel(a)}</span>
              <span className="block text-xs text-muted-foreground">
                {utcLabel(a.created_at)}
                {grouping !== "none" && ` · ${label(a)}`}
              </span>
            </button>
            <a
              href={artifactHref(a.artifact_id)}
              target="_blank"
              rel="noopener noreferrer"
              className="mt-2 inline-flex items-center gap-1 text-xs text-primary hover:underline"
            >
              {t("Open artifact") + " "}<ExternalLink className="h-3 w-3" />
            </a>
          </li>
        ))}
      </ol>
    </div>
  );
}

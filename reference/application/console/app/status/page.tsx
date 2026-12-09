// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import { useLocale } from "@/components/locale-provider";
import { useCallback, useEffect, useMemo, useState } from "react";
import { AlertTriangle, CheckCircle2, CircleHelp, Loader2, RefreshCw, XCircle } from "lucide-react";
import { statusTelemetryApi as api } from "@/lib/status-telemetry-api";
import type {
  ServiceHealthState,
  StatusContainer,
  StatusIncident,
  StatusService,
  StatusServiceHistory,
  StatusSummary,
  StatusWindow,
} from "@/lib/types";
import { PageLink } from "@/components/capability-gate";
import { stateLabel } from "@/lib/i18n/states";
import type { LocaleFormat } from "@/lib/i18n/messages";
import { PageShell } from "@/components/PageShell";
import { GpuPanel } from "@/components/status/GpuPanel";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";

const WINDOWS: StatusWindow[] = ["24h", "7d", "30d"];
const CACHE_VERSION = 1;

interface CachedSummary {
  version: number;
  cached_at: string;
  summary: StatusSummary;
}

const stateStyles: Record<ServiceHealthState, string> = {
  ready: "border-green-500/40 text-green-600 dark:text-green-400",
  degraded: "border-amber-500/40 text-amber-600 dark:text-amber-400",
  failed: "border-destructive/50 text-destructive",
  unknown: "border-border text-muted-foreground",
  disabled: "border-border text-muted-foreground",
};

const segmentStyles: Record<ServiceHealthState, string> = {
  ready: "bg-green-500",
  degraded: "bg-amber-500",
  failed: "bg-destructive",
  unknown: "bg-muted-foreground/30",
  disabled: "bg-muted-foreground/20",
};

function cacheKey(namespace: string, window: StatusWindow) {
  return `${namespace}:status-summary:v${CACHE_VERSION}:${window}`;
}

function readCachedSummary(namespace: string, window: StatusWindow): CachedSummary | null {
  try {
    const value = JSON.parse(
      sessionStorage.getItem(cacheKey(namespace, window)) ?? "null",
    ) as CachedSummary;
    if (
      value?.version !== CACHE_VERSION ||
      typeof value.cached_at !== "string" ||
      !Array.isArray(value.summary?.containers)
    ) {
      return null;
    }
    return value;
  } catch {
    return null;
  }
}

function writeCachedSummary(namespace: string, window: StatusWindow, summary: StatusSummary) {
  const value: CachedSummary = {
    version: CACHE_VERSION,
    cached_at: new Date().toISOString(),
    summary,
  };
  sessionStorage.setItem(cacheKey(namespace, window), JSON.stringify(value));
}

function percent(value: number | null, number: LocaleFormat["number"]) {
  return value == null ? "—" : number(value, { style: "percent", maximumFractionDigits: 1 });
}

function StateIcon({ state }: { state: ServiceHealthState }) {
  if (state === "ready") return <CheckCircle2 className="h-4 w-4 text-green-500" />;
  if (state === "degraded") return <AlertTriangle className="h-4 w-4 text-amber-500" />;
  if (state === "failed") return <XCircle className="h-4 w-4 text-destructive" />;
  return <CircleHelp className="h-4 w-4 text-muted-foreground" />;
}

function StateBadge({ state }: { state: ServiceHealthState }) {
  const { t } = useLocale();
  return <Badge className={stateStyles[state]}>{stateLabel(state, t)}</Badge>;
}

function logsHref(
  logsServiceId: string,
  summary: StatusSummary,
  investigationRange: { from: string; to: string } | null,
) {
  const end = new Date(summary.generated_at);
  const hours = summary.window === "24h" ? 24 : summary.window === "7d" ? 24 * 7 : 24 * 30;
  const start = new Date(end.getTime() - hours * 60 * 60 * 1000);
  const query = new URLSearchParams({
    service_id: logsServiceId,
    from: investigationRange?.from ?? start.toISOString(),
    to: investigationRange?.to ?? end.toISOString(),
  });
  return `/telemetry?${query}`;
}

function ServiceButton({
  service,
  selected,
  onSelect,
}: {
  service: StatusService;
  selected: boolean;
  onSelect: () => void;
}) {
  const { t } = useLocale();
  const state = service.enabled ? service.state : "disabled";
  return (
    <button
      aria-label={t("{p1}: {p2}", { p1: service.display_name, p2: stateLabel(state, t) })}
      className={`flex min-w-0 items-center gap-1.5 rounded-md border px-2 py-1.5 text-left text-xs transition-colors ${
        selected
          ? "border-primary bg-accent text-accent-foreground"
          : "border-border bg-background hover:bg-accent/50"
      }`}
      title={t("{p1} · {p2} · {p3}", { p1: service.display_name, p2: stateLabel(state, t), p3: service.detail })}
      type="button"
      onClick={onSelect}
    >
      <StateIcon state={state} />
      <span className="min-w-0 flex-1 truncate font-medium">{service.display_name}</span>
      <span className="shrink-0 text-[10px] uppercase text-muted-foreground">{stateLabel(state, t)}</span>
    </button>
  );
}

function ServiceGroup({
  container,
  selectedService,
  onSelect,
}: {
  container: StatusContainer;
  selectedService: string;
  onSelect: (serviceId: string) => void;
}) {
  const { t } = useLocale();
  return (
    <section
      className="min-w-0 rounded-md border border-border p-2"
      data-testid={`service-group-${container.container_id}`}
    >
      <div className="mb-1.5 flex items-center justify-between gap-2">
        <p className="truncate text-xs font-semibold">{container.display_name}</p>
        <span className={`text-[10px] uppercase ${stateStyles[container.state]}`}>
          {stateLabel(container.state, t)}
        </span>
      </div>
      <div className="grid gap-1">
        {container.services.map((service) => (
          <ServiceButton
            key={service.service_id}
            service={service}
            selected={selectedService === service.service_id}
            onSelect={() => onSelect(service.service_id)}
          />
        ))}
      </div>
    </section>
  );
}

function Timeline({ history }: { history: StatusServiceHistory }) {
  const { t, intlLocale, number } = useLocale();
  if (!history.timeline.length) {
    return <p className="text-sm text-muted-foreground">{t("No observations in this window.")}</p>;
  }
  const windowStart = Math.min(...history.timeline.map((segment) => Date.parse(segment.start)));
  const windowEnd = Math.max(...history.timeline.map((segment) => Date.parse(segment.end)));
  const duration = Math.max(1, windowEnd - windowStart);

  return (
    <div>
      <div
        aria-label={t("{p1} health timeline", { p1: history.service_id })}
        className="flex h-5 overflow-hidden rounded bg-muted"
      >
        {history.timeline.map((segment, index) => {
          const width = Math.max(
            0.5,
            ((Date.parse(segment.end) - Date.parse(segment.start)) / duration) * 100,
          );
          return (
            <div
              key={`${segment.start}-${index}`}
              className={segmentStyles[segment.state]}
              style={{ width: `${width}%` }}
              title={t("{p1}: {p2} – {p3}", { p1: stateLabel(segment.state, t), p2: new Date(segment.start).toLocaleString(intlLocale), p3: new Date(segment.end).toLocaleString(intlLocale) })}
            />
          );
        })}
      </div>
      <div className="mt-2 flex flex-wrap gap-3 text-xs text-muted-foreground">
        {(["ready", "degraded", "failed", "unknown", "disabled"] as ServiceHealthState[]).map((state) => (
          <span key={state} className="flex items-center gap-1">
            <span className={`h-2 w-2 rounded-full ${segmentStyles[state]}`} />
            {stateLabel(state, t)} {percent(history.proportions[state], number)}
          </span>
        ))}
      </div>
    </div>
  );
}

export default function StatusPage() {
  const { t, intlLocale, number } = useLocale();
  const [statusWindow, setStatusWindow] = useState<StatusWindow>("24h");
  const [summary, setSummary] = useState<StatusSummary | null>(null);
  const [selectedService, setSelectedService] = useState("");
  const [history, setHistory] = useState<StatusServiceHistory | null>(null);
  const [incidents, setIncidents] = useState<StatusIncident[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [cachedAt, setCachedAt] = useState<string | null>(null);
  const [cacheNamespace, setCacheNamespace] = useState<string | null>();
  const [investigationRange, setInvestigationRange] = useState<{
    from: string;
    to: string;
  } | null>(null);

  useEffect(() => {
    const query = new URLSearchParams(globalThis.window.location.search);
    const requestedWindow = query.get("window");
    const from = Date.parse(query.get("from") ?? "");
    const to = Date.parse(query.get("to") ?? "");
    const hasValidRange = Number.isFinite(from) && Number.isFinite(to) && to > from;
    if (hasValidRange) {
      setInvestigationRange({
        from: new Date(from).toISOString(),
        to: new Date(to).toISOString(),
      });
    }
    if (WINDOWS.includes(requestedWindow as StatusWindow)) {
      setStatusWindow(requestedWindow as StatusWindow);
    } else if (hasValidRange) {
      const hours = (to - from) / (60 * 60 * 1000);
      setStatusWindow(hours <= 24 ? "24h" : hours <= 24 * 7 ? "7d" : "30d");
    }
    setSelectedService(query.get("service_id") ?? "");
  }, []);

  useEffect(() => {
    void api.getConsoleCacheNamespace().then(setCacheNamespace).catch(() => setCacheNamespace(null));
  }, []);

  const refresh = useCallback(async () => {
    setLoading(true);
    try {
      const nextSummary = await api.getStatusSummary(statusWindow);
      setSummary(nextSummary);
      setCachedAt(null);
      setError(null);
      if (cacheNamespace) writeCachedSummary(cacheNamespace, statusWindow, nextSummary);
      const available = nextSummary.containers.flatMap((container) => container.services);
      setSelectedService((current) =>
        current && available.some((service) => service.service_id === current)
          ? current
          : (available.find((service) => service.enabled)?.service_id ?? ""),
      );
    } catch (cause) {
      const cached = cacheNamespace ? readCachedSummary(cacheNamespace, statusWindow) : null;
      if (cached) {
        setSummary(cached.summary);
        setCachedAt(cached.cached_at);
      }
      setError(`Live status is unavailable: ${String(cause)}`);
    } finally {
      setLoading(false);
    }
  }, [cacheNamespace, statusWindow]);

  useEffect(() => {
    if (cacheNamespace === undefined) return;
    const cached = cacheNamespace ? readCachedSummary(cacheNamespace, statusWindow) : null;
    setSummary(cached?.summary ?? null);
    setCachedAt(cached?.cached_at ?? null);
    setHistory(null);
    void refresh();
  }, [cacheNamespace, refresh, statusWindow]);

  useEffect(() => {
    const timer = globalThis.window.setInterval(() => void refresh(), 60_000);
    return () => globalThis.window.clearInterval(timer);
  }, [refresh]);

  useEffect(() => {
    if (!selectedService) {
      setHistory(null);
      return;
    }
    void Promise.all([
      api.getStatusHistory(selectedService, statusWindow),
      api.getStatusIncidents({ service_id: selectedService, limit: 20 }),
    ])
      .then(([nextHistory, nextIncidents]) => {
        setHistory(nextHistory);
        setIncidents(nextIncidents.items);
      })
      .catch(() => {
        setHistory(null);
        setIncidents([]);
      });
  }, [selectedService, statusWindow]);

  const serviceCount = useMemo(
    () => summary?.containers.reduce((total, container) => total + container.services.length, 0) ?? 0,
    [summary],
  );
  const selectedServiceDefinition = useMemo(
    () =>
      summary?.containers
        .flatMap((container) => container.services)
        .find((service) => service.service_id === selectedService) ?? null,
    [selectedService, summary],
  );
  const containerColumns = useMemo(() => {
    const columns: [StatusContainer[], StatusContainer[]] = [[], []];
    summary?.containers.forEach((container, index) => {
      columns[index % 2].push(container);
    });
    return columns;
  }, [summary]);

  return (
    <PageShell
      title={t("Status")}
      description={t("Observed service health, availability, and incident history.")}
      actions={
        <>
          <div className="flex rounded-md border border-border p-0.5">
            {WINDOWS.map((option) => (
              <Button
                key={option}
                variant={statusWindow === option ? "default" : "ghost"}
                size="sm"
                onClick={() => setStatusWindow(option)}
              >
                {option}
              </Button>
            ))}
          </div>
          <Button variant="outline" size="sm" onClick={() => void refresh()} disabled={loading}>
            {loading ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <RefreshCw className="h-4 w-4" />
            )}
            {t("Refresh")}
          </Button>
        </>
      }
    >
      <div className="space-y-4">
        <GpuPanel />
        {error && (
          <div role="alert" className="rounded-md border border-amber-500/50 bg-amber-500/5 p-3 text-sm">
            <p>{error}</p>
            {cachedAt && (
              <p className="mt-1 text-xs">
                {t("Showing the last saved view from {p1}; it is not current.", { p1: new Date(cachedAt).toLocaleString(intlLocale) })}
              </p>
            )}
          </div>
        )}

        {summary ? (
          <>
            <div className="grid gap-2 sm:grid-cols-2 xl:grid-cols-5">
              <Card>
                <CardHeader className="p-3 pb-1">
                  <CardTitle className="text-xs">{t("Environment")}</CardTitle>
                </CardHeader>
                <CardContent className="p-3 pt-0">
                  <StateBadge state={summary.environment_state} />
                </CardContent>
              </Card>
              <Card>
                <CardHeader className="p-3 pb-1">
                  <CardTitle className="text-xs">{t("Availability")}</CardTitle>
                </CardHeader>
                <CardContent className="p-3 pt-0 text-lg font-semibold">
                  {percent(summary.availability, number)}
                </CardContent>
              </Card>
              <Card>
                <CardHeader className="p-3 pb-1">
                  <CardTitle className="text-xs">{t("Coverage")}</CardTitle>
                </CardHeader>
                <CardContent className="p-3 pt-0 text-lg font-semibold">
                  {percent(summary.coverage, number)}
                </CardContent>
              </Card>
              <Card>
                <CardHeader className="p-3 pb-1">
                  <CardTitle className="text-xs">{t("Services")}</CardTitle>
                </CardHeader>
                <CardContent className="p-3 pt-0 text-lg font-semibold">
                  {serviceCount}
                </CardContent>
              </Card>
              <Card>
                <CardHeader className="p-3 pb-1">
                  <CardTitle className="text-xs">{t("Monitor")}</CardTitle>
                </CardHeader>
                <CardContent className="flex items-center gap-2 p-3 pt-0">
                  <StateBadge state={summary.monitor.stale ? "unknown" : summary.monitor.state} />
                  <p className="text-xs text-muted-foreground">
                    {summary.monitor.last_cycle_at
                      ? `${t(summary.monitor.stale ? "Stale" : "Sampled")} ${new Date(summary.monitor.last_cycle_at).toLocaleTimeString(intlLocale)}`
                      : t("No completed cycle")}
                  </p>
                </CardContent>
              </Card>
            </div>

            <Card>
              <CardContent className="flex flex-col gap-2 p-3 lg:flex-row lg:items-center">
                <p className="shrink-0 text-xs font-medium">{t("State distribution")}</p>
                <div
                  aria-label={t("Environment state distribution")}
                  className="flex h-2 flex-1 overflow-hidden rounded bg-muted"
                >
                  {(["ready", "degraded", "failed", "unknown", "disabled"] as ServiceHealthState[]).map(
                    (state) =>
                      summary.proportions[state] > 0 && (
                        <div
                          key={state}
                          className={segmentStyles[state]}
                          style={{ width: `${summary.proportions[state] * 100}%` }}
                          title={t("{p1}: {p2}", { p1: stateLabel(state, t), p2: percent(summary.proportions[state], number) })}
                        />
                      ),
                  )}
                </div>
                <div className="flex shrink-0 flex-wrap gap-2 text-[10px] text-muted-foreground">
                  {(["ready", "degraded", "failed", "unknown", "disabled"] as ServiceHealthState[]).map(
                    (state) => (
                      <span key={state} className="flex items-center gap-1">
                        <span className={`h-2 w-2 rounded-full ${segmentStyles[state]}`} />
                        {stateLabel(state, t)} {percent(summary.proportions[state], number)}
                      </span>
                    ),
                  )}
                </div>
              </CardContent>
            </Card>

            <Card>
              <CardHeader className="flex-row items-center justify-between p-3 pb-2">
                <div>
                  <CardTitle>{t("Live services")}</CardTitle>
                  <p className="mt-0.5 text-xs text-muted-foreground">
                    {t("Select a service for details and history.")}
                  </p>
                </div>
                <Badge>{serviceCount}</Badge>
              </CardHeader>
              <CardContent className="grid items-start gap-2 p-3 pt-0 md:grid-cols-2">
                {containerColumns.map((containers, columnIndex) => (
                  <div
                    key={columnIndex}
                    className="grid content-start gap-2"
                    data-testid={`service-column-${columnIndex}`}
                  >
                    {containers.map((container) => (
                      <ServiceGroup
                        key={container.container_id}
                        container={container}
                        selectedService={selectedService}
                        onSelect={setSelectedService}
                      />
                    ))}
                  </div>
                ))}
              </CardContent>
            </Card>

            <div className="grid gap-4 xl:grid-cols-[minmax(0,3fr)_minmax(22rem,2fr)]">
              <Card>
                <CardHeader className="flex-row items-start justify-between">
                  <div>
                    <CardTitle>
                      {selectedServiceDefinition?.display_name ?? t("Service history")}
                    </CardTitle>
                    {selectedServiceDefinition && (
                      <p className="mt-1 font-mono text-xs text-muted-foreground">
                        {selectedServiceDefinition.service_id} ·{" "}
                        {selectedServiceDefinition.required ? t("required") : t("optional")}
                      </p>
                    )}
                  </div>
                  {selectedServiceDefinition && (
                    <StateBadge state={selectedServiceDefinition.enabled ? selectedServiceDefinition.state : "disabled"} />
                  )}
                </CardHeader>
                <CardContent className="space-y-4">
                  {selectedServiceDefinition && (
                    <div className="space-y-1 text-sm">
                      <p>{selectedServiceDefinition.detail}</p>
                      <p className="text-xs text-muted-foreground">
                        {selectedServiceDefinition.observed_at
                          ? t("Observed {p1}", { p1: new Date(selectedServiceDefinition.observed_at).toLocaleString(intlLocale) })
                          : t("Not yet observed")}
                        {selectedServiceDefinition.latency_ms != null
                          ? t("· {p1} ms", { p1: Math.round(selectedServiceDefinition.latency_ms) })
                          : ""}
                      </p>
                      {selectedServiceDefinition.logs_service_id && (
                        <PageLink
                          className="inline-block text-xs text-primary hover:underline"
                          href={logsHref(
                            selectedServiceDefinition.logs_service_id,
                            summary,
                            investigationRange,
                          )}
                        >
                          {t("View related telemetry")}
                        </PageLink>
                      )}
                    </div>
                  )}
                  {history ? (
                    <>
                      <div className="flex gap-4 text-sm">
                        <span>{t("Availability:") + " "}{percent(history.availability, number)}</span>
                        <span>{t("Coverage:") + " "}{percent(history.coverage, number)}</span>
                      </div>
                      <Timeline history={history} />
                      {history.events.length > 0 && (
                        <div>
                          <h3 className="mb-2 text-xs font-semibold uppercase text-muted-foreground">
                            {t("Operational events")}
                          </h3>
                          <ul className="space-y-2 text-xs">
                            {history.events.map((event, index) => (
                              <li key={event.id || `${event.occurred_at}-${index}`}>
                                {new Date(event.occurred_at).toLocaleString(intlLocale)} · {event.event_type}
                                {event.outcome ? ` · ${event.outcome}` : ""}
                              </li>
                            ))}
                          </ul>
                        </div>
                      )}
                    </>
                  ) : (
                    <p className="text-sm text-muted-foreground">
                      {selectedService ? t("History unavailable.") : t("Select a service.")}
                    </p>
                  )}
                </CardContent>
              </Card>

              <div className="space-y-4">
                <Card>
                  <CardHeader><CardTitle>{t("Recent incidents")}</CardTitle></CardHeader>
                  <CardContent>
                    {incidents.length ? (
                      <ul className="space-y-3 text-sm">
                        {incidents.map((incident) => (
                          <li key={incident.incident_id} className="rounded-md border border-border p-3">
                            <div className="flex items-center justify-between">
                              <span className="font-medium">{incident.service_id}</span>
                              <Badge className={stateStyles[incident.worst_state]}>
                                {incident.status}
                              </Badge>
                            </div>
                            <p className="mt-1 text-xs text-muted-foreground">
                              {t("Opened {p1}", { p1: new Date(incident.opened_at).toLocaleString(intlLocale) })}
                              {incident.recovered_at
                                ? t("· recovered {p1}", { p1: new Date(incident.recovered_at).toLocaleString(intlLocale) })
                                : ""}
                            </p>
                          </li>
                        ))}
                      </ul>
                    ) : (
                      <p className="text-sm text-muted-foreground">{t("No incidents found.")}</p>
                    )}
                  </CardContent>
                </Card>
              </div>
            </div>
          </>
        ) : (
          <Card>
            <CardContent className="pt-4 text-sm text-muted-foreground">
              {loading ? t("Loading service health…") : t("No service health is available.")}
            </CardContent>
          </Card>
        )}
      </div>
    </PageShell>
  );
}

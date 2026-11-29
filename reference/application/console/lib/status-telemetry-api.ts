// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { api } from "@/lib/api";
import { cacheNamespace } from "@/lib/runtime";
import type {
  Discovery,
  ErrorLogDetail,
  ErrorLogSummary,
  Incident,
  PageResult,
  Service,
  ServiceHealthState,
  Status,
  StatusHistory,
  StatusIncidentPage,
  StatusEvent,
  StatusProportions,
  StatusService,
  StatusServiceHistory,
  StatusSummary,
  StatusWindow,
  TelemetryItem,
} from "@/lib/types";

const WINDOW_MS: Record<StatusWindow, number> = {
  "24h": 24 * 60 * 60 * 1000,
  "7d": 7 * 24 * 60 * 60 * 1000,
  "30d": 30 * 24 * 60 * 60 * 1000,
};
const STATES: ServiceHealthState[] = ["ready", "degraded", "failed", "unknown", "disabled"];
const LAST_SERVER_IDENTITY_PREFIX = "geonemo-services:last-server-identity:";
const SERVICE_GROUPS: Record<string, { id: string; name: string }> = {
  "geonemo-services-api": { id: "services-api", name: "GeoNeMo Services API" },
  "gkb-writer-set": { id: "services-api", name: "GeoNeMo Services API" },
  "telemetry-postgres": { id: "postgres", name: "PostgreSQL" },
  "gkb-postgres": { id: "postgres", name: "PostgreSQL" },
  "catalog-postgres": { id: "postgres", name: "PostgreSQL" },
};

function emptyProportions(): StatusProportions {
  return { ready: 0, degraded: 0, failed: 0, unknown: 0, disabled: 0 };
}

function proportions(values: Partial<StatusProportions> | undefined, fallback: ServiceHealthState): StatusProportions {
  const result = emptyProportions();
  for (const state of STATES) result[state] = Math.max(0, Number(values?.[state] ?? 0));
  const total = STATES.reduce((sum, state) => sum + result[state], 0);
  if (!total) result[fallback] = 1;
  else for (const state of STATES) result[state] /= total;
  return result;
}

function statusService(service: Service): StatusService {
  const group = SERVICE_GROUPS[service.service_id] ?? {
    id: service.service_id,
    name: service.display_name,
  };
  return {
    service_id: service.service_id,
    display_name: service.display_name,
    container_id: group.id,
    container_name: group.name,
    state: service.state,
    required: service.required,
    enabled: service.enabled,
    observed_at: service.observed_at ?? null,
    latency_ms: service.latency_ms ?? null,
    detail: service.detail,
    probe_kind: "service",
    logs_service_id: service.logs_service_id ?? service.service_id,
    coverage: service.coverage ?? 0,
    availability: service.availability ?? null,
    proportions: proportions(service.proportions, service.enabled ? service.state : "disabled"),
  };
}

function rollup(services: StatusService[]): ServiceHealthState {
  const enabled = services.filter((service) => service.enabled);
  if (!enabled.length) return "disabled";
  if (enabled.some((service) => service.required && service.state === "failed")) return "failed";
  if (enabled.some((service) => service.state === "unknown")) return "unknown";
  if (enabled.some((service) => service.state === "degraded" || service.state === "failed")) {
    return "degraded";
  }
  return "ready";
}

export function adaptStatusSummary(raw: Status): StatusSummary {
  const services = raw.services.map(statusService);
  const aggregate = emptyProportions();
  for (const service of services) {
    for (const state of STATES) aggregate[state] += service.proportions[state];
  }
  const total = Math.max(1, services.length);
  for (const state of STATES) aggregate[state] /= total;
  const enabled = services.filter((service) => service.enabled);
  const coverage = enabled.length
    ? enabled.reduce((sum, service) => sum + service.coverage, 0) / enabled.length
    : 0;
  const observedWeight = enabled.reduce((sum, service) => sum + service.coverage, 0);
  const readyWeight = enabled.reduce(
    (sum, service) => sum + (service.availability ?? 0) * service.coverage,
    0,
  );
  const grouped = new Map<string, StatusService[]>();
  for (const service of services) {
    const members = grouped.get(service.container_id) ?? [];
    members.push(service);
    grouped.set(service.container_id, members);
  }
  return {
    window: raw.window,
    generated_at: raw.generated_at,
    store_available: true,
    monitor: {
      state: raw.monitor_stale ? "unknown" : raw.status,
      last_cycle_at: raw.last_cycle_at ?? null,
      stale: raw.monitor_stale,
    },
    environment_state: raw.status,
    coverage,
    availability: observedWeight ? readyWeight / observedWeight : null,
    proportions: aggregate,
    containers: [...grouped.entries()].map(([containerId, members]) => ({
      container_id: containerId,
      display_name: members[0].container_name,
      state: rollup(members),
      required: members.some((service) => service.enabled && service.required),
      services: members,
    })),
  };
}

export function adaptStatusHistory(
  raw: StatusHistory,
  window: StatusWindow,
  events: StatusEvent[],
): StatusServiceHistory {
  return {
    service_id: raw.service_id,
    display_name: raw.service_id,
    window,
    generated_at: raw.window_end,
    coverage: raw.coverage,
    availability: raw.availability,
    proportions: proportions(raw.proportions, "unknown"),
    timeline: raw.timeline,
    incidents: [],
    events,
  };
}

function queryString(filters: Record<string, string | number | undefined>) {
  const query = new URLSearchParams();
  for (const [key, value] of Object.entries(filters)) {
    if (value !== undefined && value !== "") query.set(key, String(value));
  }
  return query;
}

function rememberServerIdentity(key: string, identity: string) {
  try {
    localStorage.setItem(key, identity);
  } catch {
    // Live status remains usable when browser persistence is unavailable.
  }
}

function lastServerIdentity(key: string): string | null {
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
}

export const statusTelemetryApi = {
  async getConsoleCacheNamespace() {
    const response = await fetch("/api/config", { cache: "no-store" });
    if (!response.ok) throw new Error("console environment is unavailable");
    const config = await response.json() as { environment: string };
    const identityKey = `${LAST_SERVER_IDENTITY_PREFIX}${config.environment}`;
    try {
      const discovery = await api<Discovery>("/v1/console/discovery");
      rememberServerIdentity(identityKey, discovery.server_identity);
      return cacheNamespace(config.environment, discovery.server_identity);
    } catch (cause) {
      const lastIdentity = lastServerIdentity(identityKey);
      if (lastIdentity) return cacheNamespace(config.environment, lastIdentity);
      throw cause;
    }
  },

  async getDiscovery() {
    return api<Discovery>("/v1/console/discovery");
  },

  async getStatusSummary(window: StatusWindow) {
    return adaptStatusSummary(await api<Status>(`/v1/status?window=${window}`));
  },

  async getStatusHistory(serviceId: string, window: StatusWindow) {
    const end = new Date();
    const start = new Date(end.getTime() - WINDOW_MS[window]);
    const query = queryString({ from: start.toISOString(), to: end.toISOString(), limit: 500 });
    const [history, eventPage] = await Promise.all([
      api<StatusHistory>(`/v1/status/services/${encodeURIComponent(serviceId)}/history-detail?${query}`),
      api<PageResult<TelemetryItem>>(
        `/v1/telemetry/events?${queryString({ service_id: serviceId, from: start.toISOString(), to: end.toISOString(), limit: 500 })}`,
      ),
    ]);
    return adaptStatusHistory(
      history,
      window,
      eventPage.items.map((event) => ({
        id: event.id,
        occurred_at: event.timestamp,
        event_type: event.event_type ?? "operational_event",
        severity: event.severity ?? "info",
        outcome: event.outcome ?? null,
        message: event.message,
        service_id: event.service_id ?? serviceId,
      })),
    );
  },

  async getStatusIncidents(filters: { service_id?: string; from?: string; to?: string; state?: "open" | "closed"; limit?: number; offset?: number } = {}) {
    const query = queryString({ ...filters, status: filters.state });
    query.delete("state");
    const page = await api<PageResult<Incident>>(`/v1/status/incidents?${query}`);
    return {
      ...page,
      items: page.items.map((incident) => ({
        ...incident,
        detected_at: incident.detected_at ?? incident.opened_at,
        recovered_at: incident.recovered_at ?? null,
      })),
    } satisfies StatusIncidentPage;
  },

  async getLogs(filters: { severity?: string; component?: string; run_id?: string; session_id?: string; service_id?: string; from?: string; to?: string }) {
    const query = queryString({ ...filters, limit: 500 });
    return (await api<PageResult<ErrorLogSummary>>(`/v1/telemetry/errors?${query}`)).items;
  },

  async getLog(id: string) {
    return api<ErrorLogDetail>(`/v1/telemetry/errors/${encodeURIComponent(id)}`);
  },
};

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import { useCallback, useEffect, useState } from "react";
import { RefreshCw } from "lucide-react";
import { statusTelemetryApi as api } from "@/lib/status-telemetry-api";
import type { ErrorLogDetail, ErrorLogSummary } from "@/lib/types";
import { PageLink } from "@/components/capability-gate";
import { PageShell } from "@/components/PageShell";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { DataTable, type Column } from "@/components/ui/DataTable";
import { Input } from "@/components/ui/input";
import { Select } from "@/components/ui/select";

const STATUS_SERVICE_IDS: Record<string, string> = {
  "geonemo-services": "geonemo-services-api",
  "geonemo-services-api": "geonemo-services-api",
  "telemetry-postgres": "telemetry-postgres",
  "gkb-postgres": "gkb-postgres",
  "gkb-writer-set": "gkb-writer-set",
  "catalog-postgres": "catalog-postgres",
  "embedding-retrieval": "embedding-retrieval",
  "gkb-projection-worker": "gkb-projection-worker",
  "gkb-maintenance": "gkb-maintenance",
  "health-monitor": "health-monitor",
  "telemetry-retention": "telemetry-retention",
  phoenix: "phoenix",
};

export default function TelemetryPage() {
  const [logs, setLogs] = useState<ErrorLogSummary[]>([]);
  const [selected, setSelected] = useState<ErrorLogDetail | null>(null);
  const [severity, setSeverity] = useState("");
  const [component, setComponent] = useState("");
  const [runId, setRunId] = useState("");
  const [sessionId, setSessionId] = useState("");
  const [serviceId, setServiceId] = useState("");
  const [fromTime, setFromTime] = useState("");
  const [toTime, setToTime] = useState("");
  const [autoRefresh, setAutoRefresh] = useState("off");
  const [error, setError] = useState<string | null>(null);
  const [phoenixEndpoint, setPhoenixEndpoint] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    try {
      const records = await api.getLogs({
        severity,
        component,
        run_id: runId,
        session_id: sessionId,
        service_id: serviceId,
        from: fromTime,
        to: toTime,
      });
      setLogs(records);
      setSelected((current) =>
        current && !records.some((record) => record.id === current.id) ? null : current,
      );
      setError(null);
    } catch (cause) {
      setError(`Could not load diagnostic records: ${String(cause)}`);
    }
  }, [component, fromTime, runId, serviceId, sessionId, severity, toTime]);

  useEffect(() => {
    const query = new URLSearchParams(window.location.search);
    setServiceId(query.get("service_id") ?? "");
    setFromTime(query.get("from") ?? "");
    setToTime(query.get("to") ?? "");
  }, []);

  useEffect(() => {
    void api.getDiscovery().then((discovery) => {
      setPhoenixEndpoint(discovery.endpoints.phoenix ?? null);
    }).catch(() => setPhoenixEndpoint(null));
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  useEffect(() => {
    if (autoRefresh === "off") return;
    const timer = window.setInterval(() => void refresh(), Number(autoRefresh) * 1000);
    return () => window.clearInterval(timer);
  }, [autoRefresh, refresh]);

  const columns: Column<ErrorLogSummary>[] = [
    {
      key: "timestamp",
      label: "Time",
      render: (record) => new Date(record.timestamp).toLocaleString(),
    },
    {
      key: "severity",
      label: "Severity",
      render: (record) => <Badge>{record.severity}</Badge>,
    },
    { key: "component", label: "Component" },
    { key: "operation", label: "Operation" },
    { key: "exception_type", label: "Exception" },
    { key: "message", label: "Message" },
  ];

  async function select(record: ErrorLogSummary) {
    try {
      setSelected(await api.getLog(record.id));
      setError(null);
    } catch (cause) {
      setError(`Could not load ${record.id}: ${String(cause)}`);
    }
  }

  return (
    <PageShell
      title="Telemetry"
      description="Correlated application failures and warnings with complete causal diagnostics."
    >
      <div className="space-y-4">
        {error && (
          <div role="alert" className="rounded-md border border-destructive p-3 text-sm">
            {error}
          </div>
        )}
        <Card>
          <CardContent className="grid gap-2 pt-4 md:grid-cols-4">
            <Select
              aria-label="Severity"
              value={severity}
              onChange={(event) => setSeverity(event.target.value)}
            >
              <option value="">All severities</option>
              <option value="warning">warning</option>
              <option value="error">error</option>
              <option value="critical">critical</option>
            </Select>
            <Input
              aria-label="Component"
              value={component}
              onChange={(event) => setComponent(event.target.value)}
              placeholder="Component"
            />
            <Input
              aria-label="Run ID"
              value={runId}
              onChange={(event) => setRunId(event.target.value)}
              placeholder="Run ID"
            />
            <Input
              aria-label="Session ID"
              value={sessionId}
              onChange={(event) => setSessionId(event.target.value)}
              placeholder="Session ID"
            />
            <Input
              aria-label="Service ID"
              value={serviceId}
              onChange={(event) => setServiceId(event.target.value)}
              placeholder="Service ID"
            />
            <Input
              aria-label="From time"
              value={fromTime}
              onChange={(event) => setFromTime(event.target.value)}
              placeholder="From (ISO 8601)"
            />
            <Input
              aria-label="To time"
              value={toTime}
              onChange={(event) => setToTime(event.target.value)}
              placeholder="To (ISO 8601)"
            />
            <Select
              aria-label="Auto refresh"
              value={autoRefresh}
              onChange={(event) => setAutoRefresh(event.target.value)}
            >
              <option value="off">Manual refresh</option>
              <option value="5">Refresh every 5s</option>
              <option value="15">Refresh every 15s</option>
              <option value="30">Refresh every 30s</option>
            </Select>
            <Button variant="outline" onClick={() => void refresh()}>
              <RefreshCw className="h-4 w-4" /> Refresh
            </Button>
            <span className="self-center text-sm text-muted-foreground">
              {logs.length} records
            </span>
          </CardContent>
        </Card>

        <div className="grid gap-4 xl:grid-cols-[minmax(0,2fr)_minmax(24rem,1fr)]">
          <DataTable
            columns={columns}
            rows={logs}
            rowKey={(record) => record.id}
            onRowClick={(record) => void select(record)}
            selectedKey={selected?.id}
          />
          {selected && (
            <Card>
              <CardHeader>
                <CardTitle className="break-all font-mono text-sm">{selected.id}</CardTitle>
              </CardHeader>
              <CardContent className="space-y-4">
                <div className="flex flex-wrap gap-2">
                  <Badge>{selected.severity}</Badge>
                  <Badge>{selected.component}</Badge>
                  <Badge>{selected.exception_type}</Badge>
                </div>
                <p className="text-sm">{selected.message}</p>
                <div className="space-y-1 text-xs text-muted-foreground">
                  {selected.request_id && <p>Request: {selected.request_id}</p>}
                  {selected.run_id && (
                    <p>Run: {selected.run_id}</p>
                  )}
                  {selected.session_id && (
                    <p>Session: {selected.session_id}</p>
                  )}
                  {selected.service_id && STATUS_SERVICE_IDS[selected.service_id] && (
                    <p>
                      Service:{" "}
                      <PageLink
                        className="text-primary"
                        fallback={selected.service_id}
                        href={`/status?${new URLSearchParams({
                          service_id: STATUS_SERVICE_IDS[selected.service_id],
                          from: fromTime || new Date(new Date(selected.timestamp).getTime() - 15 * 60 * 1000).toISOString(),
                          to: toTime || new Date(new Date(selected.timestamp).getTime() + 15 * 60 * 1000).toISOString(),
                        })}`}
                      >
                        View service status
                      </PageLink>
                    </p>
                  )}
                  {selected.trace_id && <p className="break-all">Trace: {selected.trace_id}</p>}
                  {selected.trace_id && phoenixEndpoint && (
                    <p>
                      <a
                        className="text-primary"
                        href={`${phoenixEndpoint.replace(/\/$/, "")}/trace/${encodeURIComponent(selected.trace_id)}`}
                      >
                        Open trace in Phoenix
                      </a>
                    </p>
                  )}
                  {selected.span_id && <p>Span: {selected.span_id}</p>}
                </div>
                <section>
                  <h3 className="mb-2 text-sm font-semibold">Causal chain</h3>
                  <ol className="space-y-2">
                    {selected.causal_chain.map((cause, index) => (
                      <li key={`${cause.exception_type}-${index}`} className="rounded bg-muted p-2">
                        <span className="font-mono text-xs">
                          {cause.module}.{cause.exception_type}
                        </span>
                        <p className="text-xs">{cause.message}</p>
                      </li>
                    ))}
                  </ol>
                </section>
                <details>
                  <summary className="cursor-pointer text-sm font-semibold">Stack trace</summary>
                  <pre className="mt-2 max-h-[28rem] overflow-auto whitespace-pre-wrap rounded-md bg-muted p-3 text-xs">
                    {selected.stack_trace}
                  </pre>
                </details>
              </CardContent>
            </Card>
          )}
        </div>
      </div>
    </PageShell>
  );
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import { useLocale } from "@/components/locale-provider";
import Link from "next/link";
import { useCallback, useEffect, useState } from "react";
import { Loader2, RefreshCw } from "lucide-react";
import { generatedClient } from "@/lib/api";
import { availableCapabilities } from "@/lib/capabilities";
import { pageAvailable } from "@/lib/navigation";
import type { Discovery } from "@/lib/types";
import { PageShell } from "@/components/PageShell";
import { message, type LocalMessage } from "@/lib/i18n/messages";
import { ENVIRONMENTS } from "@/lib/runtime";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";

const SURFACES = [
  { href: "/status", title: "Status", blurb: "Service health, history, and incidents." },
  { href: "/telemetry", title: "Telemetry", blurb: "Structured errors, events, and trace correlation." },
  { href: "/skills-tools", title: "Skills & Tools", blurb: "Inspect the live MCP catalog and tool schemas." },
  { href: "/catalog", title: "Catalog", blurb: "Search, inspect, and quality-check authoritative records." },
  { href: "/embeddings", title: "Embeddings", blurb: "Inspect vector structure and nearest neighbours." },
  { href: "/embeddings/benchmark", title: "Embeddings API benchmark", blurb: "Verify corpus coverage and measure API requests." },
  { href: "/gkb", title: "GKB", blurb: "Browse and contribute canonical knowledge artifacts." },
] as const;

export default function OverviewPage() {
  const { t, text } = useLocale();
  const [discovery, setDiscovery] = useState<Discovery | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<LocalMessage | null>(null);

  const refresh = useCallback(async () => {
    setLoading(true);
    try {
      const { data, error: responseError } = await generatedClient().GET("/v1/console/discovery");
      if (responseError || !data) throw new Error("Discovery is unavailable");
      setDiscovery(data as Discovery);
      setError(null);
    } catch (cause) {
      setError(message("Service configuration unavailable: {p1}", { p1: String(cause) }));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => { void refresh(); }, [refresh]);
  // Link only to the surfaces this deployment provides.
  const capabilities = availableCapabilities(discovery);
  const environment = Object.values(ENVIRONMENTS).find((value) => value === discovery?.environment_label);

  return (
    <PageShell title={t("GeoNeMo Services")} description={t("Persistent data, knowledge, model, and observability services for GeoNeMo developers.")}>
      <div className="space-y-6">
        <Card>
          <CardHeader className="flex-row items-center justify-between">
            <div><CardTitle>{t("Active service plane")}</CardTitle><p className="mt-1 text-xs text-muted-foreground">{t("The console target is fixed when the server starts.")}</p></div>
            <Button aria-label={t("Refresh service discovery")} variant="outline" size="sm" onClick={() => void refresh()} disabled={loading}>{loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <RefreshCw className="h-4 w-4" />}{t("Refresh")}</Button>
          </CardHeader>
          <CardContent className="space-y-4 text-sm">
            {error && <div role="alert" className="rounded-md border border-destructive p-3">{text(error)}</div>}
            <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-4">
              <div><p className="text-xs text-muted-foreground">{t("Environment")}</p><p className="font-medium">{environment ? t(environment) : discovery?.environment_label ?? "—"}</p></div>
              <div><p className="text-xs text-muted-foreground">{t("Server identity")}</p><p className="break-all font-mono text-xs">{discovery?.server_identity ?? "—"}</p></div>
              <div><p className="text-xs text-muted-foreground">{t("Server version")}</p><p className="font-medium">{discovery?.server_version ?? "—"}</p></div>
              <div><p className="text-xs text-muted-foreground">{t("API version")}</p><p className="font-medium">{discovery?.api_version ?? "—"}</p></div>
            </div>
            <div className="flex flex-wrap gap-2 border-t border-border pt-3">
              {discovery?.capabilities.map((capability) => <Badge key={capability.name} className={capability.available ? "" : "opacity-50"}>{capability.name}: {capability.available ? t("available") : t("unavailable")}</Badge>)}
            </div>
            <div className="flex flex-wrap gap-3 text-xs">
              <a className="text-primary hover:underline" href="/api/services/openapi.json">{t("OpenAPI documentation")}</a>
              {discovery?.endpoints.phoenix && <a className="text-primary hover:underline" href={discovery.endpoints.phoenix}>{t("Phoenix traces")}</a>}
              {discovery?.endpoints.otlp && <span className="text-muted-foreground">OTLP: {discovery.endpoints.otlp}</span>}
            </div>
          </CardContent>
        </Card>

        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
          {SURFACES.filter((surface) => pageAvailable(surface.href, capabilities)).map((surface) => <Link key={surface.href} href={surface.href}><Card className="h-full transition-colors hover:bg-accent/50"><CardHeader><CardTitle>{t(surface.title)}</CardTitle></CardHeader><CardContent className="text-sm text-muted-foreground">{t(surface.blurb)}</CardContent></Card></Link>)}
        </div>
      </div>
    </PageShell>
  );
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import { useLocale } from "@/components/locale-provider";
import Link from "next/link";
import { createContext, useCallback, useContext, type ComponentProps, type ReactNode } from "react";
import { Loader2, RefreshCw } from "lucide-react";
import { PageShell } from "@/components/PageShell";
import { Button } from "@/components/ui/button";
import { capabilityLabel, missingCapabilities } from "@/lib/capabilities";
import { hrefAvailable, pageRequirements } from "@/lib/navigation";

/** What the console knows about the deployment's capabilities. */
export type DeploymentCapabilities =
  | { status: "loading" }
  | { status: "unavailable" }
  | { status: "ready"; capabilities: ReadonlySet<string> };

const DeploymentContext = createContext<DeploymentCapabilities>({ status: "loading" });

/** Gives the pages under it what the deployment provides; the shell sets it from discovery. */
export function DeploymentProvider({ value, children }: { value: DeploymentCapabilities; children: ReactNode }) {
  return <DeploymentContext.Provider value={value}>{children}</DeploymentContext.Provider>;
}

export function useDeployment(): DeploymentCapabilities {
  return useContext(DeploymentContext);
}

const NO_CAPABILITIES: ReadonlySet<string> = new Set();

/**
 * Whether a link inside a page leads to a page this deployment provides, by the
 * navigation's check (`hrefAvailable`). While discovery is loading or unreadable, it
 * checks against no capabilities: links to gated pages are hidden, as the navigation then
 * shows no gated pages either, and links to ungated pages stay.
 */
export function usePageAvailable(): (href: string) => boolean {
  const deployment = useDeployment();
  return useCallback(
    (href: string) =>
      hrefAvailable(href, deployment.status === "ready" ? deployment.capabilities : NO_CAPABILITIES),
    [deployment],
  );
}

/**
 * A link inside a page. It renders only when the deployment provides the target page;
 * otherwise it renders `fallback` (nothing by default, or the link's text when the text
 * itself is information, such as a name).
 */
export function PageLink({ href, fallback = null, ...props }: ComponentProps<typeof Link> & {
  href: string;
  fallback?: ReactNode;
}) {
  const available = usePageAvailable();
  return available(href) ? <Link href={href} {...props} /> : <>{fallback}</>;
}

/**
 * Renders the page at `pathname` only when the deployment provides what it needs, so a
 * page reached directly for an absent capability says so instead of failing.
 */
export function CapabilityGate({ pathname, deployment, onRetry, children }: {
  pathname: string;
  deployment: DeploymentCapabilities;
  onRetry: () => void;
  children: React.ReactNode;
}) {
  const { t, list } = useLocale();
  const labels = (names: readonly string[]) => list(names.map((name) => capabilityLabel(name, t)));
  const requires = pageRequirements(pathname);
  if (requires.length === 0) return <>{children}</>;
  if (deployment.status === "loading") {
    return (
      <PageShell title={t("Checking this deployment")}>
        <p role="status" className="flex items-center gap-2 text-sm text-muted-foreground">
          <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />{t("Checking what this deployment provides…")}
        </p>
      </PageShell>
    );
  }
  if (deployment.status === "unavailable") {
    return (
      <PageShell title={t("Availability unknown")} description={t("The console could not read what this deployment provides.")}>
        <div role="alert" className="space-y-3 text-sm">
          <p>{t("This page needs the {p1}. Service discovery is unavailable, so the console cannot confirm that this deployment provides it.", { p1: labels(requires) })}</p>
          <Button variant="outline" size="sm" onClick={onRetry}><RefreshCw className="h-4 w-4" />{t("Retry")}</Button>
        </div>
      </PageShell>
    );
  }
  const missing = missingCapabilities(deployment.capabilities, requires);
  if (missing.length === 0) return <>{children}</>;
  return (
    <PageShell title={t("Not available in this deployment")}>
      <div className="space-y-3 text-sm">
        <p>{t("This page needs the {p1}, which this deployment does not provide.", { p1: labels(missing) })}</p>
        <Link href="/" className="text-primary hover:underline">{t("Go to the overview")}</Link>
      </div>
    </PageShell>
  );
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import Image from "next/image";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { ExternalLink, Menu } from "lucide-react";
import { useEffect, useState } from "react";
import { Badge } from "@/components/ui/badge";
import { LanguageSelector, useLocale } from "@/components/locale-provider";
import { AccountMenu, useAccount } from "@/components/account-menu";
import { CapabilityGate, DeploymentProvider, type DeploymentCapabilities } from "@/components/capability-gate";
import { CAPABILITY, availableCapabilities } from "@/lib/capabilities";
import { navigationFor, serviceNavigation } from "@/lib/navigation";
import { ENVIRONMENTS } from "@/lib/runtime";
import type { Discovery } from "@/lib/types";
import { cn } from "@/lib/utils";

const NO_CAPABILITIES: ReadonlySet<string> = new Set();

function GeoNemoIcon() {
  const { t } = useLocale();
  return <Image src="/geonemo-icon.png" alt={t("GeoNeMo globe and agent")} width={49} height={45} className="h-7 w-auto shrink-0 object-contain" priority />;
}

function Brand() {
  const { t } = useLocale();
  return <div className="flex items-center gap-2"><GeoNemoIcon /><span className="text-sm font-semibold leading-tight"><span className="text-primary">GeoNeMo</span>{" " + t("Services")}</span></div>;
}

type EnvironmentLabel = (typeof ENVIRONMENTS)[keyof typeof ENVIRONMENTS] | "Loading environment…" | "Unknown environment";

function EnvironmentBadge({ environment }: { environment: EnvironmentLabel }) {
  const { t } = useLocale();
  const label = t(environment);
  const production = environment === "Production";
  const development = environment === "Production-backed development" || environment === "Isolated development";
  const environmentClassName = production
    ? "border-[#76B900] bg-[#76B900]/20 text-[#76B900]"
    : development
      ? "border-yellow-400/60 bg-yellow-400/15 text-yellow-300"
      : "border-primary/40 bg-accent text-accent-foreground";
  return (
    <Badge className={cn("max-w-full truncate uppercase tracking-wide", environmentClassName)} title={t("Fixed console environment: {p1}", { p1: label })}>
      {label}
    </Badge>
  );
}

function ServiceRevision({ sha }: { sha: string }) {
  const { t } = useLocale();
  const normalized = /^[0-9a-f]{7,64}$/.test(sha) ? sha : "unknown";
  const displayed = normalized === "unknown" ? t("unknown") : normalized.slice(0, 12);
  return (
    <aside
      aria-label={t("Deployed service revision {p1}", { p1: normalized })}
      title={t("Deployed service Git SHA: {p1}", { p1: normalized })}
      className="fixed bottom-2 right-2 z-40 rounded border border-border bg-card/90 px-2 py-1 font-mono text-[10px] text-muted-foreground shadow-sm backdrop-blur"
    >
      {t("service") + " "}<span className="select-all text-foreground">{displayed}</span>
    </aside>
  );
}

export function Shell({ children }: { children: React.ReactNode }) {
  const { t } = useLocale();
  const pathname = usePathname();
  const { account, retry } = useAccount(pathname);
  const [environment, setEnvironment] = useState<EnvironmentLabel>("Loading environment…");
  const [gitSha, setGitSha] = useState("unknown");
  const [discovery, setDiscovery] = useState<Discovery | null>(null);
  const [deployment, setDeployment] = useState<DeploymentCapabilities>({ status: "loading" });
  const [discoveryAttempt, setDiscoveryAttempt] = useState(0);
  useEffect(() => {
    fetch("/api/config", { cache: "no-store" })
      .then((result) => result.json())
      .then((data) => {
        setEnvironment(Object.values(ENVIRONMENTS).find((label) => label === data.label) ?? "Unknown environment");
        setGitSha(typeof data.git_sha === "string" ? data.git_sha : "unknown");
      })
      .catch(() => setEnvironment("Unknown environment"));
  }, []);
  useEffect(() => {
    // Navigation and pages follow what the deployment provides (capability discovery).
    let active = true;
    setDeployment({ status: "loading" });
    fetch("/api/services/v1/console/discovery", { cache: "no-store" })
      .then((result) => {
        if (!result.ok) throw new Error("Discovery is unavailable");
        return result.json();
      })
      .then((data) => {
        if (!active) return;
        setDiscovery(data as Discovery);
        setDeployment({ status: "ready", capabilities: availableCapabilities(data) });
      })
      .catch(() => {
        if (!active) return;
        setDiscovery(null);
        setDeployment({ status: "unavailable" });
      });
    return () => { active = false; };
  }, [discoveryAttempt]);

  const capabilities = deployment.status === "ready" ? deployment.capabilities : NO_CAPABILITIES;
  const connections = capabilities.has(CAPABILITY.inferenceConnections);
  const navigationGroups = [
    ...navigationFor(capabilities, undefined, t),
    { title: t("Service UIs"), items: serviceNavigation(discovery, t) },
  ];

  const navigation = (
    <nav className="flex flex-col gap-4">
      {navigationGroups.map((group) => (
        <div key={group.items[0]?.href ?? "service-uis"} className="flex flex-col gap-1">
          <span className="px-2 text-[10px] font-semibold uppercase tracking-wider text-muted-foreground">{group.title}</span>
          {group.items.map((item) => {
            const active = pathname === item.href || (item.href !== "/" && pathname.startsWith(`${item.href}/`));
            const Icon = item.icon;
            const className = cn("flex items-center gap-2 rounded-md border-l-2 border-transparent px-2 py-1.5 text-sm text-muted-foreground transition-colors hover:bg-accent hover:text-accent-foreground", active && "border-primary bg-accent text-primary");
            if (item.external) {
              return <a key={item.href} href={item.href} target="_blank" rel="noreferrer" className={className}><Icon className="h-4 w-4" /><span className="flex-1">{item.label}</span><ExternalLink className="h-3 w-3" aria-hidden="true" /></a>;
            }
            return <Link key={item.href} href={item.href} className={className}><Icon className="h-4 w-4" />{item.label}</Link>;
          })}
        </div>
      ))}
    </nav>
  );

  return (
    <div className="flex h-full flex-col md:flex-row">
      <header className="relative z-30 flex shrink-0 flex-wrap items-center justify-between gap-2 border-b border-border bg-card/95 px-4 py-3 md:hidden">
        <Brand />
        <div className="flex min-w-0 flex-wrap items-center gap-2">
          <div className="hidden sm:block"><EnvironmentBadge environment={environment} /></div>
          <LanguageSelector />
          {pathname !== "/login" && <AccountMenu key={pathname} account={account} onRetry={retry} connections={connections} compact />}
          <details className="group">
            <summary className="flex cursor-pointer list-none items-center gap-2 rounded-md border px-3 py-2 text-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"><Menu className="h-4 w-4" /><span className="sr-only sm:not-sr-only">{t("Menu")}</span></summary>
            <div className="absolute inset-x-0 top-full max-h-[calc(100vh-3.5rem)] overflow-y-auto border-b border-border bg-card p-3 shadow-xl">{navigation}<p className="mt-4 border-t border-border pt-3 text-xs text-muted-foreground">{t("Trusted network · fixed target")}</p></div>
          </details>
        </div>
        <div className="w-full sm:hidden"><EnvironmentBadge environment={environment} /></div>
      </header>
      <aside className="hidden h-full w-56 shrink-0 flex-col gap-4 overflow-hidden border-r border-border bg-card/95 px-3 py-4 md:flex">
        <div className="shrink-0 px-2"><Brand /></div>
        <div className="shrink-0 px-2"><EnvironmentBadge environment={environment} /></div>
        <div className="min-h-0 flex-1 overflow-y-auto">{navigation}</div>
        <div className="shrink-0 space-y-3 border-t border-border px-2 pt-3">
          <LanguageSelector />
          {pathname !== "/login" && <AccountMenu key={pathname} account={account} onRetry={retry} connections={connections} above />}
          <p className="px-2 text-xs text-muted-foreground">{t("Trusted network · fixed target")}</p>
        </div>
      </aside>
      <main className="min-h-0 min-w-0 flex-1 overflow-hidden">
        {/* Pages read the same capabilities, so their links follow the navigation. */}
        <DeploymentProvider value={deployment}>
          <CapabilityGate pathname={pathname} deployment={deployment} onRetry={() => setDiscoveryAttempt((value) => value + 1)}>{children}</CapabilityGate>
        </DeploymentProvider>
      </main>
      <ServiceRevision sha={gitSha} />
    </div>
  );
}

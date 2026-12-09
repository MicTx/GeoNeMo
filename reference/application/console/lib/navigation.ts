// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { Activity, Bot, BookOpen, Boxes, CircleGauge, Database, FileJson, LockKeyhole, MessagesSquare, Radar, Route, Upload, Wrench, type LucideIcon } from "lucide-react";
import { CAPABILITY, availableCapabilities, missingCapabilities } from "@/lib/capabilities";
import type { Discovery } from "@/lib/types";
import { english, type MessageKey, type Translator } from "@/lib/i18n/messages";
import { CONSOLE_PLUGINS, enabledPlugins, type ConsolePlugin } from "@/plugins/registry";

export interface NavItem { href: string; label: string; icon: LucideIcon; external?: boolean; messageKey?: MessageKey }
export interface NavGroup { title: string; items: NavItem[] }

interface PageRequirement { path: string; requires: readonly string[] }

/**
 * The capabilities each console page needs, by path prefix; the longest match wins.
 * Paths not listed (the overview, sign-in, external access) need none.
 */
const PAGES: readonly PageRequirement[] = [
  { path: "/status", requires: [CAPABILITY.status] },
  { path: "/telemetry", requires: [CAPABILITY.telemetry] },
  { path: "/skills-tools", requires: [CAPABILITY.mcp] },
  { path: "/ingest", requires: [CAPABILITY.catalog] },
  { path: "/catalog", requires: [CAPABILITY.catalog] },
  { path: "/embeddings", requires: [CAPABILITY.retrieval] },
  { path: "/gkb", requires: [CAPABILITY.gkb] },
  { path: "/agents", requires: [CAPABILITY.agentService] },
  { path: "/agents/monitoring", requires: [CAPABILITY.agentService, CAPABILITY.telemetry] },
  { path: "/runs", requires: [CAPABILITY.agentService, CAPABILITY.telemetry] },
  { path: "/settings/connections", requires: [CAPABILITY.inferenceConnections] },
];

const GROUPS = [
  { title: "Service plane", items: [
    { href: "/", label: "Overview", icon: CircleGauge },
    { href: "/status", label: "Status", icon: Activity },
    { href: "/telemetry", label: "Telemetry", icon: Radar },
    { href: "/skills-tools", label: "Skills & Tools", icon: Wrench },
  ] },
  { title: "Data", items: [
    { href: "/ingest", label: "Ingest", icon: Upload },
    { href: "/catalog", label: "Catalog", icon: Database },
    { href: "/embeddings", label: "Embeddings", icon: Boxes },
    { href: "/embeddings/benchmark", label: "API benchmark", icon: CircleGauge },
  ] },
  { title: "Knowledge", items: [{ href: "/gkb", label: "GKB", icon: BookOpen }] },
  { title: "Agents", items: [
    { href: "/agents/definitions", label: "Definitions", icon: Bot },
    { href: "/agents/monitoring", label: "Monitoring", icon: Activity },
    { href: "/agents/chat", label: "Chat", icon: MessagesSquare },
  ] },
] satisfies { title: MessageKey; items: (Omit<NavItem, "label"> & { label: MessageKey })[] }[];

function within(pathname: string, path: string) {
  return pathname === path || pathname.startsWith(`${path}/`);
}

/** The capabilities the page at `pathname` needs, including plugins' pages. */
export function pageRequirements(
  pathname: string,
  plugins: readonly ConsolePlugin[] = CONSOLE_PLUGINS,
): readonly string[] {
  const entries: PageRequirement[] = [
    ...PAGES,
    ...plugins.flatMap((plugin) => plugin.paths.map((path) => ({ path, requires: plugin.requires }))),
  ];
  let match: PageRequirement | null = null;
  for (const entry of entries) {
    if (within(pathname, entry.path) && (!match || entry.path.length > match.path.length)) match = entry;
  }
  return match?.requires ?? [];
}

export function pageAvailable(
  pathname: string,
  capabilities: ReadonlySet<string>,
  plugins: readonly ConsolePlugin[] = CONSOLE_PLUGINS,
): boolean {
  return missingCapabilities(capabilities, pageRequirements(pathname, plugins)).length === 0;
}

/**
 * Whether a link inside a page leads somewhere the deployment provides: the same check as
 * the navigation, applied to the link's path. Links that leave the console always pass.
 */
export function hrefAvailable(
  href: string,
  capabilities: ReadonlySet<string>,
  plugins: readonly ConsolePlugin[] = CONSOLE_PLUGINS,
): boolean {
  if (!href.startsWith("/") || href.startsWith("//")) return true;
  return pageAvailable(new URL(href, "http://console.invalid").pathname, capabilities, plugins);
}

/** The console's navigation: only the pages and plugins the deployment provides. */
export function navigationFor(
  capabilities: ReadonlySet<string>,
  plugins: readonly ConsolePlugin[] = CONSOLE_PLUGINS,
  t: Translator = english.t,
): NavGroup[] {
  const useCases = enabledPlugins(capabilities, plugins).flatMap((plugin) => plugin.navigation ?? []);
  const groups = GROUPS.map((group) => ({
    title: t(group.title),
    items: group.items.map((item) => ({ ...item, label: t(item.label) })),
  }));
  return [...groups, { title: t("Use cases"), items: useCases.map((item) => item.messageKey ? { ...item, label: t(item.messageKey) } : item) }]
    .map((group) => ({
      title: group.title,
      items: group.items.filter((item) => pageAvailable(item.href, capabilities, plugins)),
    }))
    .filter((group) => group.items.length > 0);
}

function publicHttpUrl(endpoint: string | null | undefined) {
  if (!endpoint) return null;
  try {
    const url = new URL(endpoint);
    if (
      !["http:", "https:"].includes(url.protocol) ||
      url.username ||
      url.password ||
      url.search ||
      url.hash
    ) return null;
    return url;
  } catch {
    return null;
  }
}

/** Account settings and the browser UIs discovery advertises. */
export function serviceNavigation(discovery: Discovery | null, t: Translator = english.t): NavItem[] {
  const items: NavItem[] = [];
  if (availableCapabilities(discovery).has(CAPABILITY.inferenceConnections)) {
    items.push({ href: "/settings/connections", label: t("My connections"), icon: Route });
  }
  items.push({ href: "/settings/access", label: t("External access"), icon: LockKeyhole });
  const phoenixEndpoint = discovery?.endpoints.phoenix;
  const phoenix = publicHttpUrl(phoenixEndpoint);
  if (phoenix) {
    items.push({
      href: phoenixEndpoint ?? phoenix.toString(),
      label: "Phoenix",
      icon: Activity,
      external: true,
    });
  }
  items.push({ href: "/api/services/openapi.json", label: t("OpenAPI schema"), icon: FileJson, external: true });
  return items;
}

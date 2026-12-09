// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { ComponentType } from "react";
import { missingCapabilities } from "@/lib/capabilities";
import type { NavItem } from "@/lib/navigation";
import type { MessageKey } from "@/lib/i18n/messages";
import { shipFindings } from "./ship-findings/plugin";
import { vesselReports } from "./vessel-reports/plugin";

/** What a plugin's view of a GKB artifact receives. */
export interface GkbArtifactViewProps {
  artifactId: string;
  contentHash: string;
  metadata: Record<string, unknown>;
}

/** A view a plugin adds to the GKB artifact workspace, below the artifact's Finding. */
export interface GkbArtifactView {
  id: string;
  title: string;
  titleKey?: MessageKey;
  /** The GKB metadata extension the view shows; it renders only for artifacts that carry it. */
  extension: string;
  /** Loads the view when an artifact needs it, so the registry itself carries no UI code. */
  load: () => Promise<ComponentType<GkbArtifactViewProps>>;
}

/**
 * A use-case view that plugs into the console (design §2.3). It loads only when the
 * deployment provides every capability it requires; otherwise its paths answer "not
 * available in this deployment" and it adds no navigation.
 */
export interface ConsolePlugin {
  id: string;
  title: string;
  /** Discovery capabilities the plugin needs, all of them. */
  requires: readonly string[];
  /** Console paths the plugin serves, as path prefixes. */
  paths: readonly string[];
  /** Navigation the plugin adds under "Use cases". */
  navigation?: readonly NavItem[];
  /** Views the plugin adds to GKB artifacts. */
  gkbArtifactViews?: readonly GkbArtifactView[];
}

export const CONSOLE_PLUGINS: readonly ConsolePlugin[] = [vesselReports, shipFindings];

export function pluginEnabled(plugin: ConsolePlugin, capabilities: ReadonlySet<string>): boolean {
  return missingCapabilities(capabilities, plugin.requires).length === 0;
}

export function enabledPlugins(
  capabilities: ReadonlySet<string>,
  plugins: readonly ConsolePlugin[] = CONSOLE_PLUGINS,
): ConsolePlugin[] {
  return plugins.filter((plugin) => pluginEnabled(plugin, capabilities));
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import { useLocale } from "@/components/locale-provider";
import { Component, lazy, Suspense, type ComponentType, type ReactNode } from "react";
import { useDeployment } from "@/components/capability-gate";
import { Button } from "@/components/ui/button";
import {
  CONSOLE_PLUGINS,
  enabledPlugins,
  type ConsolePlugin,
  type GkbArtifactView,
  type GkbArtifactViewProps,
} from "@/plugins/registry";

/** The enabled plugins' views for the metadata extensions an artifact carries. */
export function gkbArtifactViews(
  capabilities: ReadonlySet<string>,
  metadata: Record<string, unknown>,
  plugins: readonly ConsolePlugin[] = CONSOLE_PLUGINS,
): { key: string; view: GkbArtifactView }[] {
  const extensions = metadata.extensions;
  if (!extensions || typeof extensions !== "object" || Array.isArray(extensions)) return [];
  return enabledPlugins(capabilities, plugins).flatMap((plugin) =>
    (plugin.gkbArtifactViews ?? [])
      .filter((view) => Object.hasOwn(extensions, view.extension))
      .map((view) => ({ key: `${plugin.id}/${view.id}`, view })));
}

const loaded = new WeakMap<GkbArtifactView, ComponentType<GkbArtifactViewProps>>();

function lazyView(view: GkbArtifactView) {
  let View = loaded.get(view);
  if (!View) {
    View = lazy(() => view.load().then((component) => ({ default: component })));
    loaded.set(view, View);
  }
  return View;
}

/** Renders a plugin's view, looking its code up on every render so a retry gets a fresh load. */
function PluginView({ view, ...props }: GkbArtifactViewProps & { view: GkbArtifactView }) {
  const View = lazyView(view);
  return <View {...props} />;
}

/**
 * Keeps a plugin view that fails to load or render from taking the artifact down with it,
 * and lets the reader try it again.
 */
class PluginViewBoundary extends Component<{ view: GkbArtifactView; failureLabel: string; retryLabel: string; children: ReactNode }, { failed: boolean }> {
  state = { failed: false };

  static getDerivedStateFromError() {
    return { failed: true };
  }

  componentDidCatch() {
    // Forgotten only once this boundary shows the failure, so the view's code loads again
    // on "Try again", or for the next artifact or new content, and not in a loop.
    loaded.delete(this.props.view);
  }

  render() {
    if (!this.state.failed) return this.props.children;
    return (
      <div role="alert" className="flex items-center justify-between gap-3 rounded border border-destructive/40 bg-destructive/10 p-3 text-sm text-destructive">
        <p>{this.props.failureLabel}</p>
        <Button type="button" variant="outline" size="sm" onClick={() => this.setState({ failed: false })}>
          {this.props.retryLabel}
        </Button>
      </div>
    );
  }
}

/**
 * The use-case plugins' views of a GKB artifact, such as the maritime Ship findings. Only
 * plugins the deployment enables take part, and the workspace knows none of them by name.
 */
export function GkbPluginViews({ plugins = CONSOLE_PLUGINS, ...props }: GkbArtifactViewProps & {
  plugins?: readonly ConsolePlugin[];
}) {
  const { t } = useLocale();
  const deployment = useDeployment();
  if (deployment.status !== "ready") return null;
  return gkbArtifactViews(deployment.capabilities, props.metadata, plugins).map(({ key, view }) => {
    const title = view.titleKey ? t(view.titleKey) : view.title;
    return (
      <PluginViewBoundary key={`${props.artifactId}/${props.contentHash}/${key}`} view={view} failureLabel={t("{p1} could not be shown.", { p1: title })} retryLabel={t("Try again")}>
        <Suspense fallback={<p className="text-sm text-muted-foreground">{t("Loading {p1}…", { p1: title })}</p>}>
          <PluginView view={view} {...props} />
        </Suspense>
      </PluginViewBoundary>
    );
  });
}

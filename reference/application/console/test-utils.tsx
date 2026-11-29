// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, type RenderOptions } from "@testing-library/react";
import { afterEach } from "vitest";
import type { ReactElement, ReactNode } from "react";
import { DeploymentProvider, type DeploymentCapabilities } from "@/components/capability-gate";
import { ALL_CAPABILITIES } from "@/lib/capability-fixtures";

const clients: QueryClient[] = [];
afterEach(() => { clients.splice(0).forEach(client => client.clear()); });

export function renderWithQueries(element: ReactElement, options?: RenderOptions) {
  const client = new QueryClient({defaultOptions: {queries: {
    retry: false, refetchOnWindowFocus: false, gcTime: Infinity,
  }}});
  clients.push(client);
  const result = render(<QueryClientProvider client={client}>{element}</QueryClientProvider>, options);
  return {...result, client, rerender: (next: ReactElement) => result.rerender(
    <QueryClientProvider client={client}>{next}</QueryClientProvider>)};
}

/**
 * A render wrapper giving the tree a deployment, as the shell does from discovery. The
 * default has every capability, so in-page links to other pages render.
 */
export function withCapabilities(names: readonly string[] = ALL_CAPABILITIES) {
  const deployment: DeploymentCapabilities = { status: "ready", capabilities: new Set(names) };
  return function Deployment({ children }: { children: ReactNode }) {
    return <DeploymentProvider value={deployment}>{children}</DeploymentProvider>;
  };
}
